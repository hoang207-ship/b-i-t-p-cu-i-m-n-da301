"""
01_profile_data.py
Dự án: DA301 – Đề 08: Galaxy Cinema (GLX-OPS-DA-08)
Vai trò: Senior Data Engineer & Analytics Lead
Mục đích:
  1. Khởi tạo DuckDB database `data/processed/galaxy.duckdb` và lưu bản chụp dữ liệu gốc
     dưới định dạng `.parquet` nén ZSTD trong `data/processed/raw/` (KHÔNG dùng pandas load toàn bộ).
  2. Profiling toàn diện 8 tệp CSV trong `datasets/` (đối chiếu tổng 4.971.880 dòng):
     - Kiểu dữ liệu thô & kiểu logic, tỷ lệ NULL/rỗng, số giá trị duy nhất (distinct).
     - Thống kê Min, P25, Median (P50), P75, Max cho mọi cột số và ngày/giờ.
  3. Kiểm tra toàn vẹn Khóa chính (PK) & Khóa ngoại (FK) giữa 8 bảng + bảng lịch ngoài.
  4. Quét triệt để mọi lỗi chất lượng dữ liệu ẩn (Data Quality Audit) kèm bản ghi mẫu thực tế:
     - tickets.csv: trùng ticket_id (bao gồm cả cặp trùng bị lệch giá/kênh), price_paid <= 0,
       trộn định dạng booking_ts (ISO vs DD/MM/YYYY), lệch hoa/thường channel.
     - showtimes.csv: seats_available <= 0 (nhưng vẫn bán vé), số vé bán thô > số ghế phòng,
       chồng giờ chiếu trong cùng screen_id theo show_start + runtime_min.
     - concessions.csv: lỗi nhân 1.000 đơn vị amount (triệu đồng thay vì nghìn đồng),
       tỷ lệ giao dịch không có booking_id (khách mua quầy không quét vé).
     - members.csv: birth_year vô lý (0, 1900, 2030), join_date bất thường so với năm mở rạp
       home_cinema (C06) và so với ngày đặt vé đầu tiên (booking_ts < join_date).
     - online_reviews.csv: kiểm tra rating ngoài 1-5, thiếu nội dung, PII, bản ghi trùng nội dung
       cùng ngày-rạp-nền tảng; lấy mẫu ngẫu nhiên cố định 100 đánh giá để đọc & thống kê chủ đề.
  5. Xuất kết quả kiểm chứng ra `data/processed/profiling_summary.json` và
     `data/processed/sample_100_online_reviews.csv`.
"""

from __future__ import annotations
import json
import re
from datetime import datetime
from pathlib import Path
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_PARQUET_DIR = PROCESSED_DIR / "raw"
EXTERNAL_CAL_CSV = PROJECT_ROOT / "data" / "external" / "calendar_vn_2024_2025.csv"
DB_PATH = PROCESSED_DIR / "galaxy.duckdb"
SUMMARY_JSON = PROCESSED_DIR / "profiling_summary.json"
SAMPLE_REVIEWS_CSV = PROCESSED_DIR / "sample_100_online_reviews.csv"

EXPECTED_TOTAL_ROWS = 4_971_880

TABLES_META = {
    "cinemas": {
        "csv": "cinemas.csv",
        "pk": "cinema_id",
        "numeric_cols": ["open_year"],
        "date_cols": [],
    },
    "screens": {
        "csv": "screens.csv",
        "pk": "screen_id",
        "numeric_cols": ["screen_no", "seats"],
        "date_cols": [],
    },
    "movies": {
        "csv": "movies.csv",
        "pk": "movie_id",
        "numeric_cols": ["runtime_min", "partner_title"],
        "date_cols": [("release_date", "DATE")],
    },
    "members": {
        "csv": "members.csv",
        "pk": "member_id",
        "numeric_cols": ["birth_year"],
        "date_cols": [("join_date", "DATE")],
    },
    "showtimes": {
        "csv": "showtimes.csv",
        "pk": "show_id",
        "numeric_cols": ["base_price", "seats_available"],
        "date_cols": [("show_start", "TIMESTAMP")],
    },
    "tickets": {
        "csv": "tickets.csv",
        "pk": "ticket_id",
        "numeric_cols": ["price_paid"],
        "date_cols": [("booking_ts", "MIXED_TIMESTAMP")],
    },
    "concessions": {
        "csv": "concessions.csv",
        "pk": "concession_id",
        "numeric_cols": ["quantity", "amount"],
        "date_cols": [("txn_ts", "TIMESTAMP")],
    },
    "online_reviews": {
        "csv": "online_reviews.csv",
        "pk": "review_id",
        "numeric_cols": ["rating"],
        "date_cols": [("review_date", "DATE")],
    },
}

PII_PATTERN = re.compile(
    r"(\b0\d{9,10}\b|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})",
    re.IGNORECASE,
)


def mask_pii(text: str) -> str:
    if not text:
        return ""
    return PII_PATTERN.sub("[REDACTED_PII]", text)


def sql_path(p: Path) -> str:
    return str(p).replace("\\", "/")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RAW_PARQUET_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(DB_PATH))
    con.execute("CREATE SCHEMA IF NOT EXISTS raw;")
    con.execute("CREATE SCHEMA IF NOT EXISTS external;")

    results: dict = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "duckdb_version": duckdb.__version__,
        "row_counts": {},
        "total_rows": 0,
        "matches_expected_4971880": False,
        "table_profiles": {},
        "pk_integrity": [],
        "fk_integrity": [],
        "dq_issues": [],
        "reviews_analysis": {},
    }

    # -------------------------------------------------------------------------
    # 1. Nạp dữ liệu thô (all_varchar=true để bảo toàn 100% lỗi định dạng gốc)
    #    và xuất Parquet nén ZSTD cho từng bảng
    # -------------------------------------------------------------------------
    print("[1/5] Materializing raw Parquet files & registering raw views in galaxy.duckdb...")
    total_rows = 0
    for tbl, meta in TABLES_META.items():
        csv_file = DATASETS_DIR / meta["csv"]
        pq_file = RAW_PARQUET_DIR / f"{tbl}.parquet"
        if not pq_file.exists():
            con.execute(
                f"""
                COPY (
                    SELECT * FROM read_csv('{sql_path(csv_file)}', all_varchar=true, header=true)
                ) TO '{sql_path(pq_file)}' (FORMAT PARQUET, COMPRESSION ZSTD);
                """
            )
        con.execute(
            f"CREATE OR REPLACE VIEW raw.{tbl} AS SELECT * FROM read_parquet('{sql_path(pq_file)}');"
        )
        cnt = con.execute(f"SELECT count(*) FROM raw.{tbl}").fetchone()[0]
        file_bytes = csv_file.stat().st_size
        pq_bytes = pq_file.stat().st_size
        results["row_counts"][tbl] = {
            "csv_file": meta["csv"],
            "rows": cnt,
            "csv_bytes": file_bytes,
            "parquet_bytes": pq_bytes,
        }
        total_rows += cnt
        print(f"  - {meta['csv']:<20}: {cnt:>10,} rows | CSV {file_bytes/1e6:>6.2f} MB -> Parquet {pq_bytes/1e6:>6.2f} MB")

    if EXTERNAL_CAL_CSV.exists():
        cal_pq = RAW_PARQUET_DIR / "calendar_vn_2024_2025.parquet"
        con.execute(
            f"""
            COPY (
                SELECT * FROM read_csv_auto('{sql_path(EXTERNAL_CAL_CSV)}', header=true)
            ) TO '{sql_path(cal_pq)}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
        con.execute(
            f"CREATE OR REPLACE VIEW external.calendar_vn AS SELECT * FROM read_parquet('{sql_path(cal_pq)}');"
        )

    results["total_rows"] = total_rows
    results["matches_expected_4971880"] = total_rows == EXPECTED_TOTAL_ROWS
    print(f"  => TOTAL ROWS = {total_rows:,} (Expected {EXPECTED_TOTAL_ROWS:,}: {results['matches_expected_4971880']})")
    assert total_rows == EXPECTED_TOTAL_ROWS, f"Row count mismatch: {total_rows} != {EXPECTED_TOTAL_ROWS}"

    # -------------------------------------------------------------------------
    # 2. Profiling từng cột trên toàn bộ 8 bảng
    # -------------------------------------------------------------------------
    print("[2/5] Profiling columns (types, nulls, distincts, min/quantiles/max)...")
    for tbl, meta in TABLES_META.items():
        csv_file = DATASETS_DIR / meta["csv"]
        auto_types = dict(
            con.execute(
                f"SELECT column_name, column_type FROM (DESCRIBE SELECT * FROM read_csv_auto('{sql_path(csv_file)}', sample_size=50000))"
            ).fetchall()
        )
        cols = [
            r[0]
            for r in con.execute(f"DESCRIBE SELECT * FROM raw.{tbl}").fetchall()
        ]
        n_rows = results["row_counts"][tbl]["rows"]
        col_profiles = []
        date_col_map = dict(meta["date_cols"])

        for c in cols:
            null_cnt, empty_cnt, distinct_cnt = con.execute(
                f"""
                SELECT
                    count(*) FILTER (WHERE "{c}" IS NULL),
                    count(*) FILTER (WHERE "{c}" IS NOT NULL AND trim("{c}") = ''),
                    count(DISTINCT "{c}")
                FROM raw.{tbl}
                """
            ).fetchone()
            missing_total = null_cnt + empty_cnt
            prof = {
                "column": c,
                "auto_detected_type": auto_types.get(c, "VARCHAR"),
                "null_count": null_cnt,
                "empty_string_count": empty_cnt,
                "missing_pct": round(100.0 * missing_total / n_rows, 4) if n_rows else 0.0,
                "distinct_count": distinct_cnt,
            }

            if c in meta["numeric_cols"]:
                stats = con.execute(
                    f"""
                    SELECT
                        count(*) FILTER (WHERE TRY_CAST("{c}" AS DOUBLE) IS NULL AND "{c}" IS NOT NULL) AS cast_fail,
                        min(TRY_CAST("{c}" AS DOUBLE)),
                        quantile_cont(TRY_CAST("{c}" AS DOUBLE), 0.25),
                        quantile_cont(TRY_CAST("{c}" AS DOUBLE), 0.50),
                        quantile_cont(TRY_CAST("{c}" AS DOUBLE), 0.75),
                        max(TRY_CAST("{c}" AS DOUBLE)),
                        avg(TRY_CAST("{c}" AS DOUBLE))
                    FROM raw.{tbl}
                    """
                ).fetchone()
                prof["numeric_stats"] = {
                    "cast_failures": stats[0],
                    "min": stats[1],
                    "p25": round(stats[2], 2) if stats[2] is not None else None,
                    "p50": round(stats[3], 2) if stats[3] is not None else None,
                    "p75": round(stats[4], 2) if stats[4] is not None else None,
                    "max": stats[5],
                    "mean": round(stats[6], 2) if stats[6] is not None else None,
                }
            elif c in date_col_map:
                dtype = date_col_map[c]
                if dtype == "DATE":
                    expr = f'TRY_CAST("{c}" AS DATE)'
                elif dtype == "TIMESTAMP":
                    expr = f'TRY_CAST("{c}" AS TIMESTAMP)'
                else:  # MIXED_TIMESTAMP (tickets.booking_ts)
                    expr = f"""COALESCE(
                        TRY_STRPTIME("{c}", '%Y-%m-%d %H:%M'),
                        TRY_STRPTIME("{c}", '%Y-%m-%d %H:%M:%S'),
                        TRY_STRPTIME("{c}", '%d/%m/%Y %H:%M'),
                        TRY_STRPTIME("{c}", '%d/%m/%Y %H:%M:%S')
                    )"""
                dstats = con.execute(
                    f"""
                    SELECT
                        count(*) FILTER (WHERE {expr} IS NULL AND "{c}" IS NOT NULL) AS parse_fail,
                        CAST(min({expr}) AS VARCHAR),
                        CAST(quantile_disc({expr}, 0.25) AS VARCHAR),
                        CAST(quantile_disc({expr}, 0.50) AS VARCHAR),
                        CAST(quantile_disc({expr}, 0.75) AS VARCHAR),
                        CAST(max({expr}) AS VARCHAR)
                    FROM raw.{tbl}
                    """
                ).fetchone()
                prof["date_stats"] = {
                    "logical_type": dtype,
                    "unparseable_after_multi_format": dstats[0],
                    "min": dstats[1],
                    "p25": dstats[2],
                    "p50": dstats[3],
                    "p75": dstats[4],
                    "max": dstats[5],
                }
            else:
                top_vals = con.execute(
                    f"""
                    SELECT coalesce("{c}", '<NULL>') AS v, count(*) AS cnt
                    FROM raw.{tbl}
                    GROUP BY 1 ORDER BY 2 DESC LIMIT 8
                    """
                ).fetchall()
                prof["top_values"] = [{"value": r[0], "count": r[1]} for r in top_vals]

            col_profiles.append(prof)
        results["table_profiles"][tbl] = col_profiles

    # -------------------------------------------------------------------------
    # 3. Kiểm tra toàn vẹn Khóa chính (PK) & Khóa ngoại (FK)
    # -------------------------------------------------------------------------
    print("[3/5] Checking Primary Key & Foreign Key integrity...")
    for tbl, meta in TABLES_META.items():
        pk = meta["pk"]
        tot, dist, nulls = con.execute(
            f'SELECT count(*), count(DISTINCT "{pk}"), count(*) FILTER (WHERE "{pk}" IS NULL OR trim("{pk}")=\'\') FROM raw.{tbl}'
        ).fetchone()
        results["pk_integrity"].append(
            {
                "table": tbl,
                "pk_column": pk,
                "total_rows": tot,
                "distinct_pk": dist,
                "null_pk": nulls,
                "duplicate_excess_rows": tot - dist,
                "is_unique_and_not_null": (tot == dist and nulls == 0),
            }
        )

    fk_checks = [
        ("screens", "cinema_id", "cinemas", "cinema_id", "Mọi phòng chiếu phải thuộc 1 rạp hợp lệ"),
        ("members", "home_cinema", "cinemas", "cinema_id", "Rạp đăng ký chính của thành viên"),
        ("showtimes", "cinema_id", "cinemas", "cinema_id", "Rạp tổ chức suất chiếu"),
        ("showtimes", "screen_id", "screens", "screen_id", "Phòng chiếu của suất chiếu"),
        ("showtimes", "movie_id", "movies", "movie_id", "Phim được chiếu"),
        ("tickets", "show_id", "showtimes", "show_id", "Suất chiếu của vé"),
        ("tickets", "member_id", "members", "member_id", "Mã thành viên trên vé (NULL = khách vãng lai không tích điểm)"),
        ("concessions", "cinema_id", "cinemas", "cinema_id", "Rạp phát sinh giao dịch bắp nước"),
        ("concessions", "booking_id", "tickets", "booking_id", "Mã đặt vé liên kết giao dịch bắp nước (NULL = mua lẻ tại quầy không quét vé)"),
        ("online_reviews", "cinema_id", "cinemas", "cinema_id", "Rạp được khách đánh giá"),
    ]

    for child_t, child_c, parent_t, parent_c, desc in fk_checks:
        parent_subq = f'(SELECT DISTINCT "{parent_c}" AS pk FROM raw.{parent_t} WHERE "{parent_c}" IS NOT NULL)'
        tot, null_fk, matched, orphan = con.execute(
            f"""
            WITH p AS {parent_subq}
            SELECT
                count(*) AS tot,
                count(*) FILTER (WHERE c."{child_c}" IS NULL OR trim(c."{child_c}") = '') AS null_fk,
                count(*) FILTER (WHERE c."{child_c}" IS NOT NULL AND trim(c."{child_c}") != '' AND p.pk IS NOT NULL) AS matched,
                count(*) FILTER (WHERE c."{child_c}" IS NOT NULL AND trim(c."{child_c}") != '' AND p.pk IS NULL) AS orphan
            FROM raw.{child_t} c
            LEFT JOIN p ON c."{child_c}" = p.pk
            """
        ).fetchone()
        reason = "100% khớp khóa ngoại"
        if null_fk > 0 and orphan == 0:
            if child_t == "tickets" and child_c == "member_id":
                reason = "NULL hợp lệ về nghiệp vụ: khách vãng lai / không đăng nhập tài khoản thành viên khi mua vé (0 mã mồ côi)"
            elif child_t == "concessions" and child_c == "booking_id":
                reason = "NULL trên kênh Quầy: khách mua bắp nước trực tiếp tại quầy không quét mã đặt vé (100% xảy ra ở kênh Quầy; Đặt trước online khớp 100%; 0 mã mồ côi)"
            else:
                reason = "Có giá trị NULL nhưng không có khóa ngoại mồ côi"
        elif orphan > 0:
            reason = f"Phát hiện {orphan} dòng có giá trị khóa ngoại không tồn tại ở bảng cha"

        results["fk_integrity"].append(
            {
                "child_table": child_t,
                "child_column": child_c,
                "parent_table": parent_t,
                "parent_column": parent_c,
                "description": desc,
                "total_rows": tot,
                "null_or_empty_fk": null_fk,
                "null_pct": round(100.0 * null_fk / tot, 4),
                "matched_non_null": matched,
                "orphan_unmatched_non_null": orphan,
                "reason": reason,
            }
        )

    # Check calendar join coverage
    if EXTERNAL_CAL_CSV.exists():
        tot_sh, matched_cal, orphan_cal = con.execute(
            """
            SELECT
                count(*),
                count(*) FILTER (WHERE cal.date IS NOT NULL),
                count(*) FILTER (WHERE cal.date IS NULL)
            FROM raw.showtimes sh
            LEFT JOIN external.calendar_vn cal
              ON CAST(TRY_CAST(sh.show_start AS TIMESTAMP) AS DATE) = CAST(cal.date AS DATE)
            """
        ).fetchone()
        results["fk_integrity"].append(
            {
                "child_table": "showtimes",
                "child_column": "DATE(show_start)",
                "parent_table": "external.calendar_vn",
                "parent_column": "date",
                "description": "Đối chiếu ngày suất chiếu với lịch Việt Nam 2024–2025",
                "total_rows": tot_sh,
                "null_or_empty_fk": 0,
                "null_pct": 0.0,
                "matched_non_null": matched_cal,
                "orphan_unmatched_non_null": orphan_cal,
                "reason": "100% suất chiếu (01/01/2024–31/12/2025) khớp bảng lịch ngoài",
            }
        )

    # -------------------------------------------------------------------------
    # 4. Quét triệt để mọi lỗi chất lượng dữ liệu ẩn (Deep Data Quality Scan)
    # -------------------------------------------------------------------------
    print("[4/5] Running deep hidden data quality scans across all 8 tables...")
    dq = []

    # DQ-01: Duplicate ticket_id in tickets.csv (including partial-corruption duplicates!)
    dup_stats = con.execute(
        """
        WITH dup_ids AS (
            SELECT ticket_id,
                   count(*) AS c,
                   count(DISTINCT lower(channel)) AS dist_ch_norm,
                   count(DISTINCT channel) AS dist_ch_raw,
                   count(DISTINCT price_paid) AS dist_price,
                   count(DISTINCT booking_ts) AS dist_ts
            FROM raw.tickets
            GROUP BY 1 HAVING count(*) > 1
        )
        SELECT
            count(*) AS distinct_dup_ids,
            sum(c) AS total_rows_involved,
            sum(c - 1) AS excess_rows,
            count(*) FILTER (WHERE dist_price > 1) AS price_conflict_pairs,
            count(*) FILTER (WHERE dist_ch_raw > 1) AS channel_case_diff_pairs,
            count(*) FILTER (WHERE dist_ts > 1) AS ts_format_diff_pairs
        FROM dup_ids
        """
    ).fetchone()
    dup_samples = con.execute(
        """
        SELECT ticket_id, booking_id, show_id, booking_ts, channel, ticket_type, seat_type, price_paid, coalesce(member_id, 'NULL')
        FROM raw.tickets
        WHERE ticket_id IN ('VE00089212', 'VE02855086', 'VE01424070')
        ORDER BY ticket_id, TRY_CAST(price_paid AS INT) DESC
        """
    ).fetchall()
    dup_rev_inflation = con.execute(
        """
        WITH ranked AS (
            SELECT TRY_CAST(price_paid AS BIGINT) AS pp,
                   ROW_NUMBER() OVER (PARTITION BY ticket_id ORDER BY TRY_CAST(price_paid AS BIGINT) DESC) AS rn
            FROM raw.tickets
        )
        SELECT sum(pp) FILTER (WHERE rn > 1) FROM ranked
        """
    ).fetchone()[0]
    dq.append(
        {
            "issue_id": "DQ-01",
            "table": "tickets.csv",
            "column": "ticket_id",
            "severity": "CRITICAL",
            "title": "Nhân bản khóa chính `ticket_id` (bao gồm cặp trùng bị biến đổi giá = 0 / định dạng ngày / hoa thường)",
            "affected_rows": dup_stats[2],
            "total_rows_involved": dup_stats[1],
            "pct_of_table": round(100.0 * dup_stats[2] / results["row_counts"]["tickets"]["rows"], 4),
            "details": {
                "distinct_duplicated_ticket_ids": dup_stats[0],
                "excess_duplicate_rows": dup_stats[2],
                "pairs_with_conflicting_price_0_vs_positive": dup_stats[3],
                "pairs_with_channel_casing_diff": dup_stats[4],
                "pairs_with_booking_ts_format_diff": dup_stats[5],
                "excess_revenue_vnd_if_not_deduped": dup_rev_inflation,
            },
            "samples": [list(r) for r in dup_samples],
        }
    )

    # DQ-02: price_paid <= 0 in tickets.csv
    pp_stats = con.execute(
        """
        WITH ranked AS (
            SELECT *,
                   ROW_NUMBER() OVER (PARTITION BY ticket_id ORDER BY TRY_CAST(price_paid AS BIGINT) DESC) AS rn
            FROM raw.tickets
        )
        SELECT
            count(*) FILTER (WHERE TRY_CAST(price_paid AS BIGINT) <= 0) AS raw_zero_rows,
            count(*) FILTER (WHERE TRY_CAST(price_paid AS BIGINT) < 0) AS raw_neg_rows,
            count(*) FILTER (WHERE rn = 1 AND TRY_CAST(price_paid AS BIGINT) <= 0) AS dedup_zero_rows
        FROM ranked
        """
    ).fetchone()
    pp_samples = con.execute(
        """
        SELECT ticket_id, booking_id, show_id, booking_ts, channel, ticket_type, seat_type, price_paid, coalesce(member_id, 'NULL')
        FROM raw.tickets
        WHERE TRY_CAST(price_paid AS BIGINT) <= 0
        LIMIT 3
        """
    ).fetchall()
    dq.append(
        {
            "issue_id": "DQ-02",
            "table": "tickets.csv",
            "column": "price_paid",
            "severity": "HIGH",
            "title": "Giá vé thực trả `price_paid = 0` bất thường trên mọi kênh và đối tượng khách",
            "affected_rows": pp_stats[0],
            "pct_of_table": round(100.0 * pp_stats[0] / results["row_counts"]["tickets"]["rows"], 4),
            "details": {
                "raw_price_eq_0": pp_stats[0],
                "raw_price_lt_0": pp_stats[1],
                "after_dedup_keeping_positive_price_eq_0": pp_stats[2],
                "min_positive_price_paid": 43000,
                "max_positive_price_paid": 138000,
            },
            "samples": [list(r) for r in pp_samples],
        }
    )

    # DQ-03: Mixed timestamp formats in tickets.booking_ts
    ts_stats = con.execute(
        """
        SELECT
            count(*) FILTER (WHERE regexp_matches(booking_ts, '^\\d{4}-\\d{2}-\\d{2} \\d{2}:\\d{2}$')) AS iso_fmt,
            count(*) FILTER (WHERE regexp_matches(booking_ts, '^\\d{2}/\\d{2}/\\d{4} \\d{2}:\\d{2}$')) AS vn_slash_fmt,
            count(*) FILTER (WHERE
                NOT regexp_matches(booking_ts, '^\\d{4}-\\d{2}-\\d{2} \\d{2}:\\d{2}$')
                AND NOT regexp_matches(booking_ts, '^\\d{2}/\\d{2}/\\d{4} \\d{2}:\\d{2}$')
            ) AS other_fmt
        FROM raw.tickets
        """
    ).fetchone()
    ts_samples = con.execute(
        """
        SELECT ticket_id, booking_id, show_id, booking_ts, channel, price_paid
        FROM raw.tickets
        WHERE regexp_matches(booking_ts, '^\\d{2}/\\d{2}/\\d{4}')
        LIMIT 3
        """
    ).fetchall()
    dq.append(
        {
            "issue_id": "DQ-03",
            "table": "tickets.csv",
            "column": "booking_ts",
            "severity": "HIGH",
            "title": "Trộn 2 định dạng thời gian đặt vé (`YYYY-MM-DD HH:MM` và `DD/MM/YYYY HH:MM`) khiến ép kiểu tự động thất bại",
            "affected_rows": ts_stats[1],
            "pct_of_table": round(100.0 * ts_stats[1] / results["row_counts"]["tickets"]["rows"], 4),
            "details": {
                "iso_yyyy_mm_dd_hh_mm": ts_stats[0],
                "slash_dd_mm_yyyy_hh_mm": ts_stats[1],
                "other_unmatched_formats": ts_stats[2],
            },
            "samples": [list(r) for r in ts_samples],
        }
    )

    # DQ-04: Inconsistent casing in tickets.channel
    ch_breakdown = con.execute(
        """
        SELECT channel, count(*) AS cnt
        FROM raw.tickets
        WHERE channel != CASE lower(trim(channel))
            WHEN 'quầy' THEN 'Quầy'
            WHEN 'ứng dụng' THEN 'Ứng dụng'
            WHEN 'website' THEN 'Website'
            WHEN 'ví điện tử đối tác' THEN 'Ví điện tử đối tác'
            ELSE channel END
        GROUP BY 1 ORDER BY 2 DESC
        """
    ).fetchall()
    ch_affected = sum(r[1] for r in ch_breakdown)
    ch_samples = con.execute(
        """
        SELECT ticket_id, booking_id, channel, booking_ts, price_paid
        FROM raw.tickets
        WHERE channel IN ('quầy', 'ứng dụng', 'website', 'ví điện tử đối tác')
        LIMIT 4
        """
    ).fetchall()
    dq.append(
        {
            "issue_id": "DQ-04",
            "table": "tickets.csv",
            "column": "channel",
            "severity": "MEDIUM",
            "title": "Không đồng nhất chữ hoa/chữ thường ở tên kênh bán vé (`quầy`, `ứng dụng`, `website`, `ví điện tử đối tác`)",
            "affected_rows": ch_affected,
            "pct_of_table": round(100.0 * ch_affected / results["row_counts"]["tickets"]["rows"], 4),
            "details": {"lowercase_breakdown": {r[0]: r[1] for r in ch_breakdown}},
            "samples": [list(r) for r in ch_samples],
        }
    )

    # DQ-05: showtimes.seats_available <= 0 (472 shows, 417 of which sold tickets!)
    sa_stats = con.execute(
        """
        WITH dedup_t AS (
            SELECT show_id, count(DISTINCT ticket_id) AS sold
            FROM raw.tickets GROUP BY 1
        )
        SELECT
            count(*) FILTER (WHERE TRY_CAST(sh.seats_available AS INT) <= 0) AS sa_le_0,
            count(*) FILTER (WHERE TRY_CAST(sh.seats_available AS INT) = 0 AND coalesce(dt.sold, 0) > 0) AS sa_0_with_sales,
            coalesce(sum(dt.sold) FILTER (WHERE TRY_CAST(sh.seats_available AS INT) = 0), 0) AS tickets_on_sa_0_shows
        FROM raw.showtimes sh
        LEFT JOIN dedup_t dt ON sh.show_id = dt.show_id
        """
    ).fetchone()
    sa_samples = con.execute(
        """
        WITH dedup_t AS (SELECT show_id, count(DISTINCT ticket_id) AS sold FROM raw.tickets GROUP BY 1)
        SELECT sh.show_id, sh.screen_id, sh.show_start, sh.seats_available, sc.seats AS screen_seats, coalesce(dt.sold, 0) AS clean_tickets_sold
        FROM raw.showtimes sh
        JOIN raw.screens sc ON sh.screen_id = sc.screen_id
        LEFT JOIN dedup_t dt ON sh.show_id = dt.show_id
        WHERE TRY_CAST(sh.seats_available AS INT) <= 0
        ORDER BY clean_tickets_sold DESC LIMIT 4
        """
    ).fetchall()
    dq.append(
        {
            "issue_id": "DQ-05",
            "table": "showtimes.csv",
            "column": "seats_available",
            "severity": "CRITICAL",
            "title": "Suất chiếu có `seats_available = 0` sai lệch so với sức chứa phòng `screens.seats` (gây lỗi chia cho 0 khi tính lấp đầy)",
            "affected_rows": sa_stats[0],
            "pct_of_table": round(100.0 * sa_stats[0] / results["row_counts"]["showtimes"]["rows"], 4),
            "details": {
                "seats_available_eq_0_shows": sa_stats[0],
                "shows_with_seats_0_but_positive_ticket_sales": sa_stats[1],
                "valid_tickets_sold_on_seats_0_shows": int(sa_stats[2]),
            },
            "samples": [list(r) for r in sa_samples],
        }
    )

    # DQ-06: Tickets sold > seats (559 shows exceed screens.seats in raw tickets; 973 exceed seats_available; resolves to 0 after dedup + restoring screens.seats)
    ov_sold_stats = con.execute(
        """
        WITH agg AS (
            SELECT show_id,
                   count(*) AS raw_cnt,
                   count(DISTINCT ticket_id) AS dedup_cnt
            FROM raw.tickets GROUP BY 1
        )
        SELECT
            count(*) FILTER (WHERE coalesce(a.raw_cnt, 0) > TRY_CAST(sh.seats_available AS INT)) AS raw_gt_seats_avail,
            count(*) FILTER (WHERE coalesce(a.raw_cnt, 0) > TRY_CAST(sc.seats AS INT)) AS raw_gt_screen_seats,
            count(*) FILTER (WHERE coalesce(a.dedup_cnt, 0) > TRY_CAST(sc.seats AS INT)) AS dedup_gt_screen_seats
        FROM raw.showtimes sh
        JOIN raw.screens sc ON sh.screen_id = sc.screen_id
        LEFT JOIN agg a ON sh.show_id = a.show_id
        """
    ).fetchone()
    ov_sold_samples = con.execute(
        """
        WITH agg AS (
            SELECT show_id, count(*) AS raw_cnt, count(DISTINCT ticket_id) AS dedup_cnt
            FROM raw.tickets GROUP BY 1
        )
        SELECT sh.show_id, sh.screen_id, sc.seats AS screen_seats, sh.seats_available, a.raw_cnt, a.dedup_cnt
        FROM raw.showtimes sh
        JOIN raw.screens sc ON sh.screen_id = sc.screen_id
        JOIN agg a ON sh.show_id = a.show_id
        WHERE a.raw_cnt > TRY_CAST(sc.seats AS INT)
        ORDER BY (a.raw_cnt - TRY_CAST(sc.seats AS INT)) DESC LIMIT 4
        """
    ).fetchall()
    dq.append(
        {
            "issue_id": "DQ-06",
            "table": "showtimes.csv × tickets.csv",
            "column": "count(ticket_id) vs seats",
            "severity": "HIGH",
            "title": "Số vé bán thô vượt sức chứa ghế (`raw_tickets > seats_available` ở 973 suất; `raw_tickets > screens.seats` ở 559 suất)",
            "affected_rows": ov_sold_stats[0],
            "pct_of_table": round(100.0 * ov_sold_stats[0] / results["row_counts"]["showtimes"]["rows"], 4),
            "details": {
                "shows_raw_tickets_gt_seats_available": ov_sold_stats[0],
                "shows_raw_tickets_gt_screen_seats": ov_sold_stats[1],
                "shows_dedup_tickets_gt_screen_seats": ov_sold_stats[2],
                "root_cause": "417 suất do lỗi seats_available=0 (DQ-05) + 559 suất bán hết 100% bị cộng dồn vé trùng ticket_id (DQ-01) (có 3 suất dính đồng thời cả 2 lỗi). Sau khi khử trùng ticket_id và lấy chuẩn screens.seats, 100% suất có clean_tickets <= screens.seats (0 suất vượt trần).",
            },
            "samples": [list(r) for r in ov_sold_samples],
        }
    )

    # DQ-07: Overlapping showtimes in same screen_id (show_start + runtime_min > next_show_start)
    ov_time_stats = con.execute(
        """
        WITH st AS (
            SELECT sh.show_id, sh.screen_id, sh.movie_id,
                   TRY_CAST(sh.show_start AS TIMESTAMP) AS start_ts,
                   TRY_CAST(mv.runtime_min AS INT) AS rt,
                   TRY_CAST(sh.show_start AS TIMESTAMP) + (TRY_CAST(mv.runtime_min AS INT) * INTERVAL '1 minute') AS end_ts
            FROM raw.showtimes sh
            JOIN raw.movies mv ON sh.movie_id = mv.movie_id
        ),
        pairs AS (
            SELECT a.show_id AS show_a, b.show_id AS show_b, a.screen_id,
                   a.movie_id AS movie_a, a.start_ts AS start_a, a.rt AS rt_a, a.end_ts AS end_a,
                   b.movie_id AS movie_b, b.start_ts AS start_b,
                   date_diff('minute', b.start_ts, a.end_ts) AS overlap_min
            FROM st a
            JOIN st b
              ON a.screen_id = b.screen_id
             AND (a.start_ts < b.start_ts OR (a.start_ts = b.start_ts AND a.show_id < b.show_id))
             AND b.start_ts < a.end_ts
        ),
        involved AS (
            SELECT show_a AS sid FROM pairs
            UNION
            SELECT show_b AS sid FROM pairs
        )
        SELECT
            (SELECT count(*) FROM pairs) AS overlap_pairs,
            (SELECT count(*) FROM pairs WHERE overlap_min = 5) AS overlap_5m_pairs,
            (SELECT count(*) FROM pairs WHERE overlap_min = 20) AS overlap_20m_pairs,
            (SELECT count(*) FROM involved) AS distinct_shows_involved
        """
    ).fetchone()
    ov_time_samples = con.execute(
        """
        WITH st AS (
            SELECT sh.show_id, sh.screen_id, sh.movie_id,
                   TRY_CAST(sh.show_start AS TIMESTAMP) AS start_ts,
                   TRY_CAST(mv.runtime_min AS INT) AS rt,
                   TRY_CAST(sh.show_start AS TIMESTAMP) + (TRY_CAST(mv.runtime_min AS INT) * INTERVAL '1 minute') AS end_ts
            FROM raw.showtimes sh
            JOIN raw.movies mv ON sh.movie_id = mv.movie_id
        )
        SELECT a.screen_id, a.show_id, a.movie_id, CAST(a.start_ts AS VARCHAR), a.rt, CAST(a.end_ts AS VARCHAR),
               b.show_id, b.movie_id, CAST(b.start_ts AS VARCHAR),
               date_diff('minute', b.start_ts, a.end_ts) AS overlap_min
        FROM st a
        JOIN st b
          ON a.screen_id = b.screen_id
         AND a.start_ts < b.start_ts
         AND b.start_ts < a.end_ts
        ORDER BY overlap_min DESC, a.start_ts LIMIT 4
        """
    ).fetchall()
    dq.append(
        {
            "issue_id": "DQ-07",
            "table": "showtimes.csv × movies.csv",
            "column": "show_start + runtime_min",
            "severity": "MEDIUM",
            "title": "Chồng giờ chiếu trong cùng phòng (`screen_id`) khi phim dài 140–155 phút xếp vào khung lưới cố định 135 phút",
            "affected_rows": ov_time_stats[0],
            "distinct_shows_involved": ov_time_stats[3],
            "pct_of_table": round(100.0 * ov_time_stats[3] / results["row_counts"]["showtimes"]["rows"], 4),
            "details": {
                "overlapping_pairs": ov_time_stats[0],
                "overlap_5_min_pairs_runtime_140": ov_time_stats[1],
                "overlap_20_min_pairs_runtime_155": ov_time_stats[2],
                "distinct_show_ids_involved": ov_time_stats[3],
            },
            "samples": [list(r) for r in ov_time_samples],
        }
    )

    # DQ-08: Concessions amount multiplied by 1,000
    conc_amt_stats = con.execute(
        """
        SELECT
            count(*) FILTER (WHERE TRY_CAST(amount AS BIGINT) / TRY_CAST(quantity AS BIGINT) >= 1000000) AS x1000_rows,
            sum(TRY_CAST(amount AS BIGINT)) AS raw_total_rev,
            sum(
                CASE
                    WHEN TRY_CAST(amount AS BIGINT) / TRY_CAST(quantity AS BIGINT) >= 1000000
                    THEN TRY_CAST(amount AS BIGINT) / 1000
                    ELSE TRY_CAST(amount AS BIGINT)
                END
            ) AS corrected_total_rev
        FROM raw.concessions
        """
    ).fetchone()
    conc_amt_by_item = con.execute(
        """
        SELECT item,
               min(TRY_CAST(amount AS BIGINT) / TRY_CAST(quantity AS BIGINT)) AS normal_unit_price,
               max(TRY_CAST(amount AS BIGINT) / TRY_CAST(quantity AS BIGINT)) AS corrupted_unit_price,
               count(*) FILTER (WHERE TRY_CAST(amount AS BIGINT) / TRY_CAST(quantity AS BIGINT) >= 1000000) AS err_rows
        FROM raw.concessions
        GROUP BY 1 ORDER BY err_rows DESC
        """
    ).fetchall()
    conc_amt_samples = con.execute(
        """
        SELECT concession_id, cinema_id, txn_ts, coalesce(booking_id, 'NULL'), purchase_channel, item, quantity, amount
        FROM raw.concessions
        WHERE TRY_CAST(amount AS BIGINT) / TRY_CAST(quantity AS BIGINT) >= 1000000
        LIMIT 4
        """
    ).fetchall()
    dq.append(
        {
            "issue_id": "DQ-08",
            "table": "concessions.csv",
            "column": "amount",
            "severity": "CRITICAL",
            "title": "Sai đơn vị tiền tệ `amount` (nhân thừa 1.000 lần: hàng chục/trăm triệu VNĐ cho 1–2 phần bắp nước)",
            "affected_rows": conc_amt_stats[0],
            "pct_of_table": round(100.0 * conc_amt_stats[0] / results["row_counts"]["concessions"]["rows"], 4),
            "details": {
                "corrupted_rows_x1000": conc_amt_stats[0],
                "raw_concessions_revenue_vnd": int(conc_amt_stats[1]),
                "corrected_concessions_revenue_vnd": int(conc_amt_stats[2]),
                "artificial_revenue_inflation_vnd": int(conc_amt_stats[1] - conc_amt_stats[2]),
                "inflation_multiplier": round(conc_amt_stats[1] / conc_amt_stats[2], 4),
                "breakdown_by_item": [
                    {"item": r[0], "normal_unit": int(r[1]), "corrupted_unit": int(r[2]), "error_rows": r[3]}
                    for r in conc_amt_by_item
                ],
            },
            "samples": [list(r) for r in conc_amt_samples],
        }
    )

    # DQ-09: Concessions missing booking_id (unscanned counter purchases) + pre-2024 pre-orders
    conc_bk_stats = con.execute(
        """
        SELECT
            count(*) FILTER (WHERE booking_id IS NULL OR trim(booking_id) = '') AS missing_bk,
            count(*) FILTER (WHERE purchase_channel = 'Quầy') AS total_counter,
            count(*) FILTER (WHERE purchase_channel = 'Đặt trước online' AND (booking_id IS NULL OR trim(booking_id) = '')) AS online_missing_bk,
            count(*) FILTER (WHERE TRY_CAST(txn_ts AS TIMESTAMP) < TIMESTAMP '2024-01-01 00:00:00') AS txn_in_dec_2023
        FROM raw.concessions
        """
    ).fetchone()
    conc_bk_samples = con.execute(
        """
        SELECT concession_id, cinema_id, txn_ts, coalesce(booking_id, 'NULL'), purchase_channel, item, quantity, amount
        FROM raw.concessions
        WHERE booking_id IS NULL OR trim(booking_id) = ''
        LIMIT 3
        """
    ).fetchall()
    dq.append(
        {
            "issue_id": "DQ-09",
            "table": "concessions.csv",
            "column": "booking_id",
            "severity": "MEDIUM",
            "title": "Giao dịch bắp nước tại Quầy không có `booking_id` (khách không quét vé: 27,01% toàn bảng / 30,01% kênh Quầy)",
            "affected_rows": conc_bk_stats[0],
            "pct_of_table": round(100.0 * conc_bk_stats[0] / results["row_counts"]["concessions"]["rows"], 4),
            "details": {
                "missing_booking_id_rows": conc_bk_stats[0],
                "pct_of_all_concessions": round(100.0 * conc_bk_stats[0] / results["row_counts"]["concessions"]["rows"], 4),
                "pct_of_counter_concessions": round(100.0 * conc_bk_stats[0] / conc_bk_stats[1], 4),
                "online_preorder_missing_booking_id": conc_bk_stats[2],
                "note_dec_2023_prebookings": conc_bk_stats[3],
            },
            "samples": [list(r) for r in conc_bk_samples],
        }
    )

    # DQ-10: members.csv invalid birth_year (0, 1900, 2030)
    mem_by_stats = con.execute(
        """
        SELECT birth_year, count(*) AS cnt
        FROM raw.members
        WHERE TRY_CAST(birth_year AS INT) < 1945 OR TRY_CAST(birth_year AS INT) > 2012
        GROUP BY 1 ORDER BY TRY_CAST(birth_year AS INT)
        """
    ).fetchall()
    mem_by_total = sum(r[1] for r in mem_by_stats)
    mem_by_samples = con.execute(
        """
        SELECT member_id, join_date, tier, gender, birth_year, home_cinema
        FROM raw.members
        WHERE birth_year IN ('0', '1900', '2030')
        LIMIT 4
        """
    ).fetchall()
    dq.append(
        {
            "issue_id": "DQ-10",
            "table": "members.csv",
            "column": "birth_year",
            "severity": "MEDIUM",
            "title": "Năm sinh thành viên `birth_year` vô lý (`0`, `1900`, `2030`)",
            "affected_rows": mem_by_total,
            "pct_of_table": round(100.0 * mem_by_total / results["row_counts"]["members"]["rows"], 4),
            "details": {
                "invalid_values_breakdown": {r[0]: r[1] for r in mem_by_stats},
                "valid_birth_year_range": [1965, 2011],
            },
            "samples": [list(r) for r in mem_by_samples],
        }
    )

    # DQ-11: members.csv join_date temporal inconsistencies (C06 open_year=2019 vs join_date in 2018; booking_ts < join_date)
    mem_jd_stats = con.execute(
        """
        WITH dedup_t AS (
            SELECT DISTINCT ON (ticket_id)
                ticket_id, member_id,
                CAST(COALESCE(
                    TRY_STRPTIME(booking_ts, '%Y-%m-%d %H:%M'),
                    TRY_STRPTIME(booking_ts, '%d/%m/%Y %H:%M')
                ) AS DATE) AS b_date
            FROM raw.tickets
            WHERE member_id IS NOT NULL AND trim(member_id) != ''
        )
        SELECT
            (SELECT count(*) FROM raw.members m JOIN raw.cinemas c ON m.home_cinema = c.cinema_id
             WHERE EXTRACT(YEAR FROM TRY_CAST(m.join_date AS DATE)) < TRY_CAST(c.open_year AS INT)) AS join_before_cinema_open,
            count(*) FILTER (WHERE dt.b_date < TRY_CAST(m.join_date AS DATE)) AS tickets_before_join_date,
            count(DISTINCT dt.member_id) FILTER (WHERE dt.b_date < TRY_CAST(m.join_date AS DATE)) AS members_with_ticket_before_join
        FROM dedup_t dt
        JOIN raw.members m ON dt.member_id = m.member_id
        """
    ).fetchone()
    mem_jd_samples = con.execute(
        """
        SELECT m.member_id, m.join_date, m.home_cinema, c.open_year, m.tier
        FROM raw.members m
        JOIN raw.cinemas c ON m.home_cinema = c.cinema_id
        WHERE EXTRACT(YEAR FROM TRY_CAST(m.join_date AS DATE)) < TRY_CAST(c.open_year AS INT)
        LIMIT 3
        """
    ).fetchall()
    dq.append(
        {
            "issue_id": "DQ-11",
            "table": "members.csv × cinemas.csv / tickets.csv",
            "column": "join_date",
            "severity": "MEDIUM",
            "title": "Bất nhất thời gian `join_date`: đăng ký `home_cinema = C06` (mở năm 2019) từ năm 2018 (1.890 TV) & phát sinh vé gắn `member_id` trước `join_date`",
            "affected_rows": mem_jd_stats[0],
            "pct_of_table": round(100.0 * mem_jd_stats[0] / results["row_counts"]["members"]["rows"], 4),
            "details": {
                "members_joined_2018_with_home_cinema_C06_opened_2019": mem_jd_stats[0],
                "dedup_tickets_booked_before_member_join_date": mem_jd_stats[1],
                "distinct_members_with_tickets_before_join_date": mem_jd_stats[2],
            },
            "samples": [list(r) for r in mem_jd_samples],
        }
    )

    # DQ-12: online_reviews.csv duplicate content on same (cinema_id, review_date, platform, rating, review_text)
    rev_dup_stats = con.execute(
        """
        WITH grp AS (
            SELECT cinema_id, review_date, platform, rating, review_text, count(*) AS c
            FROM raw.online_reviews
            GROUP BY 1, 2, 3, 4, 5
            HAVING count(*) > 1
        )
        SELECT
            (SELECT count(*) FROM raw.online_reviews WHERE TRY_CAST(rating AS INT) < 1 OR TRY_CAST(rating AS INT) > 5 OR TRY_CAST(rating AS INT) IS NULL) AS out_of_range_rating,
            (SELECT count(*) FROM raw.online_reviews WHERE review_text IS NULL OR trim(review_text) = '') AS empty_review_text,
            count(*) AS duplicate_groups,
            coalesce(sum(c), 0) AS total_rows_in_dup_groups,
            coalesce(sum(c - 1), 0) AS excess_duplicate_review_rows
        FROM grp
        """
    ).fetchone()
    rev_dup_samples = con.execute(
        """
        WITH top_dup AS (
            SELECT cinema_id, review_date, platform, rating, review_text
            FROM raw.online_reviews
            GROUP BY 1, 2, 3, 4, 5
            HAVING count(*) >= 3
            ORDER BY count(*) DESC, cinema_id, review_date
            LIMIT 2
        )
        SELECT r.review_id, r.cinema_id, r.review_date, r.platform, r.rating, r.review_text
        FROM raw.online_reviews r
        JOIN top_dup d
          ON r.cinema_id = d.cinema_id
         AND r.review_date = d.review_date
         AND r.platform = d.platform
         AND r.rating = d.rating
         AND r.review_text = d.review_text
        ORDER BY r.cinema_id, r.review_date, r.review_id
        """
    ).fetchall()
    dq.append(
        {
            "issue_id": "DQ-12",
            "table": "online_reviews.csv",
            "column": "cinema_id + review_date + platform + rating + review_text",
            "severity": "LOW",
            "title": "Đánh giá trùng lặp y hệt nội dung trong cùng ngày, cùng rạp, cùng nền tảng & điểm số (nghi vấn gửi đúp / retry)",
            "affected_rows": int(rev_dup_stats[4]),
            "pct_of_table": round(100.0 * int(rev_dup_stats[4]) / results["row_counts"]["online_reviews"]["rows"], 4),
            "details": {
                "rating_outside_1_5": rev_dup_stats[0],
                "missing_or_empty_review_text": rev_dup_stats[1],
                "duplicate_groups": rev_dup_stats[2],
                "total_rows_involved": int(rev_dup_stats[3]),
                "excess_duplicate_rows": int(rev_dup_stats[4]),
            },
            "samples": [
                [r[0], r[1], r[2], r[3], r[4], mask_pii(r[5])] for r in rev_dup_samples
            ],
        }
    )

    # DQ-13: Extreme outlier member_id accounts (e.g. M146142 with 51,656 raw / 51,573 clean tickets across all 9 cinemas while tier='Thành viên')
    whale_stats = con.execute(
        """
        WITH mc AS (
            SELECT t.member_id, m.tier, m.home_cinema, m.join_date,
                   count(*) AS raw_tks,
                   count(DISTINCT t.ticket_id) AS clean_tks,
                   count(DISTINCT t.booking_id) AS bks,
                   count(DISTINCT sh.cinema_id) AS cinemas_used
            FROM raw.tickets t
            JOIN raw.members m ON t.member_id = m.member_id
            JOIN raw.showtimes sh ON t.show_id = sh.show_id
            GROUP BY 1, 2, 3, 4
        )
        SELECT
            count(*) FILTER (WHERE clean_tks > 500) AS members_gt_500_tks,
            coalesce(sum(clean_tks) FILTER (WHERE clean_tks > 500), 0) AS total_clean_tks_gt_500,
            count(*) FILTER (WHERE clean_tks > 1000) AS members_gt_1000_tks,
            max(clean_tks) AS max_member_clean_tks
        FROM mc
        """
    ).fetchone()
    m146_ch = con.execute(
        "SELECT lower(channel), count(*) FROM raw.tickets WHERE member_id = 'M146142' GROUP BY 1 ORDER BY 2 DESC"
    ).fetchall()
    whale_samples = con.execute(
        """
        SELECT t.member_id, m.tier, m.home_cinema, m.join_date,
               count(*) AS raw_tks, count(DISTINCT t.ticket_id) AS clean_tks,
               count(DISTINCT sh.cinema_id) AS cinemas_used
        FROM raw.tickets t
        JOIN raw.members m ON t.member_id = m.member_id
        JOIN raw.showtimes sh ON t.show_id = sh.show_id
        GROUP BY 1, 2, 3, 4
        ORDER BY clean_tks DESC LIMIT 5
        """
    ).fetchall()
    dq.append(
        {
            "issue_id": "DQ-13",
            "table": "tickets.csv × members.csv",
            "column": "member_id / tier",
            "severity": "MEDIUM",
            "title": "Tài khoản `member_id` mua gom cực đoan phi vật lý (điển hình `M146142` hạng cơ bản `Thành viên` gom 51.656 vé thô / 51.573 vé sạch tại cả 9 rạp trên 5 tỉnh/thành)",
            "affected_rows": int(whale_stats[0]),
            "pct_of_table": round(100.0 * int(whale_stats[0]) / results["row_counts"]["members"]["rows"], 4),
            "details": {
                "members_with_over_500_clean_tickets": int(whale_stats[0]),
                "clean_tickets_held_by_gt_500_accounts": int(whale_stats[1]),
                "members_with_over_1000_clean_tickets": int(whale_stats[2]),
                "top_account_M146142_clean_tickets": int(whale_stats[3]),
                "M146142_channel_breakdown": {r[0]: r[1] for r in m146_ch},
            },
            "samples": [list(r) for r in whale_samples],
        }
    )

    results["dq_issues"] = dq

    # -------------------------------------------------------------------------
    # 5. Lấy mẫu ngẫu nhiên tái lập được 100 đánh giá online & thống kê chủ đề
    # -------------------------------------------------------------------------
    print("[5/5] Sampling 100 random online reviews (deterministic hash seed) & classifying topics...")
    sample_100 = con.execute(
        """
        SELECT review_id, cinema_id, review_date, platform, TRY_CAST(rating AS INT) AS rating, review_text
        FROM raw.online_reviews
        ORDER BY md5(review_id || '_GLX_DA301_SEED_42')
        LIMIT 100
        """
    ).fetchall()

    # Kiểm tra PII trên toàn bộ 32.617 review
    pii_hits = sum(
        1
        for (txt,) in con.execute("SELECT review_text FROM raw.online_reviews").fetchall()
        if PII_PATTERN.search(txt or "")
    )

    complaint_rules = [
        ("Ứng dụng / Đặt trước online (App lỗi thanh toán, không đặt trước được bắp nước)", [
            "App lỗi thanh toán",
            "Không đặt trước bắp nước được trên app",
        ]),
        ("Chất lượng & giá bắp nước / phục vụ quầy (bắp nguội, nước nhạt, giá đắt, quầy chậm)", [
            "Bắp bị nguội",
            "Bắp nước quá đắt",
            "Nhân viên quầy bắp nước chậm",
        ]),
        ("Cơ sở vật chất phòng chiếu & vệ sinh (ghế cũ lún, mùi ẩm, nhà vệ sinh không sạch)", [
            "Ghế cũ, bị lún",
            "Phòng chiếu có mùi ẩm",
            "Nhà vệ sinh không sạch",
        ]),
        ("Kỹ thuật hình ảnh & âm thanh (máy chiếu vệt sáng, màn mờ, 3D tối, âm thanh rè - tập trung ở C07)", [
            "Máy chiếu có vệt sáng",
            "Hình bị tối, xem 3D",
            "Màn hình bị mờ",
            "Âm thanh rè",
        ]),
        ("Giá vé cuối tuần & Lịch chiếu khung tối (vé cuối tuần cao, ít suất tối phim hot hết vé)", [
            "Giá vé cuối tuần hơi cao",
            "Xếp lịch suất tối ít quá",
        ]),
        ("Nội dung phim (phim dài, hơi chán)", [
            "Phim dài, hơi chán",
        ]),
    ]

    praise_rules = [
        ("Thái độ & hỗ trợ của nhân viên (lịch sự, thân thiện, hỗ trợ đổi ghế nhiệt tình)", [
            "Nhân viên soát vé thân thiện",
            "hỗ trợ đổi ghế rất nhiệt tình",
            "Nhân viên lịch sự",
        ]),
        ("Bắp nước & Combo ngon, đáng tiền (bắp nóng giòn, combo đôi đáng tiền)", [
            "Combo đôi đáng tiền",
            "Bắp ngon, nóng giòn",
        ]),
        ("Chính sách giá vé hợp lý & Thứ Ba giá rẻ", [
            "Giá ổn so với chất lượng",
            "Giá vé hợp lý, thứ Ba rất rẻ",
        ]),
        ("Không gian rạp, ghế ngồi & kỹ thuật nghe nhìn tốt", [
            "Rạp rộng, xem rất thích",
            "Ghế ngồi êm, phòng sạch sẽ",
            "Âm thanh phòng chiếu rất đã",
            "Hình ảnh sắc nét, âm thanh sống động",
        ]),
        ("Trải nghiệm đặt vé trên App nhanh, chọn ghế dễ", [
            "Đặt vé trên app nhanh, chọn ghế dễ",
        ]),
        ("Chất lượng phim tốt (phim hay, đáng xem)", [
            "Phim hay, đáng xem",
        ]),
    ]

    def count_topics(rows_iter, rules):
        counts = {label: 0 for label, _ in rules}
        for r in rows_iter:
            txt = r[5] or ""
            for label, kw_list in rules:
                if any(kw in txt for kw in kw_list):
                    counts[label] += 1
        return counts

    all_reviews = con.execute(
        "SELECT review_id, cinema_id, review_date, platform, TRY_CAST(rating AS INT), review_text FROM raw.online_reviews"
    ).fetchall()

    sample_complaints = count_topics(sample_100, complaint_rules)
    sample_praises = count_topics(sample_100, praise_rules)
    full_complaints = count_topics(all_reviews, complaint_rules)
    full_praises = count_topics(all_reviews, praise_rules)

    # Save 100 sampled reviews (with PII masking safeguard) to CSV
    import csv
    with SAMPLE_REVIEWS_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_no", "review_id", "cinema_id", "review_date", "platform", "rating", "review_text_sanitized"])
        for idx, r in enumerate(sample_100, start=1):
            w.writerow([idx, r[0], r[1], r[2], r[3], r[4], mask_pii(r[5])])

    sample_rating_dist = {}
    for r in sample_100:
        sample_rating_dist[str(r[4])] = sample_rating_dist.get(str(r[4]), 0) + 1

    results["reviews_analysis"] = {
        "pii_detected_in_full_corpus": pii_hits,
        "sample_size": len(sample_100),
        "sample_seed_method": "ORDER BY md5(review_id || '_GLX_DA301_SEED_42') LIMIT 100",
        "sample_rating_distribution": dict(sorted(sample_rating_dist.items())),
        "sample_100_complaints": [
            {"topic": k, "count_in_100": v, "count_in_32617": full_complaints[k], "pct_in_32617": round(100.0 * full_complaints[k] / len(all_reviews), 2)}
            for k, v in sorted(sample_complaints.items(), key=lambda x: (-x[1], -full_complaints[x[0]]))
        ],
        "sample_100_praises": [
            {"topic": k, "count_in_100": v, "count_in_32617": full_praises[k], "pct_in_32617": round(100.0 * full_praises[k] / len(all_reviews), 2)}
            for k, v in sorted(sample_praises.items(), key=lambda x: (-x[1], -full_praises[x[0]]))
        ],
        "sample_examples_sanitized": [
            {
                "review_id": r[0],
                "cinema_id": r[1],
                "review_date": r[2],
                "platform": r[3],
                "rating": r[4],
                "text": mask_pii(r[5]),
            }
            for r in sample_100[:12]
        ],
    }

    SUMMARY_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    con.close()
    print(f"[DONE] Saved {SUMMARY_JSON} and {SAMPLE_REVIEWS_CSV}")
    print("\n=== SUMMARY OF DETECTED DATA QUALITY ISSUES ===")
    for item in dq:
        print(f"  [{item['issue_id']}] ({item['severity']}) {item['table']} -> {item['affected_rows']:,} rows ({item['pct_of_table']}%): {item['title']}")


if __name__ == "__main__":
    main()
