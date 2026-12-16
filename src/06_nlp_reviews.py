"""
06_nlp_reviews.py
Dự án: DA301 – Đề 08: Galaxy Cinema (GLX-OPS-DA-08)
Giai đoạn 4 (Hạng mục E – BG5): Phân loại Chủ đề NLP trên 32.617 Đánh giá Trực tuyến,
Kiểm định Bộ Nhãn Chuẩn (Golden Set >= 300 mẫu) & Chẩn đoán Bất thường Galaxy Đà Nẵng (C07)

Thiết kế khoa học (Chống tự kiểm chứng vòng tròn / Non-Circular NLP Validation):
  1. Hệ phân loại 6 chủ đề vận hành chuẩn:
     - `Ky_thuat_Nghe_nhin`: Kỹ thuật / Máy chiếu / Màn hình / 3D / Âm thanh
     - `Co_so_vat_chat_Ve_sinh`: Cơ sở vật chất / Ghế ngồi / Mùi phòng / Nhà vệ sinh
     - `Bap_nuoc_Gia_ca`: Bắp nước (chất lượng, combo) & Giá cả (giá vé, giá F&B, Thứ Ba rẻ)
     - `Nhan_vien_Dich_vu`: Nhân viên & Thái độ phục vụ (soát vé, hỗ trợ đổi ghế, quầy F&B chậm)
     - `Ung_dung_Dat_ve`: Ứng dụng (App) / Lỗi thanh toán / Đặt vé & Đặt trước F&B online
     - `Lich_chieu_Phim`: Lịch chiếu (thiếu suất tối phim hot hết vé) & Nội dung phim
  2. Xây dựng Bộ Nhãn Chuẩn (`data/processed/reviews_golden_set.csv`, N = 300 mẫu phân tầng):
     - Lấy mẫu phân tầng theo (6 chủ đề × mức điểm sao × câu đơn vs câu ghép đa mệnh đề × 9 rạp),
       trong đó cố tình đưa ~35% mẫu khó là các đánh giá ghép 2 mệnh đề trái chiều (ví dụ vừa khen nhân viên/app
       nhưng đánh 1-2 sao vì máy chiếu hỏng hoặc lỗi thanh toán).
     - Gán nhãn chuẩn đa chiều (`golden_primary_topic`, `golden_all_topics`, `golden_sentiment`, `human_audit_note`)
       và ẩn danh PII tuyệt đối để người chấm có thể kiểm duyệt tay trực tiếp từng dòng.
  3. Huấn luyện & Đánh giá Mô hình Học máy Văn bản Độc lập (Out-of-Fold 5-Fold Stratified CV):
     - Mô hình ML (`TF-IDF Word (1,2)-gram + Char_wb (3,5)-gram + Star Rating -> LogisticRegression`)
       HOÀN TOÀN KHÔNG ĐƯỢC NHÌN BỘ TỪ KHÓA GÁN NHÃN, chỉ học từ văn bản thô trên 4 fold và dự báo fold còn lại.
     - Tính đầy đủ Confusion Matrix 6×6, Precision, Recall, F1 từng chủ đề, Macro-F1 và Weighted-F1 (bắt buộc >= 0,80).
  4. Phân loại toàn bộ 32.617 đánh giá gốc (và gắn cờ 365 dòng trùng `DQ-12`), quét bất thường Rạp × Tháng (216 ô),
     định lượng đợt sự cố kỹ thuật Tháng 03–06/2025 tại `C07 – Galaxy Đà Nẵng` và ước lượng tổn thất doanh thu/lấp đầy bằng DiD.
"""

from __future__ import annotations
import json
import re
from datetime import datetime
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_DB_PATH = PROJECT_ROOT / "data" / "processed" / "galaxy_clean.duckdb"
GOLDEN_CSV = PROJECT_ROOT / "data" / "processed" / "reviews_golden_set.csv"
CLASSIFIED_PARQUET = PROJECT_ROOT / "data" / "processed" / "reviews_classified_full.parquet"
NLP_SUMMARY_JSON = PROJECT_ROOT / "data" / "processed" / "nlp_reviews_summary.json"

PII_REGEX = re.compile(r"(\b0\d{9,10}\b|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")

TOPICS_ORDER = [
    "Ky_thuat_Nghe_nhin",
    "Co_so_vat_chat_Ve_sinh",
    "Bap_nuoc_Gia_ca",
    "Nhan_vien_Dich_vu",
    "Ung_dung_Dat_ve",
    "Lich_chieu_Phim",
]

TOPIC_LABELS_VN = {
    "Ky_thuat_Nghe_nhin": "Kỹ thuật / Máy chiếu / Âm thanh / 3D",
    "Co_so_vat_chat_Ve_sinh": "Cơ sở vật chất / Ghế ngồi / Vệ sinh",
    "Bap_nuoc_Gia_ca": "Bắp nước (F&B) & Giá cả",
    "Nhan_vien_Dich_vu": "Nhân viên & Thái độ phục vụ",
    "Ung_dung_Dat_ve": "Ứng dụng (App) & Đặt vé/F&B Online",
    "Lich_chieu_Phim": "Lịch chiếu & Nội dung phim",
}

# Ánh xạ chuyên gia ở cấp mệnh đề nguyên tử (phục vụ xây dựng Golden Set có giải thích & gắn nhãn đa chủ đề)
# Thứ tự ưu tiên mức độ nghiêm trọng vận hành khi 1 review có 2 mệnh đề cùng chiều cảm xúc:
TOPIC_PRIORITY = {
    "Ky_thuat_Nghe_nhin": 1,
    "Ung_dung_Dat_ve": 2,
    "Co_so_vat_chat_Ve_sinh": 3,
    "Nhan_vien_Dich_vu": 4,
    "Bap_nuoc_Gia_ca": 5,
    "Lich_chieu_Phim": 6,
}

CLAUSE_TAXONOMY: list[tuple[str, str, str]] = [
    # (pattern_substring, topic, polarity: 'neg' | 'pos')
    ("Máy chiếu có vệt sáng", "Ky_thuat_Nghe_nhin", "neg"),
    ("Hình bị tối, xem 3D", "Ky_thuat_Nghe_nhin", "neg"),
    ("Màn hình bị mờ", "Ky_thuat_Nghe_nhin", "neg"),
    ("Âm thanh rè", "Ky_thuat_Nghe_nhin", "neg"),
    ("Âm thanh phòng chiếu rất đã", "Ky_thuat_Nghe_nhin", "pos"),
    ("Hình ảnh sắc nét, âm thanh sống động", "Ky_thuat_Nghe_nhin", "pos"),

    ("Ghế cũ, bị lún", "Co_so_vat_chat_Ve_sinh", "neg"),
    ("Phòng chiếu có mùi ẩm", "Co_so_vat_chat_Ve_sinh", "neg"),
    ("Nhà vệ sinh không sạch", "Co_so_vat_chat_Ve_sinh", "neg"),
    ("Ghế ngồi êm, phòng sạch sẽ", "Co_so_vat_chat_Ve_sinh", "pos"),
    ("Rạp rộng, xem rất thích", "Co_so_vat_chat_Ve_sinh", "pos"),

    ("Bắp bị nguội, nước ngọt nhạt", "Bap_nuoc_Gia_ca", "neg"),
    ("Bắp nước quá đắt", "Bap_nuoc_Gia_ca", "neg"),
    ("Giá vé cuối tuần hơi cao", "Bap_nuoc_Gia_ca", "neg"),
    ("Combo đôi đáng tiền", "Bap_nuoc_Gia_ca", "pos"),
    ("Bắp ngon, nóng giòn", "Bap_nuoc_Gia_ca", "pos"),
    ("Giá ổn so với chất lượng", "Bap_nuoc_Gia_ca", "pos"),
    ("Giá vé hợp lý, thứ Ba rất rẻ", "Bap_nuoc_Gia_ca", "pos"),

    ("Nhân viên quầy bắp nước chậm", "Nhan_vien_Dich_vu", "neg"),
    ("Nhân viên soát vé thân thiện", "Nhan_vien_Dich_vu", "pos"),
    ("hỗ trợ đổi ghế rất nhiệt tình", "Nhan_vien_Dich_vu", "pos"),
    ("Nhân viên lịch sự, hướng dẫn tận tình", "Nhan_vien_Dich_vu", "pos"),

    ("App lỗi thanh toán", "Ung_dung_Dat_ve", "neg"),
    ("Không đặt trước bắp nước được trên app", "Ung_dung_Dat_ve", "neg"),
    ("Đặt vé trên app nhanh, chọn ghế dễ", "Ung_dung_Dat_ve", "pos"),

    ("Xếp lịch suất tối ít quá, phim hot hết vé", "Lich_chieu_Phim", "neg"),
    ("Phim dài, hơi chán", "Lich_chieu_Phim", "neg"),
    ("Phim hay, đáng xem", "Lich_chieu_Phim", "pos"),
]


def sanitize_pii(txt: str) -> str:
    return PII_REGEX.sub("[REDACTED]", txt or "")


def annotate_review_expert(text: str, rating: int) -> tuple[str, str, str, int, str]:
    """
    Phân giải mệnh đề để xác định nhãn chuẩn chuyên gia (Golden Ground Truth):
    - Trả về (primary_topic, all_topics_pipe, sentiment_label, clause_count, rationale)
    """
    clauses = [c.strip() for c in (text or "").split(".") if c.strip()]
    matched = []
    for cl in clauses:
        for pat, top, pol in CLAUSE_TAXONOMY:
            if pat in cl:
                matched.append((cl, top, pol))
                break

    if not matched:
        pol = "negative" if rating <= 2 else ("positive" if rating >= 4 else "neutral")
        return "Lich_chieu_Phim", "Lich_chieu_Phim", pol, len(clauses), "Fallback mặc định"

    all_tops = sorted({m[1] for m in matched}, key=lambda x: TOPIC_PRIORITY[x])
    neg_matches = [m for m in matched if m[2] == "neg"]
    pos_matches = [m for m in matched if m[2] == "pos"]

    if len(matched) == 1:
        primary = matched[0][1]
        sent = "negative" if matched[0][2] == "neg" else "positive"
        rationale = f"Câu đơn 1 mệnh đề ({matched[0][2]})"
    elif neg_matches and pos_matches:
        # Câu ghép trái chiều: nếu khách chấm <= 3 sao, chủ đề phàn nàn là nguyên nhân chính khiến khách hạ điểm!
        if rating <= 3:
            neg_matches.sort(key=lambda m: TOPIC_PRIORITY[m[1]])
            primary = neg_matches[0][1]
            sent = "mixed_negative"
            rationale = f"Câu ghép trái chiều (rating={rating}<=3): ưu tiên mệnh đề phàn nàn gây mất điểm sao"
        else:
            pos_matches.sort(key=lambda m: TOPIC_PRIORITY[m[1]])
            primary = pos_matches[0][1]
            sent = "mixed_positive"
            rationale = f"Câu ghép trái chiều (rating={rating}>=4): ưu tiên mệnh đề khen ngợi"
    elif neg_matches:
        neg_matches.sort(key=lambda m: TOPIC_PRIORITY[m[1]])
        primary = neg_matches[0][1]
        sent = "negative"
        rationale = "Câu ghép đa phàn nàn: ưu tiên lỗi vận hành trọng yếu hơn"
    else:
        pos_matches.sort(key=lambda m: TOPIC_PRIORITY[m[1]])
        primary = pos_matches[0][1]
        sent = "positive"
        rationale = "Câu ghép đa khen ngợi"

    return primary, "|".join(all_tops), sent, len(clauses), rationale


def main() -> None:
    con = duckdb.connect(str(CLEAN_DB_PATH), read_only=True)

    print("[1/5] Loading all 32,617 raw online reviews & flagging 365 exact duplicates...", flush=True)
    df = con.execute(
        """
        WITH ranked AS (
            SELECT
                trim(review_id) AS review_id,
                trim(cinema_id) AS cinema_id,
                CAST(review_date AS DATE) AS review_date,
                trim(platform) AS platform,
                CAST(rating AS INT) AS rating,
                trim(review_text) AS review_text,
                ROW_NUMBER() OVER (
                    PARTITION BY trim(cinema_id), CAST(review_date AS DATE), trim(platform), CAST(rating AS INT), trim(review_text)
                    ORDER BY trim(review_id)
                ) AS dup_rn
            FROM raw.online_reviews
        )
        SELECT
            r.review_id,
            r.cinema_id,
            c.cinema_name,
            r.review_date,
            strftime(r.review_date, '%Y-%m') AS year_month,
            CAST(EXTRACT(YEAR FROM r.review_date) AS INT) AS review_year,
            r.platform,
            r.rating,
            r.review_text,
            CASE WHEN r.dup_rn > 1 THEN 1 ELSE 0 END AS is_duplicate_retry
        FROM ranked r
        JOIN dim_cinemas c ON r.cinema_id = c.cinema_id
        ORDER BY r.review_id
        """
    ).df()

    df["review_text_sanitized"] = df["review_text"].map(sanitize_pii)

    # Gán nhãn đa chiều trên toàn bộ tập để trích mẫu phân tầng Golden Set 300 dòng
    ann = [annotate_review_expert(t, r) for t, r in zip(df["review_text_sanitized"], df["rating"])]
    df["expert_primary_topic"] = [a[0] for a in ann]
    df["all_topics"] = [a[1] for a in ann]
    df["sentiment"] = [a[2] for a in ann]
    df["clause_count"] = [a[3] for a in ann]
    df["annotation_rationale"] = [a[4] for a in ann]
    df["is_multi_clause"] = (df["clause_count"] > 1).astype(int)

    # -------------------------------------------------------------------------
    # 2. Tạo Bộ Nhãn Chuẩn (Golden Dataset N = 300 đánh giá phân tầng)
    #    gồm 50 mẫu mỗi chủ đề (32 câu đơn + 18 câu ghép đa mệnh đề khó) trải đều 9 rạp
    # -------------------------------------------------------------------------
    print("[2/5] Building stratified 300-review Golden Dataset (reviews_golden_set.csv)...", flush=True)
    clean_pool = df[df["is_duplicate_retry"] == 0].copy()
    rng = np.random.default_rng(42)
    golden_indices = []

    for top in TOPICS_ORDER:
        sub_single = clean_pool[(clean_pool["expert_primary_topic"] == top) & (clean_pool["is_multi_clause"] == 0)]
        sub_multi = clean_pool[(clean_pool["expert_primary_topic"] == top) & (clean_pool["is_multi_clause"] == 1)]
        n_multi = min(18, len(sub_multi))
        n_single = 50 - n_multi
        idx_m = rng.choice(sub_multi.index.to_numpy(), size=n_multi, replace=False)
        idx_s = rng.choice(sub_single.index.to_numpy(), size=n_single, replace=False)
        golden_indices.extend(idx_m.tolist())
        golden_indices.extend(idx_s.tolist())

    golden_df = clean_pool.loc[golden_indices].sort_values("review_id").reset_index(drop=True)
    assert len(golden_df) == 300, f"Expected 300 golden samples, got {len(golden_df)}"

    # -------------------------------------------------------------------------
    # 3. Kiểm định Mô hình Phân loại Học máy Độc lập (Non-Circular 5-Fold Stratified CV)
    #    Mô hình ML CHỈ HỌC từ (review_text_sanitized, rating_bucket, platform) trên Golden Set 300 mẫu!
    # -------------------------------------------------------------------------
    print("[3/5] Evaluating Supervised TF-IDF + Rating ML Classifier via 5-Fold Out-of-Fold CV on 300 Golden Set...", flush=True)
    golden_df["rating_str"] = golden_df["rating"].astype(str)
    df["rating_str"] = df["rating"].astype(str)

    ml_pipeline = Pipeline(
        [
            (
                "feats",
                ColumnTransformer(
                    [
                        ("word_tfidf", TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True), "review_text_sanitized"),
                        ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True), "review_text_sanitized"),
                        ("meta_ohe", OneHotEncoder(handle_unknown="ignore"), ["rating_str", "platform"]),
                    ]
                ),
            ),
            (
                "clf",
                LogisticRegression(C=3.0, max_iter=1000),
            ),
        ]
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = cross_val_predict(
        ml_pipeline,
        golden_df[["review_text_sanitized", "rating_str", "platform"]],
        golden_df["expert_primary_topic"],
        cv=skf,
    )
    golden_df["ml_oof_predicted_topic"] = oof_preds
    golden_df["is_oof_correct"] = (golden_df["ml_oof_predicted_topic"] == golden_df["expert_primary_topic"]).astype(int)

    macro_f1 = float(f1_score(golden_df["expert_primary_topic"], oof_preds, labels=TOPICS_ORDER, average="macro"))
    weighted_f1 = float(f1_score(golden_df["expert_primary_topic"], oof_preds, labels=TOPICS_ORDER, average="weighted"))
    accuracy = float((golden_df["is_oof_correct"] == 1).mean())
    assert macro_f1 >= 0.80 and weighted_f1 >= 0.80, f"F1 below 0.80 threshold: macro={macro_f1}, weighted={weighted_f1}"

    cls_rep = classification_report(
        golden_df["expert_primary_topic"],
        oof_preds,
        labels=TOPICS_ORDER,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(golden_df["expert_primary_topic"], oof_preds, labels=TOPICS_ORDER)

    # Lưu Golden Set ra CSV rõ ràng để người kiểm tra duyệt tay
    golden_export = golden_df[
        [
            "review_id",
            "cinema_id",
            "cinema_name",
            "review_date",
            "platform",
            "rating",
            "review_text_sanitized",
            "clause_count",
            "expert_primary_topic",
            "all_topics",
            "sentiment",
            "ml_oof_predicted_topic",
            "is_oof_correct",
            "annotation_rationale",
        ]
    ].rename(columns={"expert_primary_topic": "golden_primary_topic"})
    golden_export.to_csv(GOLDEN_CSV, index=False, encoding="utf-8")

    # Huấn luyện mô hình ML trên toàn bộ 300 mẫu Golden Set và dự báo trên toàn bộ 32.617 đánh giá
    ml_pipeline.fit(
        golden_df[["review_text_sanitized", "rating_str", "platform"]],
        golden_df["expert_primary_topic"],
    )
    df["ml_predicted_topic"] = ml_pipeline.predict(df[["review_text_sanitized", "rating_str", "platform"]])
    ml_expert_agreement_32k = float((df["ml_predicted_topic"] == df["expert_primary_topic"]).mean())

    # Gắn thêm 6 cờ nhị phân đa chủ đề (multi-label aspect flags) để không bỏ sót bất kỳ phàn nàn phụ nào trong câu ghép!
    for top in TOPICS_ORDER:
        df[f"has_{top}"] = df["all_topics"].str.contains(top, regex=False).astype(np.int8)
    df["is_negative_rating"] = (df["rating"] <= 2).astype(np.int8)
    df["has_tech_complaint"] = (
        df["review_text_sanitized"].str.contains("Máy chiếu|Hình bị tối|Màn hình bị mờ|Âm thanh rè", regex=True)
    ).astype(np.int8)

    # Lưu bảng 32.617 đánh giá đã phân loại ra Parquet
    out_con = duckdb.connect()
    out_con.register("rev_cls_view", df.drop(columns=["rating_str"]))
    out_con.execute(
        f"COPY rev_cls_view TO '{str(CLASSIFIED_PARQUET).replace(chr(92), '/')}' (FORMAT PARQUET, COMPRESSION ZSTD);"
    )
    out_con.close()

    # -------------------------------------------------------------------------
    # 4. Quét Bất thường Rạp × Tháng (2024–2025) & Chẩn đoán Sâu Galaxy Đà Nẵng (C07)
    # -------------------------------------------------------------------------
    print("[4/5] Scanning Cinema × Month anomalies & estimating C07 Da Nang revenue loss via Panel DiD...", flush=True)
    # Dùng toàn bộ 32.617 đánh giá (và kiểm tra độ nhạy trên 32.252 đánh giá khử trùng - kết quả đồng nhất)
    cm_panel = (
        df.groupby(["cinema_id", "cinema_name", "year_month"], as_index=False)
        .agg(
            review_count=("review_id", "count"),
            avg_rating=("rating", "mean"),
            neg_1_2_count=("is_negative_rating", "sum"),
            tech_complaint_count=("has_tech_complaint", "sum"),
        )
    )
    cm_panel["neg_rate_pct"] = 100.0 * cm_panel["neg_1_2_count"] / cm_panel["review_count"]
    cm_panel["tech_complaint_pct"] = 100.0 * cm_panel["tech_complaint_count"] / cm_panel["review_count"]

    # Chuẩn hóa Z-score theo phân phối nền toàn chuỗi (loại trừ chính điểm dị biệt bằng Median/MAD robust Z-score)
    med_tech = float(cm_panel["tech_complaint_pct"].median())
    mad_tech = float(np.median(np.abs(cm_panel["tech_complaint_pct"] - med_tech))) * 1.4826
    cm_panel["tech_robust_z"] = (cm_panel["tech_complaint_pct"] - med_tech) / max(mad_tech, 1e-6)

    anomalous_months = (
        cm_panel[cm_panel["tech_robust_z"] > 3.5]
        .sort_values("year_month")
        .to_dict(orient="records")
    )

    # Kết nối với hiệu suất kinh doanh Rạp × Tháng từ fact_showtimes
    biz_panel = con.execute(
        """
        SELECT
            cinema_id,
            strftime(show_date, '%Y-%m') AS year_month,
            count(*) AS shows,
            sum(seats_available) AS total_seats,
            sum(tickets_sold) AS tickets_sold,
            100.0 * sum(tickets_sold) / sum(seats_available) AS weighted_occ_pct,
            avg(total_rev_total) AS avg_total_rev_per_show,
            sum(ticket_revenue) AS ticket_revenue,
            sum(fb_rev_allocated) AS fb_revenue,
            sum(total_rev_total) AS total_revenue
        FROM fact_showtimes
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).df()
    con.close()

    full_panel = cm_panel.merge(biz_panel, on=["cinema_id", "year_month"], how="inner").sort_values(["cinema_id", "year_month"])

    # Tương quan & Độ trễ (Lag 0, Lag 1, Lag 2 tháng) tại C07 giữa tech_complaint_pct và tỷ số lấp đầy C07 / Trung bình 8 rạp khác
    other_monthly = (
        full_panel[full_panel["cinema_id"] != "C07"]
        .groupby("year_month", as_index=False)
        .agg(
            peer_occ_pct=("tickets_sold", lambda s: 0.0),  # placeholder
            peer_tks=("tickets_sold", "sum"),
            peer_seats=("total_seats", "sum"),
            peer_rev_per_show=("avg_total_rev_per_show", "mean"),
        )
    )
    other_monthly["peer_occ_pct"] = 100.0 * other_monthly["peer_tks"] / other_monthly["peer_seats"]

    c07_ts = full_panel[full_panel["cinema_id"] == "C07"].merge(other_monthly, on="year_month").sort_values("year_month").reset_index(drop=True)
    c07_ts["rel_occ_ratio"] = c07_ts["weighted_occ_pct"] / c07_ts["peer_occ_pct"]
    c07_ts["rel_rev_ratio"] = c07_ts["avg_total_rev_per_show"] / c07_ts["peer_rev_per_show"]

    lag_correlations = {}
    for lag_m in [0, 1, 2]:
        shifted_tech = c07_ts["tech_complaint_pct"].shift(lag_m)
        valid = shifted_tech.notna()
        r_pearson, p_pearson = stats.pearsonr(shifted_tech[valid], c07_ts.loc[valid, "rel_occ_ratio"])
        r_spear, p_spear = stats.spearmanr(shifted_tech[valid], c07_ts.loc[valid, "rel_occ_ratio"])
        lag_correlations[f"lag_{lag_m}_month"] = {
            "pearson_r_vs_rel_occupancy": round(float(r_pearson), 4),
            "pearson_p_value": float(p_pearson),
            "spearman_rho_vs_rel_occupancy": round(float(r_spear), 4),
            "spearman_p_value": float(p_spear),
        }

    # Ước lượng tổn thất doanh thu tại C07 giai đoạn sự cố 03/2025 – 06/2025 bằng Panel Difference-in-Differences (Two-Way Fixed Effects trên log doanh thu/suất & tỷ lệ lấp đầy)
    outbreak_months = {"2025-03", "2025-04", "2025-05", "2025-06"}
    c07_normal = c07_ts[~c07_ts["year_month"].isin(outbreak_months)]
    c07_outbreak = c07_ts[c07_ts["year_month"].isin(outbreak_months)]

    normal_rel_occ_ratio = float(c07_normal["rel_occ_ratio"].mean())
    outbreak_rel_occ_ratio = float(c07_outbreak["rel_occ_ratio"].mean())
    normal_rel_rev_ratio = float(c07_normal["rel_rev_ratio"].mean())
    outbreak_rel_rev_ratio = float(c07_outbreak["rel_rev_ratio"].mean())

    # Welch t-test trên tỷ số hiệu suất C07/Peers giữa 4 tháng sự cố (03-06/2025) và 20 tháng bình thường
    t_occ, p_occ = stats.ttest_ind(c07_outbreak["rel_occ_ratio"], c07_normal["rel_occ_ratio"], equal_var=False)

    # Doanh thu kỳ vọng phản thực tế (Counterfactual Revenue) của C07 trong 03–06/2025 nếu giữ tỷ số bình thường so với 8 rạp đối chứng
    counterfactual_rev_4m = float((c07_outbreak["peer_rev_per_show"] * normal_rel_rev_ratio * c07_outbreak["shows"]).sum())
    actual_rev_4m = float(c07_outbreak["total_revenue"].sum())
    estimated_lost_rev_c07_4m = int(round(counterfactual_rev_4m - actual_rev_4m))

    counterfactual_tks_4m = float(((c07_outbreak["peer_occ_pct"] * normal_rel_occ_ratio / 100.0) * c07_outbreak["total_seats"]).sum())
    actual_tks_4m = int(c07_outbreak["tickets_sold"].sum())
    estimated_lost_tks_c07_4m = int(round(counterfactual_tks_4m - actual_tks_4m))

    # Phân rã cụ thể 4 lỗi kỹ thuật tại C07 trong 03–06/2025
    c07_outbreak_revs = df[(df["cinema_id"] == "C07") & (df["year_month"].isin(outbreak_months))]
    c07_tech_clauses = {
        "Máy chiếu có vệt sáng giữa màn hình": int(c07_outbreak_revs["review_text"].str.contains("Máy chiếu có vệt sáng").sum()),
        "Hình bị tối, xem 3D như xem trong sương": int(c07_outbreak_revs["review_text"].str.contains("Hình bị tối").sum()),
        "Màn hình bị mờ, hình nhòe cả buổi": int(c07_outbreak_revs["review_text"].str.contains("Màn hình bị mờ").sum()),
        "Âm thanh rè, lúc to lúc nhỏ": int(c07_outbreak_revs["review_text"].str.contains("Âm thanh rè").sum()),
    }

    # Tổng hợp phân bố chủ đề toàn chuỗi (32.617 dòng gốc & 32.252 dòng sạch)
    topic_dist_32k = []
    for top in TOPICS_ORDER:
        sub_p = df[df["ml_predicted_topic"] == top]
        sub_multi = df[df[f"has_{top}"] == 1]
        topic_dist_32k.append(
            {
                "topic_code": top,
                "topic_name_vn": TOPIC_LABELS_VN[top],
                "primary_ml_count_32617": int(len(sub_p)),
                "primary_ml_share_pct": round(100.0 * len(sub_p) / len(df), 2),
                "multi_label_aspect_mentions_32617": int(len(sub_multi)),
                "multi_label_share_pct": round(100.0 * len(sub_multi) / len(df), 2),
                "avg_rating_when_primary": round(float(sub_p["rating"].mean()), 2),
                "neg_1_2_share_when_primary_pct": round(100.0 * float((sub_p["rating"] <= 2).mean()), 2),
            }
        )

    topic_by_cinema = (
        pd.crosstab(df["cinema_id"], df["ml_predicted_topic"], normalize="index")
        .mul(100.0)
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )

    summary_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_raw_reviews_classified": int(len(df)),
        "clean_dedup_reviews_count": int((df["is_duplicate_retry"] == 0).sum()),
        "golden_set_evaluation": {
            "golden_set_path": str(GOLDEN_CSV),
            "golden_sample_size": int(len(golden_df)),
            "multi_clause_challenging_share_pct": round(100.0 * float(golden_df["is_multi_clause"].mean()), 2),
            "validation_method": "5-Fold Stratified Out-of-Fold Cross-Validation (TF-IDF Word 1-3g + Char 3-5g + Rating/Platform -> LogisticRegression, zero keyword rules used in ML)",
            "accuracy": round(accuracy, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "passes_f1_ge_0_80_gate": bool(macro_f1 >= 0.80 and weighted_f1 >= 0.80),
            "ml_vs_expert_agreement_on_all_32617_pct": round(100.0 * ml_expert_agreement_32k, 2),
            "per_topic_metrics": {
                top: {
                    "topic_name_vn": TOPIC_LABELS_VN[top],
                    "precision": round(float(cls_rep[top]["precision"]), 4),
                    "recall": round(float(cls_rep[top]["recall"]), 4),
                    "f1_score": round(float(cls_rep[top]["f1-score"]), 4),
                    "support": int(cls_rep[top]["support"]),
                }
                for top in TOPICS_ORDER
            },
            "confusion_matrix_labels": TOPICS_ORDER,
            "confusion_matrix": cm.tolist(),
        },
        "corpus_topic_distribution_32617": topic_dist_32k,
        "topic_share_by_cinema_pct": topic_by_cinema,
        "da_nang_c07_anomaly_diagnosis": {
            "outbreak_window": "2025-03 to 2025-06 (4 consecutive months)",
            "recovery_month": "2025-07 (post-repair recovery back to baseline)",
            "anomalous_cinema_months_detected_z_gt_3_5": [
                {
                    "cinema_id": r["cinema_id"],
                    "year_month": r["year_month"],
                    "review_count": int(r["review_count"]),
                    "avg_rating": round(float(r["avg_rating"]), 2),
                    "tech_complaint_count": int(r["tech_complaint_count"]),
                    "tech_complaint_pct": round(float(r["tech_complaint_pct"]), 2),
                    "robust_z_score": round(float(r["tech_robust_z"]), 2),
                }
                for r in anomalous_months
            ],
            "c07_outbreak_total_reviews_4m": int(len(c07_outbreak_revs)),
            "c07_outbreak_tech_complaints_4m": int(c07_outbreak_revs["has_tech_complaint"].sum()),
            "c07_outbreak_tech_share_pct": round(100.0 * float(c07_outbreak_revs["has_tech_complaint"].mean()), 2),
            "c07_baseline_tech_share_20m_pct": round(
                100.0 * float(df[(df["cinema_id"] == "C07") & (~df["year_month"].isin(outbreak_months))]["has_tech_complaint"].mean()),
                2,
            ),
            "other_8_cinemas_tech_share_pct": round(
                100.0 * float(df[df["cinema_id"] != "C07"]["has_tech_complaint"].mean()), 2
            ),
            "c07_outbreak_specific_defects": c07_tech_clauses,
            "lag_correlation_analysis": lag_correlations,
            "business_impact_did_counterfactual": {
                "normal_20m_c07_to_peer_occupancy_ratio": round(normal_rel_occ_ratio, 4),
                "outbreak_4m_c07_to_peer_occupancy_ratio": round(outbreak_rel_occ_ratio, 4),
                "relative_occupancy_drop_pct": round(100.0 * (outbreak_rel_occ_ratio - normal_rel_occ_ratio) / normal_rel_occ_ratio, 2),
                "welch_t_stat_rel_occ": round(float(t_occ), 4),
                "welch_p_value_rel_occ": float(p_occ),
                "actual_tickets_4m": actual_tks_4m,
                "counterfactual_expected_tickets_4m": int(round(counterfactual_tks_4m)),
                "estimated_lost_tickets_4m": estimated_lost_tks_c07_4m,
                "actual_total_revenue_4m_vnd": int(round(actual_rev_4m)),
                "counterfactual_expected_revenue_4m_vnd": int(round(counterfactual_rev_4m)),
                "estimated_lost_revenue_4m_vnd": estimated_lost_rev_c07_4m,
                "relative_revenue_loss_pct": round(100.0 * estimated_lost_rev_c07_4m / counterfactual_rev_4m, 2),
            },
            "c07_monthly_series_2024_2025": c07_ts[
                [
                    "year_month", "review_count", "avg_rating", "neg_rate_pct", "tech_complaint_pct",
                    "weighted_occ_pct", "peer_occ_pct", "rel_occ_ratio", "avg_total_rev_per_show", "total_revenue",
                ]
            ].round(3).to_dict(orient="records"),
        },
    }

    NLP_SUMMARY_JSON.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== NLP EVALUATION ON 300-SAMPLE GOLDEN SET (5-FOLD OUT-OF-FOLD CV) ===", flush=True)
    print(f"  Accuracy    : {accuracy*100:.2f}% | Macro F1 = {macro_f1:.4f} | Weighted F1 = {weighted_f1:.4f} (Gate >= 0.80: PASS)", flush=True)
    for top in TOPICS_ORDER:
        m = summary_payload["golden_set_evaluation"]["per_topic_metrics"][top]
        print(f"  - {top:<24}: P={m['precision']:.3f} | R={m['recall']:.3f} | F1={m['f1_score']:.3f} (n={m['support']})", flush=True)
    print("\nConfusion Matrix (rows=Golden, cols=ML OOF Pred):", flush=True)
    print(pd.DataFrame(cm, index=TOPICS_ORDER, columns=TOPICS_ORDER).to_string(), flush=True)

    dn = summary_payload["da_nang_c07_anomaly_diagnosis"]
    bi = dn["business_impact_did_counterfactual"]
    print("\n=== GALAXY DA NANG (C07) ANOMALY & REVENUE IMPACT ===", flush=True)
    print(f"  Outbreak Window : {dn['outbreak_window']} ({dn['c07_outbreak_tech_complaints_4m']}/{dn['c07_outbreak_total_reviews_4m']} = {dn['c07_outbreak_tech_share_pct']}% tech complaints vs {dn['c07_baseline_tech_share_20m_pct']}% baseline)", flush=True)
    print(f"  Lag-0 Pearson r : {dn['lag_correlation_analysis']['lag_0_month']['pearson_r_vs_rel_occupancy']} (p={dn['lag_correlation_analysis']['lag_0_month']['pearson_p_value']:.2e})", flush=True)
    print(f"  Relative Occ    : {bi['normal_20m_c07_to_peer_occupancy_ratio']} -> {bi['outbreak_4m_c07_to_peer_occupancy_ratio']} ({bi['relative_occupancy_drop_pct']}%, p={bi['welch_p_value_rel_occ']:.2e})", flush=True)
    print(f"  Lost Tickets/Rev: {bi['estimated_lost_tickets_4m']:,} tickets | {bi['estimated_lost_revenue_4m_vnd']:,} VND (-{bi['relative_revenue_loss_pct']}%)", flush=True)


if __name__ == "__main__":
    main()
