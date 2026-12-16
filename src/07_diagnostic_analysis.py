"""
Giai đoạn 4 (BG5) - Phân tích Chẩn đoán Q1-Q8, Kiểm định Thống kê & Xuất Biểu đồ 300 DPI BLUF
Dự án: DA301 - Đề 08: Galaxy Cinema (GLX-OPS-DA-08)

Nội dung thực hiện:
1. Tổng hợp đa chiều cho Q1 (Rạp, Phòng, Loại phòng, Giờ, Thứ, Tuổi phim, Thể loại, Nguồn gốc, Mùa vụ, Xu hướng 2024 vs 2025).
2. Xử lý cỡ mẫu nhỏ: Xếp hạng phòng & phim bằng Empirical Bayes Shrinkage + Khoảng tin cậy Wilson / Normal-Bootstrap 95% CI (so sánh với trung bình thô).
3. Kiểm định 1 (Q6 & NĐ3 Marketing): Mô hình Difference-in-Differences (DiD) có Hiệu ứng cố định (Cinema + ScreenType + TimeSlot + Time FE) và Sai số chuẩn gộp cụm theo ngày (Date-Clustered Robust SE) cho chương trình Vé 45k Thứ Ba từ 04/06/2024 (toàn bộ định dạng & riêng định dạng 2D/45k), kèm kiểm định Parallel Pre-Trends, ăn mòn Thứ Hai/Tư và Độ nhạy Biên lợi nhuận ròng (chia NPH 50%, giá sàn MG 30k, COGS F&B 28%, OPEX biến đổi).
4. Kiểm định 2 (Q4 & NĐ1 Lập lịch): Phân tầng theo Độ mạnh nội tại của phim (tính độc lập trên phòng 2D 14 ngày đầu) + Hồi quy đa biến Fixed-Effects tách bạch hiệu ứng Phòng Màn hình lớn vs Phim đối tác (partner_title=1) + Kết nối Nhu cầu bị cắt (57.933 vé mất).
5. Kiểm định 3 (Q5 & NĐ4 Ứng dụng): Welch t-test, Mann-Whitney U, Hồi quy kiểm soát (giờ, ngày, thể loại, quy mô nhóm) so sánh F&B Online vs Quầy trên cả dữ liệu Direct (booking_id) và Allocated (cấp suất chiếu + kiểm định cận trên cực đoan 100% đơn quầy không quét vé).
6. Chẩn đoán chuyên sâu Suất khuya >=22h ngày thường tại Galaxy Trung Tâm (C01) & toàn chuỗi (NĐ2), tổng hợp kết quả NLP C07 Đà Nẵng (NĐ5), Dự báo & Censored Demand (NĐ6), Lịch tối ưu & 4 Hành động ưu tiên (NĐ7 & Q8).
7. Xuất 7 biểu đồ PNG 300 DPI chuẩn BLUF vào deliverables/charts/bg5_01..07_*.png và lưu toàn bộ kết quả kiểm chứng vào data/processed/diagnostic_bg5_results.json.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "galaxy_clean.duckdb"
NLP_SUMMARY_PATH = ROOT / "data" / "processed" / "nlp_reviews_summary.json"
CENSORED_SUMMARY_PATH = ROOT / "data" / "processed" / "censored_demand_summary.json"
FORECAST_SUMMARY_PATH = ROOT / "data" / "processed" / "forecasting_evaluation_q4_2025.json"
OPT_SUMMARY_PATH = ROOT / "data" / "processed" / "schedule_optimization_summary.json"
OUT_JSON_PATH = ROOT / "data" / "processed" / "diagnostic_bg5_results.json"
CHARTS_DIR = ROOT / "deliverables" / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

# Cấu hình font tiếng Việt chuẩn trên Windows
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font="Segoe UI")


def wilson_ci(k: np.ndarray | float, n: np.ndarray | float, z: float = 1.959964) -> tuple[np.ndarray, np.ndarray]:
    """Khoảng tin cậy Wilson 95% cho tỷ lệ nhị thức k/n."""
    k_arr = np.asarray(k, dtype=float)
    n_arr = np.maximum(np.asarray(n, dtype=float), 1.0)
    p = k_arr / n_arr
    denom = 1.0 + (z ** 2) / n_arr
    center = (p + (z ** 2) / (2.0 * n_arr)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) / n_arr) + ((z ** 2) / (4.0 * (n_arr ** 2))))
    return np.clip(center - half, 0.0, 1.0), np.clip(center + half, 0.0, 1.0)


def fwl_multi_y_cluster_ols(
    df: pd.DataFrame,
    y_cols: list[str],
    x_cols: list[str],
    fe_cols: list[str],
    cluster_col: str,
    weights_col: str | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """
    Hồi quy OLS đa biến đầu ra (Multi-target Vectorized FWL) có hấp thụ Hiệu ứng cố định đa chiều
    bằng thuật toán lặp Frisch-Waugh-Lovell + Sai số chuẩn gộp cụm (Cluster-Robust SE).
    Khử trung bình đồng thời toàn bộ [X, Y_1..Y_M] trong 1 lần duyệt duy nhất, tăng tốc ~10x.
    """
    n_obs = len(df)
    w = df[weights_col].values.astype(float) if weights_col else np.ones(n_obs, dtype=float)
    w = np.maximum(w, 1e-9)

    fe_codes = []
    n_absorbed_df = 1
    for col in fe_cols:
        codes, uniques = pd.factorize(df[col], sort=False)
        w_sum = np.maximum(np.bincount(codes, weights=w, minlength=len(uniques)), 1e-12)
        fe_codes.append((codes, len(uniques), w_sum))
        n_absorbed_df += max(len(uniques) - 1, 0)

    X_raw = df[x_cols].values.astype(float)
    Y_raw = df[y_cols].values.astype(float)
    XY = np.hstack([X_raw, Y_raw])

    if fe_cols:
        n_rounds = 14 if len(fe_codes) > 1 else 1
        for _ in range(n_rounds):
            for codes, n_grp, w_sum in fe_codes:
                for j in range(XY.shape[1]):
                    wy_sum = np.bincount(codes, weights=w * XY[:, j], minlength=n_grp)
                    XY[:, j] -= (wy_sum / w_sum)[codes]
    else:
        w_tot = np.sum(w)
        XY -= (np.sum(w[:, None] * XY, axis=0) / w_tot)[None, :]

    k_x = len(x_cols)
    X_til = XY[:, :k_x]
    Y_til = XY[:, k_x:]

    sqrt_w = np.sqrt(w)
    Xw = X_til * sqrt_w[:, None]
    Yw = Y_til * sqrt_w[:, None]

    XtWX = Xw.T @ Xw
    XtWX_inv = np.linalg.pinv(XtWX)
    Beta = XtWX_inv @ (Xw.T @ Yw)  # (k_x, m_y)
    Resid = Y_til - X_til @ Beta   # (n_obs, m_y)

    cl_codes, cl_uniques = pd.factorize(df[cluster_col], sort=False)
    G = len(cl_uniques)
    K_total = k_x + n_absorbed_df
    dfc = (G / max(G - 1.0, 1.0)) * ((n_obs - 1.0) / max(n_obs - K_total, 1.0))
    t_crit = float(stats.t.ppf(0.975, df=max(G - 1, 1)))

    all_out: dict[str, dict[str, dict[str, float]]] = {}
    for m_idx, y_name in enumerate(y_cols):
        resid = Resid[:, m_idx]
        beta = Beta[:, m_idx]
        score_i = X_til * (w * resid)[:, None]
        S = np.zeros((G, k_x), dtype=float)
        np.add.at(S, cl_codes, score_i)
        V_cl = dfc * (XtWX_inv @ (S.T @ S) @ XtWX_inv)

        tss_w = float(np.sum(w * (Y_til[:, m_idx] ** 2)))
        rss_w = float(np.sum(w * (resid ** 2)))
        within_r2 = 1.0 - rss_w / max(tss_w, 1e-12)

        out_y: dict[str, dict[str, float]] = {}
        for idx, col_name in enumerate(x_cols):
            b = float(beta[idx])
            se = float(np.sqrt(max(V_cl[idx, idx], 1e-18)))
            t_val = b / se
            p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_val), df=max(G - 1, 1))))
            out_y[col_name] = {
                "coef": round(b, 4),
                "cluster_se": round(se, 4),
                "t_stat": round(t_val, 4),
                "p_value": p_val,
                "ci95_low": round(b - t_crit * se, 4),
                "ci95_high": round(b + t_crit * se, 4),
                "n_obs": int(n_obs),
                "n_clusters": int(G),
                "within_r2": round(within_r2, 5),
            }
        all_out[y_name] = out_y
    return all_out


def fwl_cluster_ols(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    fe_cols: list[str],
    cluster_col: str,
    weights_col: str | None = None,
) -> dict[str, dict[str, float]]:
    return fwl_multi_y_cluster_ols(df, [y_col], x_cols, fe_cols, cluster_col, weights_col)[y_col]


def main() -> None:
    print("[1/7] Connecting to galaxy_clean.duckdb & computing Q1 multi-dimensional occupancy & Empirical Bayes rankings...")
    con = duckdb.connect(str(DB_PATH), read_only=True)

    # -------------------------------------------------------------------------
    # 1. Q1: Tổng quan 2024 vs 2025 & Phân rã đa chiều + Empirical Bayes Shrinkage
    # -------------------------------------------------------------------------
    yoy_df = con.execute("""
        SELECT
            CAST(EXTRACT(YEAR FROM show_date) AS INTEGER) AS year,
            count(*) AS shows,
            sum(seats_available) AS seats_supplied,
            sum(tickets_sold) AS tickets_sold,
            100.0 * sum(tickets_sold) / sum(seats_available) AS weighted_occ_pct,
            100.0 * avg(occupancy_rate) AS show_mean_occ_pct,
            100.0 * median(occupancy_rate) AS median_occ_pct,
            sum(is_sold_out) AS sold_out_shows,
            100.0 * avg(is_sold_out) AS sold_out_rate_pct,
            sum(CASE WHEN tickets_sold = 0 THEN 1 ELSE 0 END) AS zero_ticket_shows,
            100.0 * avg(CASE WHEN tickets_sold = 0 THEN 1.0 ELSE 0.0 END) AS zero_ticket_rate_pct,
            sum(counter_tickets_sold) AS counter_tickets,
            sum(online_tickets_sold) AS online_tickets,
            100.0 * sum(online_tickets_sold) / sum(tickets_sold) AS online_ticket_share_pct,
            sum(ticket_revenue) AS ticket_revenue,
            sum(fb_rev_direct) AS fb_rev_direct,
            sum(fb_rev_allocated) AS fb_rev_allocated,
            sum(total_rev_total) AS total_revenue,
            sum(ticket_revenue) * 1.0 / sum(tickets_sold) AS atp_vnd,
            sum(fb_rev_allocated) * 1.0 / sum(tickets_sold) AS fb_per_ticket_vnd,
            avg(total_rev_total) AS avg_total_rev_per_show_vnd
        FROM fact_showtimes
        GROUP BY 1 ORDER BY 1
    """).df()

    overall_kpis = con.execute("""
        SELECT
            count(*) AS total_shows,
            sum(seats_available) AS total_seats,
            sum(tickets_sold) AS total_tickets,
            100.0 * sum(tickets_sold) / sum(seats_available) AS weighted_occ_pct,
            100.0 * avg(occupancy_rate) AS show_mean_occ_pct,
            sum(is_sold_out) AS sold_out_shows,
            sum(CASE WHEN tickets_sold = 0 THEN 1 ELSE 0 END) AS zero_ticket_shows,
            sum(ticket_revenue) AS ticket_revenue,
            sum(fb_rev_direct) AS fb_rev_direct,
            sum(fb_rev_allocated) AS fb_rev_allocated,
            sum(total_rev_total) AS total_revenue,
            sum(ticket_revenue) * 1.0 / sum(tickets_sold) AS atp_vnd,
            sum(fb_rev_allocated) * 1.0 / sum(tickets_sold) AS fb_per_ticket_vnd
        FROM fact_showtimes
    """).df().iloc[0].to_dict()

    by_cinema = con.execute("""
        SELECT
            cinema_id, cinema_name, city,
            count(*) AS shows,
            sum(seats_available) AS seats,
            sum(tickets_sold) AS tickets,
            round(100.0 * sum(tickets_sold) / sum(seats_available), 2) AS weighted_occ_pct,
            round(100.0 * avg(occupancy_rate), 2) AS mean_occ_pct,
            sum(is_sold_out) AS sold_out_shows,
            round(avg(total_rev_total), 0) AS avg_rev_per_show,
            sum(total_rev_total) AS total_revenue
        FROM fact_showtimes
        GROUP BY 1, 2, 3
        ORDER BY weighted_occ_pct DESC
    """).df()

    by_screen_type = con.execute("""
        SELECT
            screen_type,
            count(*) AS shows,
            round(avg(seats_available), 1) AS avg_seats,
            sum(seats_available) AS total_seats,
            sum(tickets_sold) AS tickets,
            round(100.0 * sum(tickets_sold) / sum(seats_available), 2) AS weighted_occ_pct,
            round(100.0 * avg(occupancy_rate), 2) AS mean_occ_pct,
            sum(is_sold_out) AS sold_out_shows,
            round(100.0 * avg(CASE WHEN partner_title = 1 THEN 1.0 ELSE 0.0 END), 2) AS partner_show_share_pct,
            round(avg(total_rev_total), 0) AS avg_rev_per_show
        FROM fact_showtimes
        GROUP BY 1 ORDER BY weighted_occ_pct DESC
    """).df()

    by_time_slot = con.execute("""
        SELECT
            time_slot,
            count(*) AS shows,
            round(avg(tickets_sold), 2) AS avg_tickets,
            round(100.0 * sum(tickets_sold) / sum(seats_available), 2) AS weighted_occ_pct,
            sum(is_sold_out) AS sold_out_shows,
            round(100.0 * avg(CASE WHEN tickets_sold = 0 THEN 1.0 ELSE 0.0 END), 2) AS zero_tk_pct,
            round(avg(total_rev_total), 0) AS avg_rev_per_show
        FROM fact_showtimes
        GROUP BY 1
        ORDER BY CASE time_slot
            WHEN 'Sáng (<12h)' THEN 1
            WHEN 'Chiều (12h-17h)' THEN 2
            WHEN 'Tối Prime (18h-21h)' THEN 3
            ELSE 4 END
    """).df()

    by_dow = con.execute("""
        SELECT
            day_of_week, day_of_week_vn,
            count(*) AS shows,
            round(avg(tickets_sold), 2) AS avg_tickets,
            round(100.0 * sum(tickets_sold) / sum(seats_available), 2) AS weighted_occ_pct,
            round(sum(ticket_revenue)*1.0/sum(tickets_sold), 0) AS atp,
            round(sum(fb_rev_allocated)*1.0/sum(tickets_sold), 0) AS fb_per_tk,
            round(avg(total_rev_total), 0) AS avg_rev_per_show
        FROM fact_showtimes
        GROUP BY 1, 2 ORDER BY 1
    """).df()

    by_season = con.execute("""
        SELECT
            CASE
                WHEN holiday_type = 'Tet_Nguyen_Dan' THEN '1_Tet_Nguyen_Dan'
                WHEN holiday_type = 'Public_Holiday_Break' THEN '2_Le_Lon_VN'
                WHEN is_summer = 1 AND is_weekend = 1 THEN '3_He_Cuoi_Tuan'
                WHEN is_summer = 1 AND is_weekend = 0 THEN '4_He_Ngay_Thuong'
                WHEN is_weekend = 1 THEN '5_Cuoi_Tuan_Thuong'
                ELSE '6_Ngay_Thuong_Khac'
            END AS season_segment,
            count(*) AS shows,
            round(avg(tickets_sold), 2) AS avg_tickets,
            round(100.0 * sum(tickets_sold) / sum(seats_available), 2) AS weighted_occ_pct,
            sum(is_sold_out) AS sold_out_shows,
            round(avg(total_rev_total), 0) AS avg_rev_per_show
        FROM fact_showtimes
        GROUP BY 1 ORDER BY 1
    """).df()

    by_film_age = con.execute("""
        SELECT
            CASE WHEN film_age_weeks < 0 THEN 0 WHEN film_age_weeks >= 6 THEN 6 ELSE film_age_weeks END AS age_week_capped,
            partner_title,
            count(*) AS shows,
            avg(tickets_sold) AS avg_tickets,
            100.0 * sum(tickets_sold) / sum(seats_available) AS weighted_occ_pct,
            100.0 * avg(occupancy_rate) AS mean_occ_pct,
            100.0 * stddev_samp(occupancy_rate) / sqrt(count(*)) AS se_occ_pct,
            avg(total_rev_total) AS avg_rev_per_show
        FROM fact_showtimes
        GROUP BY 1, 2 ORDER BY 1, 2
    """).df()

    by_genre = con.execute("""
        SELECT
            genre,
            count(DISTINCT movie_id) AS n_movies,
            count(*) AS shows,
            sum(seats_available) AS seats,
            sum(tickets_sold) AS tickets,
            100.0 * sum(tickets_sold) / sum(seats_available) AS weighted_occ_pct,
            100.0 * avg(occupancy_rate) AS mean_occ_pct,
            100.0 * stddev_samp(occupancy_rate) AS sd_occ_pct,
            sum(fb_rev_allocated) * 1.0 / sum(tickets_sold) AS fb_per_ticket,
            avg(total_rev_total) AS avg_rev_per_show
        FROM fact_showtimes
        GROUP BY 1 ORDER BY weighted_occ_pct DESC
    """).df()

    by_origin = con.execute("""
        SELECT
            origin,
            count(DISTINCT movie_id) AS n_movies,
            count(*) AS shows,
            sum(seats_available) AS seats,
            sum(tickets_sold) AS tickets,
            100.0 * sum(tickets_sold) / sum(seats_available) AS weighted_occ_pct,
            sum(fb_rev_allocated) * 1.0 / sum(tickets_sold) AS fb_per_ticket,
            avg(total_rev_total) AS avg_rev_per_show
        FROM fact_showtimes
        GROUP BY 1 ORDER BY weighted_occ_pct DESC
    """).df()

    # XỬ LÝ CỠ MẪU NHỎ (Empirical Bayes Beta-Binomial / Normal-Normal Shrinkage + Wilson 95% CI cho 237 phim & 46 phòng)
    movie_rank_df = con.execute("""
        SELECT
            movie_id, title, genre, origin, partner_title,
            count(*) AS shows,
            sum(seats_available) AS seats,
            sum(tickets_sold) AS tickets,
            sum(tickets_sold) * 1.0 / sum(seats_available) AS raw_occ,
            avg(occupancy_rate) AS show_mean_occ,
            var_samp(occupancy_rate) AS show_var_occ,
            sum(is_sold_out) AS sold_outs
        FROM fact_showtimes
        GROUP BY 1, 2, 3, 4, 5
    """).df()

    # Empirical Bayes (Normal-Normal James-Stein trên show_mean_occ & Beta-Binomial với M_0 = 50 suất tương đương ~8.000 ghế)
    prior_mu = float(overall_kpis["weighted_occ_pct"] / 100.0)
    between_var = max(float(movie_rank_df["raw_occ"].var(ddof=1)), 1e-6)
    avg_within_var = float(movie_rank_df["show_var_occ"].fillna(0.01).mean())
    # Trọng số tin cậy B_i = n_i / (n_i + k_eb), với k_eb = sigma_within^2 / tau_between^2 (hoặc tối thiểu 50 suất để co rút các phim chiếu ít suất)
    k_eb = max(avg_within_var / between_var, 40.0)
    movie_rank_df["eb_weight"] = movie_rank_df["shows"] / (movie_rank_df["shows"] + k_eb)
    movie_rank_df["eb_shrunk_occ"] = movie_rank_df["eb_weight"] * movie_rank_df["raw_occ"] + (1.0 - movie_rank_df["eb_weight"]) * prior_mu
    w_lo, w_hi = wilson_ci(movie_rank_df["tickets"].values, movie_rank_df["seats"].values)
    movie_rank_df["wilson_ci95_low"] = w_lo
    movie_rank_df["wilson_ci95_high"] = w_hi
    movie_rank_df["raw_rank"] = movie_rank_df["raw_occ"].rank(ascending=False, method="min").astype(int)
    movie_rank_df["eb_rank"] = movie_rank_df["eb_shrunk_occ"].rank(ascending=False, method="min").astype(int)

    # Cũng tính cho tổ hợp (screen_id x time_slot) 46*4 = 184 ô và phim chiếu ít suất (<150 suất) để minh họa dịch chuyển hạng
    small_sample_examples = (
        movie_rank_df[movie_rank_df["shows"] < 300]
        .assign(rank_shift=lambda d: (d["raw_rank"] - d["eb_rank"]).abs())
        .sort_values("rank_shift", ascending=False)
        .head(8)[["movie_id", "title", "genre", "shows", "raw_occ", "eb_shrunk_occ", "wilson_ci95_low", "wilson_ci95_high", "raw_rank", "eb_rank"]]
    )

    screen_slot_eb = con.execute("""
        SELECT
            cinema_id, screen_id, screen_type, time_slot,
            count(*) AS shows,
            sum(seats_available) AS seats,
            sum(tickets_sold) AS tickets,
            sum(tickets_sold) * 1.0 / sum(seats_available) AS raw_occ
        FROM fact_showtimes
        GROUP BY 1, 2, 3, 4
    """).df()
    sw_lo, sw_hi = wilson_ci(screen_slot_eb["tickets"].values, screen_slot_eb["seats"].values)
    screen_slot_eb["wilson_ci95_low"] = sw_lo
    screen_slot_eb["wilson_ci95_high"] = sw_hi
    lowest_screen_slots = screen_slot_eb.sort_values("wilson_ci95_high", ascending=True).head(10)

    # Kiểm định Kruskal-Wallis cho các chiều Q1
    q1_sample = con.execute("""
        SELECT cinema_id, screen_type, time_slot, day_of_week, genre, holiday_type,
               CAST(EXTRACT(YEAR FROM show_date) AS INTEGER) AS yr, occupancy_rate
        FROM fact_showtimes
    """).df()
    kw_tests = {}
    for col in ["cinema_id", "screen_type", "time_slot", "day_of_week", "genre", "holiday_type"]:
        groups = [g["occupancy_rate"].values for _, g in q1_sample.groupby(col)]
        h_stat, p_kw = stats.kruskal(*groups)
        # Eta-squared xấp xỉ từ Kruskal-Wallis: (H - k + 1) / (n - k)
        k_grp = len(groups)
        n_tot = len(q1_sample)
        eta2_kw = max((h_stat - k_grp + 1.0) / max(n_tot - k_grp, 1.0), 0.0)
        kw_tests[col] = {"H_stat": round(float(h_stat), 2), "p_value": float(p_kw), "eta_sq_approx": round(float(eta2_kw), 5)}

    u_yoy, p_yoy = stats.mannwhitneyu(
        q1_sample.loc[q1_sample["yr"] == 2025, "occupancy_rate"].values,
        q1_sample.loc[q1_sample["yr"] == 2024, "occupancy_rate"].values,
        alternative="two-sided",
    )
    kw_tests["yoy_2025_vs_2024_mannwhitney"] = {"U_stat": float(u_yoy), "p_value": float(p_yoy)}

    # -------------------------------------------------------------------------
    # 2. KIỂM ĐỊNH 1 (Q6 & NĐ3 Marketing): DIFFERENCE-IN-DIFFERENCES VÉ 45K THỨ BA
    # -------------------------------------------------------------------------
    print("[2/7] Running Test 1: Difference-in-Differences (DiD) for Tuesday 45k Ticket Policy...")
    did_df = con.execute("""
        SELECT
            show_id, show_date,
            strftime(show_date, '%Y-%m') AS ym,
            strftime(show_date, '%G-W%V') AS iso_yw,
            cinema_id, screen_type, format, time_slot, movie_id, partner_title,
            day_of_week, day_of_week_vn, is_tuesday,
            CASE WHEN show_date >= DATE '2024-06-04' THEN 1 ELSE 0 END AS post,
            tickets_sold, seats_available, occupancy_rate,
            ticket_revenue, fb_rev_direct, fb_rev_allocated, total_rev_total
        FROM fact_showtimes
        WHERE day_of_week IN (1, 2, 3, 4) AND holiday_type = 'Normal_Day'
    """).df()

    did_df["did"] = (did_df["is_tuesday"] * did_df["post"]).astype(float)
    did_df["is_tuesday_f"] = did_df["is_tuesday"].astype(float)
    did_df["post_f"] = did_df["post"].astype(float)

    # Các chỉ số độ nhạy lợi nhuận ròng (Contribution Margin Sensitivity):
    # (1) Biên gộp chuẩn: 50% doanh thu vé (chia NPH 50%) + 72% doanh thu F&B (COGS bắp nước 28%)
    did_df["gross_margin_50_72"] = 0.50 * did_df["ticket_revenue"] + 0.72 * did_df["fb_rev_allocated"]
    # (2) Lợi nhuận đóng góp sau chi phí biến đổi vận hành (5.000đ/khách: phí cổng TT/in vé, vệ sinh, điện lạnh tăng tải, nhân sự quầy)
    did_df["net_contrib_opex5k"] = did_df["gross_margin_50_72"] - 5000.0 * did_df["tickets_sold"]
    # (3) Kịch bản NPH áp giá sàn thanh toán Minimum Guarantee (MG = 30.000đ/vé) + OPEX 4.000đ/khách
    dist_mg30k = np.maximum(0.50 * did_df["ticket_revenue"], 30000.0 * did_df["tickets_sold"])
    did_df["net_contrib_mg30k"] = (did_df["ticket_revenue"] - dist_mg30k) + 0.72 * did_df["fb_rev_allocated"] - 4000.0 * did_df["tickets_sold"]

    did_outcomes = [
        "tickets_sold",
        "ticket_revenue",
        "fb_rev_allocated",
        "total_rev_total",
        "gross_margin_50_72",
        "net_contrib_opex5k",
        "net_contrib_mg30k",
    ]

    def summarize_did_subset(sub: pd.DataFrame) -> dict:
        # Bảng trung bình 2x2 thô
        means_2x2 = {}
        for (is_tue, pst), grp in sub.groupby(["is_tuesday", "post"]):
            key = f"{'Tue' if is_tue == 1 else 'Ctrl'}_{'Post' if pst == 1 else 'Pre'}"
            means_2x2[key] = {
                "shows": int(len(grp)),
                "tickets_sold": round(float(grp["tickets_sold"].mean()), 3),
                "weighted_occ_pct": round(float(100.0 * grp["tickets_sold"].sum() / grp["seats_available"].sum()), 3),
                "atp_vnd": round(float(grp["ticket_revenue"].sum() / max(grp["tickets_sold"].sum(), 1)), 1),
                "fb_per_ticket_vnd": round(float(grp["fb_rev_allocated"].sum() / max(grp["tickets_sold"].sum(), 1)), 1),
                "ticket_revenue": round(float(grp["ticket_revenue"].mean()), 1),
                "fb_rev_allocated": round(float(grp["fb_rev_allocated"].mean()), 1),
                "total_rev_total": round(float(grp["total_rev_total"].mean()), 1),
                "gross_margin_50_72": round(float(grp["gross_margin_50_72"].mean()), 1),
                "net_contrib_opex5k": round(float(grp["net_contrib_opex5k"].mean()), 1),
                "net_contrib_mg30k": round(float(grp["net_contrib_mg30k"].mean()), 1),
            }

        raw_did = {}
        for m in did_outcomes:
            d_tue = means_2x2["Tue_Post"][m] - means_2x2["Tue_Pre"][m]
            d_ctl = means_2x2["Ctrl_Post"][m] - means_2x2["Ctrl_Pre"][m]
            raw_did[m] = {
                "naive_before_after_tue": round(d_tue, 2),
                "control_trend": round(d_ctl, 2),
                "raw_2x2_did": round(d_tue - d_ctl, 2),
            }

        # Mô hình chính thức: Within-ISO-Week Fixed Effects + Cinema + ScreenType + TimeSlot FE, Clustered by show_date
        # (So sánh Thứ Ba với Thứ Hai/Tư/Năm trong CÙNG TUẦN LỊCH để khử 100% nhiễu mùa vụ, Tết tháng 2/2024 và độ mạnh danh mục phim từng tuần!)
        res_w_all = fwl_multi_y_cluster_ols(
            sub, y_cols=did_outcomes, x_cols=["is_tuesday_f", "post_f", "did"],
            fe_cols=["iso_yw", "cinema_id", "screen_type", "time_slot"],
            cluster_col="show_date",
        )
        res_m_all = fwl_multi_y_cluster_ols(
            sub, y_cols=did_outcomes, x_cols=["is_tuesday_f", "post_f", "did"],
            fe_cols=["ym", "cinema_id", "screen_type", "time_slot"],
            cluster_col="show_date",
        )
        fe_week_res = {m: res_w_all[m]["did"] for m in did_outcomes}
        fe_month_res = {m: res_m_all[m]["did"] for m in did_outcomes}

        return {
            "means_2x2": means_2x2,
            "raw_did": raw_did,
            "fe_iso_week_did_primary": fe_week_res,
            "fe_year_month_did_robustness": fe_month_res,
        }

    did_all_formats = summarize_did_subset(did_df)
    did_2d_only = summarize_did_subset(did_df[did_df["format"] == "2D"].copy())
    did_discounted_2d_plf = summarize_did_subset(did_df[did_df["format"] != "3D"].copy())
    did_3d_spillover = summarize_did_subset(did_df[did_df["format"] == "3D"].copy())

    # Kiểm định Parallel Pre-Trends trên giai đoạn Pre (< 2024-06-04): tương tác is_tuesday * linear_month_index
    pre_df = did_df[did_df["post"] == 0].copy()
    pre_df["month_idx"] = pd.to_datetime(pre_df["show_date"]).dt.month.astype(float) - 1.0
    pre_df["tue_x_trend"] = pre_df["is_tuesday_f"] * pre_df["month_idx"]
    # Cũng kiểm định loại trừ tuần sát sau Tết tháng 2/2024
    pre_no_feb = pre_df[pre_df["ym"] != "2024-02"].copy()
    pretrend_tickets_all = fwl_cluster_ols(
        pre_df, "tickets_sold", ["is_tuesday_f", "tue_x_trend"],
        ["iso_yw", "cinema_id", "screen_type", "time_slot"], "show_date"
    )["tue_x_trend"]
    pretrend_rev_all = fwl_cluster_ols(
        pre_df, "total_rev_total", ["is_tuesday_f", "tue_x_trend"],
        ["iso_yw", "cinema_id", "screen_type", "time_slot"], "show_date"
    )["tue_x_trend"]
    pretrend_rev_nofeb = fwl_cluster_ols(
        pre_no_feb, "total_rev_total", ["is_tuesday_f", "tue_x_trend"],
        ["iso_yw", "cinema_id", "screen_type", "time_slot"], "show_date"
    )["tue_x_trend"]

    # Kiểm định Ăn mòn ngày lân cận (Cannibalization Test: Thứ Hai & Thứ Tư so với Thứ Năm sau 04/06/2024)
    ctrl_only = did_df[did_df["is_tuesday"] == 0].copy()
    ctrl_only["is_mon_or_wed"] = ctrl_only["day_of_week"].isin([1, 3]).astype(float)
    ctrl_only["mon_wed_x_post"] = ctrl_only["is_mon_or_wed"] * ctrl_only["post_f"]
    cannibal_test = fwl_cluster_ols(
        ctrl_only, "tickets_sold", ["is_mon_or_wed", "mon_wed_x_post"],
        ["iso_yw", "cinema_id", "screen_type", "time_slot"], "show_date"
    )["mon_wed_x_post"]

    # -------------------------------------------------------------------------
    # 3. KIỂM ĐỊNH 2 (Q4 & NĐ1 Lập lịch): PHÒNG MÀN HÌNH LỚN VS PHIM ĐỐI TÁC
    # -------------------------------------------------------------------------
    print("[3/7] Running Test 2: Big Screen vs Partner Title Multivariable FE Regression & Stratification...")
    plf_df = con.execute("""
        WITH mv_str AS (
            SELECT
                m.movie_id,
                m.partner_title,
                COALESCE(
                    avg(s.tickets_sold) FILTER (WHERE s.screen_type = '2D' AND s.film_age_days < 14),
                    avg(s.tickets_sold) FILTER (WHERE s.screen_type = '2D'),
                    avg(s.tickets_sold)
                ) AS open_2d_tks
            FROM dim_movies m
            LEFT JOIN fact_showtimes s ON m.movie_id = s.movie_id
            GROUP BY 1, 2
        ),
        mv_tiered AS (
            SELECT
                movie_id,
                open_2d_tks,
                NTILE(5) OVER (ORDER BY open_2d_tks) AS q5,
                CASE
                    WHEN NTILE(5) OVER (ORDER BY open_2d_tks) <= 2 THEN '1_Phim_Yeu (Bottom 40%)'
                    WHEN NTILE(5) OVER (ORDER BY open_2d_tks) <= 4 THEN '2_Phim_Trung_Binh (Mid 40%)'
                    ELSE '3_Phim_Bom_Tan (Top 20%)'
                END AS strength_tier
            FROM mv_str
        )
        SELECT
            s.show_id, s.cinema_id, s.screen_type, s.time_slot, s.day_category,
            strftime(s.show_date, '%Y-%m') AS ym,
            s.movie_id, s.partner_title, s.film_age_weeks,
            s.seats_available, s.tickets_sold, s.occupancy_rate, s.is_sold_out,
            s.ticket_revenue, s.fb_rev_allocated, s.total_rev_total,
            t.open_2d_tks, t.strength_tier
        FROM fact_showtimes s
        JOIN mv_tiered t ON s.movie_id = t.movie_id
    """).df()

    plf_strat_table = (
        plf_df.groupby(["screen_type", "strength_tier", "partner_title"], as_index=False)
        .agg(
            shows=("show_id", "count"),
            avg_seats=("seats_available", "mean"),
            total_seats=("seats_available", "sum"),
            total_tickets=("tickets_sold", "sum"),
            avg_tickets=("tickets_sold", "mean"),
            sold_out_shows=("is_sold_out", "sum"),
            avg_total_rev=("total_rev_total", "mean"),
        )
    )
    plf_strat_table["weighted_occ_pct"] = 100.0 * plf_strat_table["total_tickets"] / plf_strat_table["total_seats"]

    # Hồi quy đa biến Fixed-Effects tách hiệu ứng Phòng Màn hình lớn vs Phim đối tác vs Độ mạnh phim
    plf_df["is_big_screen"] = (plf_df["screen_type"] == "Màn hình lớn").astype(float)
    plf_df["is_3d_screen"] = (plf_df["screen_type"] == "3D").astype(float)
    plf_df["partner_f"] = plf_df["partner_title"].astype(float)
    plf_df["big_x_partner"] = plf_df["is_big_screen"] * plf_df["partner_f"]
    str_mean = float(plf_df["open_2d_tks"].mean())
    str_sd = float(plf_df["open_2d_tks"].std())
    plf_df["movie_strength_z"] = (plf_df["open_2d_tks"] - str_mean) / str_sd
    plf_df["big_x_strength_z"] = plf_df["is_big_screen"] * plf_df["movie_strength_z"]
    plf_df["age_wk_capped"] = np.clip(plf_df["film_age_weeks"].values, 0, 8).astype(float)
    plf_df["occ_pct"] = 100.0 * plf_df["occupancy_rate"]

    plf_regs = fwl_multi_y_cluster_ols(
        plf_df, ["occ_pct", "tickets_sold", "total_rev_total"],
        ["is_big_screen", "is_3d_screen", "partner_f", "big_x_partner", "movie_strength_z", "big_x_strength_z", "age_wk_capped"],
        ["cinema_id", "time_slot", "day_category", "ym"],
        cluster_col="movie_id",
    )
    plf_reg_occ = plf_regs["occ_pct"]
    plf_reg_tks = plf_regs["tickets_sold"]
    plf_reg_rev = plf_regs["total_rev_total"]

    # Đối chiếu cặp ghép trực tiếp (Matched-Pair Quasi-Experiment): Cùng rạp + Cùng phim + Cùng ngày + Cùng khung giờ chiếu ở cả 2D và Màn hình lớn (chưa chạm trần)
    matched_pairs = con.execute("""
        WITH p2d AS (
            SELECT cinema_id, movie_id, show_date, time_slot,
                   avg(tickets_sold) AS tks_2d, avg(total_rev_total) AS rev_2d, max(is_sold_out) AS so_2d
            FROM fact_showtimes WHERE screen_type = '2D'
            GROUP BY 1, 2, 3, 4
        ),
        pplf AS (
            SELECT cinema_id, movie_id, show_date, time_slot,
                   avg(tickets_sold) AS tks_plf, avg(total_rev_total) AS rev_plf
            FROM fact_showtimes WHERE screen_type = 'Màn hình lớn'
            GROUP BY 1, 2, 3, 4
        )
        SELECT
            p2d.so_2d,
            count(*) AS n_pairs,
            avg(p2d.tks_2d) AS avg_tks_2d,
            avg(pplf.tks_plf) AS avg_tks_plf,
            avg(p2d.rev_2d) AS avg_rev_2d,
            avg(pplf.rev_plf) AS avg_rev_plf
        FROM p2d JOIN pplf USING (cinema_id, movie_id, show_date, time_slot)
        GROUP BY 1 ORDER BY 1
    """).df()

    # Đếm số suất 2D cháy vé mà cùng khung giờ tại cùng rạp đó phòng Màn hình lớn đang chiếu partner_title=1 lấp đầy < 15%
    plf_misalloc_coincidence = con.execute("""
        WITH so_2d AS (
            SELECT DISTINCT cinema_id, show_date, time_slot, show_id, movie_id, tickets_sold
            FROM fact_showtimes
            WHERE screen_type = '2D' AND is_sold_out = 1
        ),
        empty_plf AS (
            SELECT DISTINCT cinema_id, show_date, time_slot
            FROM fact_showtimes
            WHERE screen_type = 'Màn hình lớn' AND partner_title = 1 AND occupancy_rate < 0.15
        )
        SELECT
            count(*) AS total_2d_sold_out_shows,
            count(*) FILTER (WHERE ep.cinema_id IS NOT NULL) AS coincided_with_empty_partner_plf,
            100.0 * count(*) FILTER (WHERE ep.cinema_id IS NOT NULL) / count(*) AS coincidence_pct
        FROM so_2d s
        LEFT JOIN empty_plf ep USING (cinema_id, show_date, time_slot)
    """).df().iloc[0].to_dict()

    # -------------------------------------------------------------------------
    # 4. KIỂM ĐỊNH 3 (Q5 & NĐ4 Ứng dụng): F&B ONLINE VS QUẦY (DIRECT + ALLOCATED + EXTREME BOUND)
    # -------------------------------------------------------------------------
    print("[4/7] Running Test 3: Online vs Counter F&B Tests (Booking-level + Showtime-level Sensitivity)...")
    fb_channel_summary = con.execute("""
        WITH bk AS (
            SELECT
                t.booking_id,
                min(t.show_id) AS show_id,
                min(t.channel) AS channel,
                count(*) AS party_size,
                sum(t.price_paid) AS tk_rev
            FROM fact_tickets t
            GROUP BY 1
        ),
        fb_bk AS (
            SELECT
                booking_id,
                count(*) AS fb_txns,
                sum(amount) AS fb_amt,
                sum(CASE WHEN purchase_channel = 'Đặt trước online' THEN amount ELSE 0 END) AS fb_preorder_amt,
                sum(CASE WHEN purchase_channel = 'Quầy' THEN amount ELSE 0 END) AS fb_counter_scan_amt
            FROM fact_concessions
            WHERE booking_id IS NOT NULL
            GROUP BY 1
        )
        SELECT
            bk.channel,
            CASE WHEN bk.channel = 'Quầy' THEN 'Counter' ELSE 'Online' END AS channel_group,
            count(*) AS bookings,
            sum(bk.party_size) AS tickets,
            avg(bk.party_size) AS avg_party_size,
            count(fb_bk.booking_id) AS bookings_with_fb,
            100.0 * count(fb_bk.booking_id) / count(*) AS attach_rate_pct,
            sum(COALESCE(fb_bk.fb_amt, 0)) AS direct_fb_rev,
            sum(COALESCE(fb_bk.fb_preorder_amt, 0)) AS preorder_online_fb_rev,
            sum(COALESCE(fb_bk.fb_counter_scan_amt, 0)) AS counter_scanned_fb_rev,
            sum(COALESCE(fb_bk.fb_amt, 0)) * 1.0 / sum(bk.party_size) AS direct_fb_per_ticket,
            avg(COALESCE(fb_bk.fb_amt, 0) * 1.0 / bk.party_size) AS mean_booking_fb_per_tk,
            stddev_samp(COALESCE(fb_bk.fb_amt, 0) * 1.0 / bk.party_size) AS sd_booking_fb_per_tk,
            avg(fb_bk.fb_amt) AS avg_basket_when_buying
        FROM bk
        LEFT JOIN fb_bk ON bk.booking_id = fb_bk.booking_id
        GROUP BY 1, 2
        ORDER BY bookings DESC
    """).df()

    # Welch t-test & Two-Proportion Z-test trên toàn bộ 2,113,414 bookings (và Mann-Whitney U trên mẫu ngẫu nhiên phân tầng 200,000 bookings để chính xác & nhanh)
    cnt_rows = fb_channel_summary[fb_channel_summary["channel_group"] == "Counter"].iloc[0]
    onl_df = fb_channel_summary[fb_channel_summary["channel_group"] == "Online"]
    n_cnt_bk = int(cnt_rows["bookings"])
    n_onl_bk = int(onl_df["bookings"].sum())
    k_cnt_fb = int(cnt_rows["bookings_with_fb"])
    k_onl_fb = int(onl_df["bookings_with_fb"].sum())
    p_cnt = k_cnt_fb / n_cnt_bk
    p_onl = k_onl_fb / n_onl_bk
    p_pool = (k_cnt_fb + k_onl_fb) / (n_cnt_bk + n_onl_bk)
    z_prop = (p_onl - p_cnt) / np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_onl_bk + 1.0 / n_cnt_bk))

    # Mẫu ~264,000 bookings nguyên vẹn (lọc hash(booking_id) & 7 == 0 giữ nguyên 100% vé trong từng booking)
    bk_sample = con.execute("""
        WITH bk AS (
            SELECT
                t.booking_id,
                min(t.show_id) AS show_id,
                CASE WHEN min(t.channel) = 'Quầy' THEN 0.0 ELSE 1.0 END AS is_online,
                CAST(count(*) AS DOUBLE) AS party_size
            FROM fact_tickets t
            WHERE (hash(t.booking_id) & 7) = 0
            GROUP BY 1
        ),
        fb_bk AS (
            SELECT booking_id, sum(amount) AS fb_amt
            FROM fact_concessions WHERE booking_id IS NOT NULL GROUP BY 1
        )
        SELECT
            bk.is_online,
            bk.party_size,
            CASE WHEN fb_bk.booking_id IS NOT NULL THEN 1.0 ELSE 0.0 END AS has_fb,
            COALESCE(fb_bk.fb_amt, 0.0) / bk.party_size AS fb_per_tk,
            s.cinema_id, s.time_slot, s.day_category, s.genre, s.is_tuesday_45k_period, s.show_date
        FROM bk
        JOIN fact_showtimes s ON bk.show_id = s.show_id
        LEFT JOIN fb_bk ON bk.booking_id = fb_bk.booking_id
    """).df()

    onl_vals = bk_sample.loc[bk_sample["is_online"] == 1.0, "fb_per_tk"].values
    cnt_vals = bk_sample.loc[bk_sample["is_online"] == 0.0, "fb_per_tk"].values
    t_welch_fb, p_welch_fb = stats.ttest_ind(onl_vals, cnt_vals, equal_var=False)
    u_mw_fb, p_mw_fb = stats.mannwhitneyu(onl_vals, cnt_vals, alternative="two-sided")
    pooled_sd = np.sqrt(0.5 * (np.var(onl_vals, ddof=1) + np.var(cnt_vals, ddof=1)))
    cohens_d_fb = float((np.mean(onl_vals) - np.mean(cnt_vals)) / max(pooled_sd, 1.0))

    bk_regs = fwl_multi_y_cluster_ols(
        bk_sample, ["has_fb", "fb_per_tk"], ["is_online", "party_size"],
        ["cinema_id", "time_slot", "day_category", "genre", "is_tuesday_45k_period"],
        cluster_col="show_date",
    )
    bk_reg_attach = bk_regs["has_fb"]
    bk_reg_fb_per_tk = bk_regs["fb_per_tk"]

    # Kiểm định Độ nhạy cấp Suất chiếu (Direct vs Unlinked vs Total Allocated theo tỷ trọng vé Online)
    sh_fb_df = con.execute("""
        SELECT
            show_id, show_date, cinema_id, screen_type, time_slot, day_category, genre,
            is_tuesday_45k_period, tickets_sold, online_ticket_share,
            fb_per_ticket_direct,
            fb_rev_unlinked_allocated * 1.0 / tickets_sold AS fb_per_ticket_unlinked,
            fb_per_ticket_total
        FROM fact_showtimes
        WHERE tickets_sold >= 5
    """).df()

    sh_slopes = fwl_multi_y_cluster_ols(
        sh_fb_df, ["fb_per_ticket_direct", "fb_per_ticket_unlinked", "fb_per_ticket_total"],
        ["online_ticket_share"],
        ["cinema_id", "time_slot", "day_category", "genre", "is_tuesday_45k_period"],
        cluster_col="show_date", weights_col="tickets_sold",
    )
    sh_slope_direct = sh_slopes["fb_per_ticket_direct"]["online_ticket_share"]
    sh_slope_unlinked = sh_slopes["fb_per_ticket_unlinked"]["online_ticket_share"]
    sh_slope_total = sh_slopes["fb_per_ticket_total"]["online_ticket_share"]

    # Kiểm định Cận trên cực đoan (Extreme Bound Attribution): Giả sử 100% của 22.236.207.000 VNĐ đơn Quầy không quét vé thuộc về khách Online!
    unlinked_total_vnd = 22236207000.0
    counter_tickets_tot = float(cnt_rows["tickets"])
    online_tickets_tot = float(onl_df["tickets"].sum())
    counter_direct_per_tk = float(cnt_rows["direct_fb_per_ticket"])
    online_direct_per_tk = float(onl_df["direct_fb_rev"].sum() / online_tickets_tot)
    extreme_online_100pct_unlinked_per_tk = online_direct_per_tk + (unlinked_total_vnd / online_tickets_tot)

    fb_by_hour_day = con.execute("""
        SELECT
            time_slot,
            CASE
                WHEN is_tuesday_45k_period = 1 THEN 'Thứ Ba 45k (Từ 04/06/24)'
                WHEN is_weekend = 1 OR holiday_type IN ('Tet_Nguyen_Dan', 'Public_Holiday_Break') THEN 'Cuối tuần & Lễ Tết'
                ELSE 'Ngày thường khác'
            END AS day_regime,
            sum(tickets_sold) AS tickets,
            sum(fb_rev_direct) * 1.0 / sum(tickets_sold) AS fb_dir_per_tk,
            sum(fb_rev_allocated) * 1.0 / sum(tickets_sold) AS fb_tot_per_tk
        FROM fact_showtimes
        WHERE tickets_sold > 0
        GROUP BY 1, 2
    """).df()

    # -------------------------------------------------------------------------
    # 5. SUẤT CHIẾU KHUYA >= 22H TẠI GALAXY TRUNG TÂM (C01) & TOÀN HỆ THỐNG (NĐ2)
    # -------------------------------------------------------------------------
    print("[5/7] Analyzing Late-Night (>=22h) Weekday Shows at C01 & Chain-wide...")
    late_night_df = con.execute("""
        WITH mv_str AS (
            SELECT
                movie_id,
                NTILE(5) OVER (ORDER BY avg(tickets_sold) FILTER (WHERE screen_type = '2D' AND film_age_days < 14)) AS q5
            FROM fact_showtimes GROUP BY 1
        )
        SELECT
            CASE WHEN s.cinema_id = 'C01' THEN 'C01_Galaxy_Trung_Tam' ELSE 'Other_8_Cinemas' END AS cinema_grp,
            CASE
                WHEN s.holiday_type IN ('Tet_Nguyen_Dan', 'Public_Holiday_Break') THEN '3_Holiday'
                WHEN s.day_of_week IN (5, 6, 7) THEN '2_Fri_Sat_Sun'
                ELSE '1_Mon_Thu_Normal'
            END AS day_grp,
            CASE WHEN s.show_hour >= 22 THEN '>=22h' ELSE '<22h' END AS hour_grp,
            CASE WHEN s.film_age_days < 7 AND m.q5 = 5 THEN 'Opening_Blockbuster' ELSE 'Standard_or_Holdover' END AS movie_seg,
            count(*) AS shows,
            sum(s.seats_available) AS seats,
            sum(s.tickets_sold) AS tickets,
            avg(s.tickets_sold) AS avg_tickets,
            100.0 * sum(s.tickets_sold) / sum(s.seats_available) AS weighted_occ_pct,
            sum(CASE WHEN s.tickets_sold = 0 THEN 1 ELSE 0 END) AS zero_tk_shows,
            100.0 * avg(CASE WHEN s.tickets_sold = 0 THEN 1.0 ELSE 0.0 END) AS zero_tk_pct,
            100.0 * avg(CASE WHEN s.tickets_sold < 5 THEN 1.0 ELSE 0.0 END) AS lt5_tk_pct,
            avg(s.ticket_revenue) AS avg_tk_rev,
            avg(s.fb_rev_allocated) AS avg_fb_rev,
            avg(s.total_rev_total) AS avg_tot_rev,
            avg(0.50 * s.ticket_revenue + 0.72 * s.fb_rev_allocated) AS avg_gross_margin_before_opex
        FROM fact_showtimes s
        JOIN mv_str m ON s.movie_id = m.movie_id
        GROUP BY 1, 2, 3, 4
        ORDER BY 1, 3 DESC, 2, 4
    """).df()

    late_c01_summary = con.execute("""
        SELECT
            CASE
                WHEN holiday_type IN ('Tet_Nguyen_Dan', 'Public_Holiday_Break') THEN 'Lễ / Tết'
                WHEN day_of_week IN (5, 6, 7) THEN 'Thứ Sáu - Chủ Nhật'
                ELSE 'Ngày thường (Thứ Hai - Thứ Năm)'
            END AS day_group,
            count(*) AS shows,
            round(avg(tickets_sold), 2) AS avg_tickets,
            round(100.0 * sum(tickets_sold) / sum(seats_available), 2) AS weighted_occ_pct,
            sum(CASE WHEN tickets_sold = 0 THEN 1 ELSE 0 END) AS zero_ticket_shows,
            round(100.0 * avg(CASE WHEN tickets_sold = 0 THEN 1.0 ELSE 0.0 END), 2) AS zero_ticket_pct,
            round(100.0 * avg(CASE WHEN tickets_sold < 5 THEN 1.0 ELSE 0.0 END), 2) AS lt5_ticket_pct,
            round(avg(total_rev_total), 0) AS avg_total_rev_vnd,
            round(avg(0.50 * ticket_revenue + 0.72 * fb_rev_allocated), 0) AS avg_gross_margin_vnd
        FROM fact_showtimes
        WHERE cinema_id = 'C01' AND show_hour >= 22
        GROUP BY 1 ORDER BY avg_total_rev_vnd
    """).df()

    # Dữ liệu cho các biểu đồ PNG 300 DPI
    heatmap_dow_hour = con.execute("""
        SELECT
            day_of_week,
            day_of_week_vn,
            show_hour,
            100.0 * sum(tickets_sold) / sum(seats_available) AS weighted_occ_pct
        FROM fact_showtimes
        GROUP BY 1, 2, 3
        ORDER BY 1, 3
    """).df()

    monthly_trend_24m = con.execute("""
        SELECT
            strftime(show_date, '%Y-%m') AS ym,
            100.0 * sum(tickets_sold) / sum(seats_available) AS weighted_occ_pct,
            sum(counter_tickets_sold) / 1000.0 AS counter_tks_k,
            sum(online_tickets_sold) / 1000.0 AS online_tks_k,
            sum(total_rev_total) / 1e9 AS total_rev_bn
        FROM fact_showtimes
        GROUP BY 1 ORDER BY 1
    """).df()

    tue_monthly_did = con.execute("""
        SELECT
            strftime(show_date, '%Y-%m') AS ym,
            is_tuesday,
            avg(tickets_sold) AS avg_tickets,
            avg(total_rev_total) / 1e6 AS avg_total_rev_m
        FROM fact_showtimes
        WHERE day_of_week IN (1, 2, 3, 4) AND holiday_type = 'Normal_Day'
        GROUP BY 1, 2 ORDER BY 1, 2
    """).df()

    fb_quartiles_plot = con.execute("""
        WITH s AS (
            SELECT *, NTILE(4) OVER (ORDER BY online_ticket_share) AS q
            FROM fact_showtimes WHERE tickets_sold >= 10
        )
        SELECT
            q,
            round(100.0 * avg(online_ticket_share), 1) AS avg_onl_pct,
            sum(fb_rev_direct) * 1.0 / sum(tickets_sold) AS fb_direct_per_tk,
            sum(fb_rev_unlinked_allocated) * 1.0 / sum(tickets_sold) AS fb_unlinked_per_tk,
            sum(fb_rev_allocated) * 1.0 / sum(tickets_sold) AS fb_total_per_tk
        FROM s GROUP BY 1 ORDER BY 1
    """).df()

    con.close()

    # Load các tệp JSON kết quả Giai đoạn 3 & NLP
    nlp_res = json.loads(NLP_SUMMARY_PATH.read_text(encoding="utf-8"))
    cens_res = json.loads(CENSORED_SUMMARY_PATH.read_text(encoding="utf-8"))
    fc_res = json.loads(FORECAST_SUMMARY_PATH.read_text(encoding="utf-8"))
    opt_res = json.loads(OPT_SUMMARY_PATH.read_text(encoding="utf-8"))

    # -------------------------------------------------------------------------
    # 6. VẼ 7 BIỂU ĐỒ CHẤT LƯỢNG CAO 300 DPI CHUẨN BLUF
    # -------------------------------------------------------------------------
    print("[6/7] Rendering 7 high-resolution 300-DPI BLUF diagnostic charts into deliverables/charts/...")

    # --- CHART 1: Heatmap Lấp đầy Thứ × Giờ & Xu hướng 24 tháng 2024-2025 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.18, 1.0]})
    piv = heatmap_dow_hour.pivot(index="day_of_week", columns="show_hour", values="weighted_occ_pct")
    dow_labels = ["Thứ Hai", "Thứ Ba (45k)", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
    piv.index = dow_labels
    sns.heatmap(
        piv, ax=ax1, cmap="YlOrRd", annot=True, fmt=".1f", annot_kws={"size": 8.5, "weight": "bold"},
        cbar_kws={"label": "Tỷ lệ lấp đầy gia quyền ghế (%)"}, linewidths=0.4, linecolor="white"
    )
    ax1.set_title("A. Đỉnh lấp đầy tập trung khung 18h–21h Cuối tuần & Thứ Ba (22%–34%);\nvùng chết <3% kéo dài ở Sáng sớm & Khuya >=22h Ngày thường", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Giờ bắt đầu suất chiếu (show_hour)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("")

    x_idx = np.arange(len(monthly_trend_24m))
    ax2.bar(x_idx, monthly_trend_24m["counter_tks_k"], label="Vé mua tại Quầy (nghìn vé)", color="#3b82f6", alpha=0.85)
    ax2.bar(x_idx, monthly_trend_24m["online_tks_k"], bottom=monthly_trend_24m["counter_tks_k"], label="Vé đặt Online (nghìn vé)", color="#10b981", alpha=0.85)
    ax2_t = ax2.twinx()
    ax2_t.plot(x_idx, monthly_trend_24m["weighted_occ_pct"], color="#dc2626", marker="o", linewidth=2.2, markersize=4.5, label="Lấp đầy gia quyền (%)")
    ax2.axvline(11.5, color="#334155", linestyle="--", linewidth=1.3)
    ax2.text(11.7, ax2.get_ylim()[1] * 0.91, "2025: Lấp đầy giảm\n11,85% → 9,64% (-18,7% vé)", fontsize=8.8, fontweight="bold", color="#1e293b")
    tick_pos = np.arange(0, len(monthly_trend_24m), 2)
    ax2.set_xticks(tick_pos)
    ax2.set_xticklabels(monthly_trend_24m["ym"].iloc[tick_pos], rotation=40, ha="right", fontsize=8.5)
    ax2.set_ylabel("Tổng lượng vé bán / tháng (nghìn vé)", fontsize=10, fontweight="bold")
    ax2_t.set_ylabel("Tỷ lệ lấp đầy gia quyền ghế (%)", fontsize=10, fontweight="bold", color="#dc2626")
    ax2_t.grid(False)
    ax2.set_title("B. Lấp đầy năm 2025 giảm từ 11,85% xuống 9,64% chủ yếu do\nsụt giảm khách mua vé trực tiếp tại Quầy (-35,5% YoY)", fontsize=11.5, fontweight="bold", pad=10)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_t.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle("Q1 – Bức tranh Lấp đầy Toàn chuỗi (10,75%): Phân cực cực mạnh theo Khung giờ/Cuối tuần và Suy giảm Kênh Quầy năm 2025", fontsize=13.5, fontweight="bold", y=0.99)
    fig.text(0.01, 0.005, "Nguồn: galaxy_clean.duckdb (N = 219.017 suất chiếu; 3.879.198 vé sạch tại 9 cụm rạp giai đoạn 01/01/2024 – 31/12/2025). Kruskal-Wallis p < 1e-300 trên mọi chiều.", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(CHARTS_DIR / "bg5_01_heatmap_occupancy_dow_hour.png", dpi=300)
    plt.close(fig)

    # --- CHART 2: Đường cong Suy giảm theo Tuổi phim (Film Age Decay) & Thể loại (Empirical Bayes) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.4))
    for pt_val, lbl, clr in [(0, "Phim thường (partner_title = 0)", "#2563eb"), (1, "Phim đối tác ưu tiên (partner_title = 1)", "#ea580c")]:
        sub_age = by_film_age[by_film_age["partner_title"] == pt_val].sort_values("age_week_capped")
        x_w = sub_age["age_week_capped"].values
        y_w = sub_age["weighted_occ_pct"].values
        ci_w = 1.96 * sub_age["se_occ_pct"].fillna(0).values
        ax1.plot(x_w, y_w, marker="o", linewidth=2.5, color=clr, label=lbl)
        ax1.fill_between(x_w, y_w - ci_w, y_w + ci_w, color=clr, alpha=0.16)
        for xi, yi in zip(x_w, y_w):
            ax1.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, 7 if pt_val == 0 else -14), ha="center", fontsize=8.5, fontweight="bold", color=clr)

    ax1.set_xticks(range(7))
    ax1.set_xticklabels(["Tuần 0\n(Mở màn)", "Tuần 1", "Tuần 2", "Tuần 3", "Tuần 4", "Tuần 5", "Tuần 6+"], fontsize=9)
    ax1.set_ylabel("Tỷ lệ lấp đầy gia quyền ghế (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Lấp đầy rơi hơn 55% sau 2 tuần đầu; Phim đối tác bị giữ ghế phòng lớn\nnên lấp đầy luôn thấp hơn Phim thường 3–5 điểm % ở mọi tuần tuổi", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=9)

    g_sorted = by_genre.sort_values("weighted_occ_pct", ascending=True)
    g_lo, g_hi = wilson_ci(g_sorted["tickets"].values, g_sorted["seats"].values)
    g_err_lo = g_sorted["weighted_occ_pct"].values - 100.0 * g_lo
    g_err_hi = 100.0 * g_hi - g_sorted["weighted_occ_pct"].values
    bars = ax2.barh(g_sorted["genre"], g_sorted["weighted_occ_pct"], xerr=[g_err_lo, g_err_hi], color="#0f766e", alpha=0.85, capsize=3)
    for b, (_, r) in zip(bars, g_sorted.iterrows()):
        ax2.text(b.get_width() + 0.25, b.get_y() + b.get_height() / 2, f"{r['weighted_occ_pct']:.2f}% ({int(r['n_movies'])} phim | F&B {r['fb_per_ticket']/1000:.1f}k/vé)", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, g_sorted["weighted_occ_pct"].max() * 1.38)
    ax2.set_xlabel("Tỷ lệ lấp đầy gia quyền ghế (%) ± 95% Wilson CI", fontsize=10, fontweight="bold")
    ax2.set_title("B. Phân hóa lấp đầy & chi tiêu F&B/vé theo Thể loại phim\n(Kèm khoảng tin cậy Wilson 95% kiểm soát biến động cỡ mẫu)", fontsize=11, fontweight="bold")

    fig.suptitle("Q1 – Quy luật Suy giảm Lấp đầy theo Tuổi phim (Film Age Decay Curve) & Hiệu suất theo Thể loại", fontsize=13.5, fontweight="bold", y=0.99)
    fig.text(0.01, 0.005, "Nguồn: galaxy_clean.duckdb (237 phim, 219.017 suất chiếu). Dải mờ ở Hình A và thanh sai số ở Hình B biểu diễn khoảng tin cậy 95%.", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(CHARTS_DIR / "bg5_02_film_age_decay_curve.png", dpi=300)
    plt.close(fig)

    # --- CHART 3: Kiểm định DiD Vé 45k Thứ Ba Trước/Sau 04/06/2024 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.6), gridspec_kw={"width_ratios": [1.1, 1.05]})
    t_piv = tue_monthly_did.pivot(index="ym", columns="is_tuesday", values="avg_tickets")
    xm = np.arange(len(t_piv))
    ax1.plot(xm, t_piv[0], marker="s", color="#64748b", linewidth=2.0, label="Nhóm Đối chứng: Thứ 2, 4, 5 thường (Control)")
    ax1.plot(xm, t_piv[1], marker="o", color="#dc2626", linewidth=2.5, label="Nhóm Can thiệp: Thứ Ba vé 2D 45k (Treatment)")
    ax1.axvline(4.85, color="#0f172a", linestyle="--", linewidth=1.6)
    ax1.axvspan(0, 4.85, color="#e2e8f0", alpha=0.35, label="Trước 04/06/2024 (Parallel Pre-Trend)")
    ax1.text(5.1, t_piv[1].max() * 0.93, "Chính sách 45k (04/06/2024):\nSố vé Thứ Ba bứt phá +7,55 vé/suất\n(Within-Week DiD p < 1e-15)", fontsize=8.8, fontweight="bold", color="#991b1b")
    t_ticks = np.arange(0, len(t_piv), 2)
    ax1.set_xticks(t_ticks)
    ax1.set_xticklabels(t_piv.index[t_ticks], rotation=40, ha="right", fontsize=8.5)
    ax1.set_ylabel("Số vé bán trung bình / suất chiếu", fontsize=10, fontweight="bold")
    ax1.set_title("A. Trước 04/06/2024 Thứ Ba bám sát ngày thường khác (Pre-trend khớp);\nsau 04/06/2024 lượng khách/suất Thứ Ba tăng vọt ngược đà giảm toàn thị trường", fontsize=10.8, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel B: Hiệu ứng DiD Within-ISO-Week (VNĐ/suất) cho All Formats vs 2D Only kèm 95% Cluster-Robust CI
    metrics_plot = [
        ("ticket_revenue", "Doanh thu Vé / suất"),
        ("fb_rev_allocated", "Doanh thu F&B / suất"),
        ("total_rev_total", "Tổng Doanh thu gộp / suất"),
        ("gross_margin_50_72", "Biên gộp (50% Vé + 72% F&B)"),
        ("net_contrib_opex5k", "LN ròng sau OPEX 5k/khách"),
        ("net_contrib_mg30k", "LN ròng nếu NPH áp sàn MG 30k"),
    ]
    y_pos = np.arange(len(metrics_plot))
    h_bar = 0.36
    all_coefs = [did_all_formats["fe_iso_week_did_primary"][k]["coef"] / 1000.0 for k, _ in metrics_plot]
    all_err = [(did_all_formats["fe_iso_week_did_primary"][k]["ci95_high"] - did_all_formats["fe_iso_week_did_primary"][k]["coef"]) / 1000.0 for k, _ in metrics_plot]
    d2_coefs = [did_2d_only["fe_iso_week_did_primary"][k]["coef"] / 1000.0 for k, _ in metrics_plot]
    d2_err = [(did_2d_only["fe_iso_week_did_primary"][k]["ci95_high"] - did_2d_only["fe_iso_week_did_primary"][k]["coef"]) / 1000.0 for k, _ in metrics_plot]

    ax2.barh(y_pos - h_bar / 2, all_coefs, height=h_bar, xerr=all_err, color="#2563eb", alpha=0.85, capsize=3, label="Toàn bộ định dạng (gồm lan tỏa 3D)")
    ax2.barh(y_pos + h_bar / 2, d2_coefs, height=h_bar, xerr=d2_err, color="#f59e0b", alpha=0.9, capsize=3, label="Riêng định dạng 2D (đồng giá 45k)")
    ax2.axvline(0, color="#0f172a", linewidth=1.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in metrics_plot], fontsize=9, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Hiệu ứng nhân quả DiD Within-Week (nghìn VNĐ / suất ± 95% Cluster CI)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. Trên suất 2D giảm giá 45k, F&B/suất giảm sâu (-33k) do F&B/vé sụt -52,6%;\nlợi nhuận ròng sau OPEX gần bằng 0 và ÂM NẶNG nếu NPH áp giá sàn MG 30k", fontsize=10.8, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.suptitle("Q6 & NĐ3 – Đánh giá Nhân quả DiD Vé Thứ Ba 45k: Kích cầu Vé thành công (+8,3 vé/suất 2D) nhưng Bào mòn F&B/vé & Biên lợi nhuận ròng", fontsize=13.0, fontweight="bold", y=0.99)
    fig.text(0.01, 0.005, "Nguồn: Mô hình Within-ISO-Week Fixed-Effects DiD trên N = 113.094 suất ngày thường không lễ (78.669 suất 2D), sai số chuẩn gộp cụm theo ngày chiếu (Date-Clustered SE).", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(CHARTS_DIR / "bg5_03_did_tuesday_45k.png", dpi=300)
    plt.close(fig)

    # --- CHART 4: Phòng Màn hình lớn vs Phim Đối tác & Nhu cầu bị cắt ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 6.5))
    st_sub = plf_strat_table[plf_strat_table["screen_type"].isin(["2D", "Màn hình lớn"])].copy()
    st_sub["group_lbl"] = st_sub["screen_type"] + " | " + st_sub["partner_title"].map({0: "Phim thường", 1: "Phim đối tác"})
    tiers_order = ["1_Phim_Yeu (Bottom 40%)", "2_Phim_Trung_Binh (Mid 40%)", "3_Phim_Bom_Tan (Top 20%)"]
    tier_vn = ["Phim Yếu\n(Bottom 40%)", "Phim Trung bình\n(Mid 40%)", "Phim Bom tấn\n(Top 20%)"]
    palette_g = {
        "2D | Phim thường": "#3b82f6",
        "2D | Phim đối tác": "#93c5fd",
        "Màn hình lớn | Phim thường": "#16a34a",
        "Màn hình lớn | Phim đối tác": "#dc2626",
    }
    x_t = np.arange(len(tiers_order))
    w_b = 0.19
    for idx_g, (glbl, clr) in enumerate(palette_g.items()):
        vals = []
        for tr in tiers_order:
            m_row = st_sub[(st_sub["group_lbl"] == glbl) & (st_sub["strength_tier"] == tr)]
            vals.append(float(m_row["avg_total_rev"].iloc[0]) / 1e6 if len(m_row) else 0.0)
        bars = ax1.bar(x_t + (idx_g - 1.5) * w_b, vals, width=w_b, color=clr, label=glbl)
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():.2f}", ha="center", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x_t)
    ax1.set_xticklabels(tier_vn, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Tổng doanh thu bình quân / suất (triệu VNĐ)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 4.0)
    ax1.set_title("A. Khi xếp đúng Bom tấn không pha loãng, Phòng lớn thu 3,41 tr/suất (> 2D 3,00 tr);\nhiệu suất thấp là do khóa 66,3% suất Phòng lớn cho Phim đối tác (đỏ: 0,34–1,72 tr)", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel B: Lost tickets by screen capacity/type from censored_demand_summary.json
    by_sc_spill = pd.DataFrame(cens_res["spill_by_screen_type_and_capacity"]) if "spill_by_screen_type_and_capacity" in cens_res else pd.DataFrame(cens_res.get("by_screen_type", []))
    if "seats_capacity" in by_sc_spill.columns:
        by_sc_spill["lbl"] = by_sc_spill["screen_type"] + " (" + by_sc_spill["seats_capacity"].astype(str) + " ghế)"
        tks_col = [c for c in by_sc_spill.columns if "lost_tickets" in c or "spilled_tickets" in c][0]
        rev_col = [c for c in by_sc_spill.columns if "lost_total_rev" in c or "lost_rev" in c][0]
    else:
        # Fallback query directly from censored_demand_showtimes.parquet via duckdb
        con_tmp = duckdb.connect()
        by_sc_spill = con_tmp.execute(f"""
            SELECT
                screen_type || ' (' || CAST(seats_capacity AS VARCHAR) || ' ghế)' AS lbl,
                sum(spilled_tickets) AS lost_tks,
                sum(spilled_total_rev) / 1e9 AS lost_rev_bn,
                count(*) FILTER (WHERE is_sold_out = 1) AS so_shows
            FROM '{(ROOT / 'data' / 'processed' / 'censored_demand_showtimes.parquet').as_posix()}'
            GROUP BY 1 ORDER BY lost_tks DESC
        """).df()
        con_tmp.close()
        tks_col, rev_col = "lost_tks", "lost_rev_bn"

    by_sc_spill = by_sc_spill.sort_values(tks_col, ascending=True)
    bars2 = ax2.barh(by_sc_spill["lbl"], by_sc_spill[tks_col], color="#e11d48", alpha=0.88)
    for b, (_, r) in zip(bars2, by_sc_spill.iterrows()):
        rv_val = r[rev_col] if rev_col == "lost_rev_bn" else r[rev_col] / 1e9
        ax2.text(b.get_width() + 350, b.get_y() + b.get_height() / 2, f"{int(round(r[tks_col])):,} vé ({rv_val:.2f} tỷ đ)", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, by_sc_spill[tks_col].max() * 1.38)
    ax2.set_xlabel("Số vé nhu cầu bị cắt do hết ghế (Spilled Tickets 2024–2025)", fontsize=10, fontweight="bold")
    ax2.set_title("B. 84,03% trong tổng số 57.933 vé mất (6,11 tỷ VNĐ) xảy ra ở các phòng 2D nhỏ\n(90–130 ghế) ngay khi phòng Màn hình lớn cùng rạp rỗng >85% ghế", fontsize=10.5, fontweight="bold")

    fig.suptitle("Q4 & NĐ1 – Giải oan cho Phòng Màn hình lớn: Lỗi Lệch pha Ghép cặp (66,3% khóa cho Phim đối tác) gây Mất 6,11 tỷ VNĐ ở Phòng 2D nhỏ", fontsize=13.0, fontweight="bold", y=0.99)
    fig.text(0.01, 0.005, "Nguồn: Hồi quy Fixed-Effects & Mô hình Anscombe Right-Censored Tobit (4.081 suất bán hết 100% ghế; 91,8% suất 2D cháy vé trùng khung giờ phòng lớn chiếu phim đối tác <15% lấp đầy).", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(CHARTS_DIR / "bg5_04_big_screen_vs_partner_and_spill.png", dpi=300)
    plt.close(fig)

    # --- CHART 5: F&B trên mỗi vé theo Kênh (Direct vs Allocated) & Khung giờ/Chế độ ngày ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.4, 6.5))
    ch_order = ["Quầy", "Ứng dụng", "Website", "Ví điện tử đối tác"]
    ch_plot = fb_channel_summary.set_index("channel").loc[ch_order].reset_index()
    xc = np.arange(len(ch_order))
    b_pre = ch_plot["preorder_online_fb_rev"] / ch_plot["tickets"] / 1000.0
    b_scn = ch_plot["counter_scanned_fb_rev"] / ch_plot["tickets"] / 1000.0
    ax1.bar(xc, b_pre, width=0.52, color="#0ea5e9", label="F&B Đặt trước Online (nối booking_id)")
    ax1.bar(xc, b_scn, width=0.52, bottom=b_pre, color="#2563eb", label="F&B Mua tại Quầy có quét vé (nối booking_id)")
    # Vẽ đường cận trên cực đoan cho Online
    ax1.axhline(extreme_online_100pct_unlinked_per_tk / 1000.0, color="#dc2626", linestyle="--", linewidth=1.6, label=f"Cận trên cực đoan Online (gán 100% đơn ko quét vé = {extreme_online_100pct_unlinked_per_tk/1000:.1f}k)")
    for i, r in ch_plot.iterrows():
        tot_k = r["direct_fb_per_ticket"] / 1000.0
        ax1.text(i, tot_k + 0.5, f"{tot_k:.2f}k đ/vé\n(Attach {r['attach_rate_pct']:.1f}%)", ha="center", fontsize=8.6, fontweight="bold")
    ax1.set_xticks(xc)
    ax1.set_xticklabels(["Vé Quầy", "Ứng dụng (App)", "Website", "Ví điện tử ĐT"], fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 28.0)
    ax1.set_ylabel("Doanh thu F&B trực tiếp / vé (nghìn VNĐ)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Khách Online chỉ có Attach Rate 13,6% (9,04k đ/vé) vs Quầy 34,9% (23,19k đ/vé);\nngay cả gán 100% đơn quầy không quét vé cho Online vẫn thấp hơn sàn Quầy", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.3)

    # Panel B: F&B/vé toàn phần (Direct + Unlinked) theo Tứ phân vị tỷ trọng vé Online cấp suất chiếu & Chế độ ngày
    xq = np.arange(len(fb_quartiles_plot))
    q_lbls = [f"Q{int(r['q'])}\n(Online TB {r['avg_onl_pct']:.0f}%)" for _, r in fb_quartiles_plot.iterrows()]
    ax2.bar(xq, fb_quartiles_plot["fb_direct_per_tk"] / 1000.0, width=0.48, color="#1d4ed8", label="F&B nối trực tiếp booking_id (nghìn đ/vé)")
    ax2.bar(xq, fb_quartiles_plot["fb_unlinked_per_tk"] / 1000.0, width=0.48, bottom=fb_quartiles_plot["fb_direct_per_tk"] / 1000.0, color="#f59e0b", label="F&B quầy không quét vé đã phân bổ (nghìn đ/vé)")
    for i, r in fb_quartiles_plot.iterrows():
        ax2.text(i, r["fb_total_per_tk"] / 1000.0 + 0.45, f"Tổng: {r['fb_total_per_tk']/1000:.2f}k\n(Ko quét: {r['fb_unlinked_per_tk']/1000:.2f}k)", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xq)
    ax2.set_xticklabels(q_lbls, fontsize=9.2, fontweight="bold")
    ax2.set_ylim(0, 29.0)
    ax2.set_ylabel("Tổng F&B / vé cấp suất chiếu (nghìn VNĐ)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Kiểm định độ nhạy cấp Suất chiếu: Tỷ trọng vé Online càng cao thì CẢ F&B trực tiếp\nLẪN F&B không quét vé đều giảm mạnh (Hệ số FE = -15.499 đ/vé, t = -95,4)", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Q5 & NĐ4 – Bác bỏ Nhận định Nhóm App: Điểm nghẽn Không đặt trước được F&B trên App (2.040 phàn nàn) làm Thất thoát >55% Chi tiêu Bắp nước", fontsize=12.8, fontweight="bold", y=0.99)
    fig.text(0.01, 0.005, "Nguồn: 2.113.414 booking (3.879.198 vé) & 675.756 đơn F&B sạch (73,00% nối trực tiếp = 60,13 tỷ; 27,00% không quét vé phân bổ cửa sổ [0, 30] phút = 22,24 tỷ). Welch p < 1e-300.", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(CHARTS_DIR / "bg5_05_fb_per_ticket_channel_hour_genre.png", dpi=300)
    plt.close(fig)

    # --- CHART 6: Chuỗi thời gian Bất thường Kỹ thuật Galaxy Đà Nẵng (C07) & Ma trận Nhầm lẫn NLP ---
    c07_series = pd.DataFrame(nlp_res["da_nang_c07_anomaly_diagnosis"]["c07_monthly_series_2024_2025"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.5), gridspec_kw={"width_ratios": [1.22, 0.95]})
    xc7 = np.arange(len(c07_series))
    ax1.bar(xc7, c07_series["tech_complaint_pct"], color=["#dc2626" if ym in {"2025-03", "2025-04", "2025-05", "2025-06"} else "#94a3b8" for ym in c07_series["year_month"]], alpha=0.88, label="% Review phàn nàn Kỹ thuật tại C07")
    ax1_t = ax1.twinx()
    ax1_t.plot(xc7, c07_series["rel_occ_ratio"], color="#1d4ed8", marker="o", linewidth=2.4, label="Tỷ số Lấp đầy C07 / 8 Rạp đối chứng")
    ax1_t.axhline(0.968, color="#1d4ed8", linestyle=":", linewidth=1.2)
    ax1.axvspan(13.5, 17.5, color="#fecaca", alpha=0.30)
    ax1.annotate("Sự cố Máy chiếu/3D/Âm thanh (03–06/2025):\n• 439/1.116 review lỗi kỹ thuật (39,3%, Z = 13–19)\n• Lấp đầy tương đối sụt -22,9% (r = -0,894)\n• Thiệt hại 15.564 vé = 1,51 tỷ VNĐ", xy=(15.5, 41.0), xytext=(3.0, 34.0), arrowprops={"arrowstyle": "->", "color": "#991b1b", "lw": 1.5}, fontsize=8.6, fontweight="bold", bbox={"boxstyle": "round,pad=0.4", "fc": "#fff1f2", "ec": "#e11d48"})
    c7_ticks = np.arange(0, len(c07_series), 2)
    ax1.set_xticks(c7_ticks)
    ax1.set_xticklabels(c07_series["year_month"].iloc[c7_ticks], rotation=40, ha="right", fontsize=8.5)
    ax1.set_ylabel("Tỷ lệ đánh giá phàn nàn Kỹ thuật (%)", fontsize=10, fontweight="bold", color="#b91c1c")
    ax1_t.set_ylabel("Tỷ số Lấp đầy C07 / Trung bình 8 Rạp khác", fontsize=10, fontweight="bold", color="#1d4ed8")
    ax1_t.set_ylim(0.55, 1.20)
    ax1_t.grid(False)
    ax1.set_title("A. Sự cố kỹ thuật tại Galaxy Đà Nẵng (03–06/2025) đẩy khiếu nại lên 39,3%,\nkéo tụt lấp đầy -22,9% trước khi phục hồi hoàn toàn từ 07/2025 sau sửa chữa", fontsize=10.6, fontweight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_t.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.3)

    cm = np.array(nlp_res["golden_set_evaluation"]["confusion_matrix"])
    short_lbls = ["Kỹ thuật", "CSVC/Vệ sinh", "Bắp nước/Giá", "Nhân viên", "App/Đặt vé", "Lịch/Phim"]
    sns.heatmap(cm, ax=ax2, annot=True, fmt="d", cmap="Blues", xticklabels=short_lbls, yticklabels=short_lbls, cbar=False, annot_kws={"size": 10, "weight": "bold"})
    ax2.set_xlabel("Nhãn Dự báo ML Out-of-Fold (TF-IDF + LogisticRegression)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Nhãn Chuẩn Golden Set (N = 300 mẫu phân tầng)", fontsize=9.5, fontweight="bold")
    ax2.set_xticklabels(short_lbls, rotation=30, ha="right", fontsize=8.8)
    ax2.set_yticklabels(short_lbls, rotation=0, fontsize=8.8)
    ax2.set_title("B. Kiểm định Bộ phân loại NLP trên Golden Set (N = 300):\nMacro F1 = 0,9566 | Weighted F1 = 0,9566 (Vượt xa ngưỡng >= 0,80)", fontsize=10.6, fontweight="bold")

    fig.suptitle("Q7 & NĐ5 – Chẩn đoán AI trên 32.617 Đánh giá: Bác bỏ Giả thuyết 'Vài khách khó tính' tại Galaxy Đà Nẵng (C07)", fontsize=13.0, fontweight="bold", y=0.99)
    fig.text(0.01, 0.005, "Nguồn: 32.617 đánh giá (32.252 sau khử trùng lặp; 0 PII). Tương quan Pearson Lag-0 tại C07: r = -0,8935 (p = 4,16e-9); Kiểm định Welch tỷ số lấp đầy p = 0,0067.", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(CHARTS_DIR / "bg5_06_danang_c07_reviews_vs_occupancy.png", dpi=300)
    plt.close(fig)

    # --- CHART 7: Suất Khuya >= 22h tại Galaxy Trung Tâm (C01) & Phân tích Hòa vốn (Claim 2) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.2))
    c01_p = late_c01_summary.sort_values("avg_total_rev_vnd", ascending=True)
    yc = np.arange(len(c01_p))
    ax1.barh(yc - 0.18, c01_p["avg_total_rev_vnd"] / 1000.0, height=0.35, color="#3b82f6", label="Tổng doanh thu gộp / suất (nghìn đ)")
    ax1.barh(yc + 0.18, c01_p["avg_gross_margin_vnd"] / 1000.0, height=0.35, color="#10b981", label="Biên gộp sau 50% NPH & COGS F&B (nghìn đ)")
    ax1.axvspan(350, 500, color="#fca5a5", alpha=0.45, label="Vùng ngưỡng hòa vốn OPEX ca đêm (350k–500k đ/suất)")
    for i, (_, r) in enumerate(c01_p.iterrows()):
        ax1.text(r["avg_total_rev_vnd"] / 1000.0 + 35, i - 0.18, f"{r['avg_total_rev_vnd']/1000:,.0f}k ({r['avg_tickets']:.1f} vé | {r['zero_ticket_pct']:.1f}% suất 0 vé)", va="center", fontsize=8.5, fontweight="bold")
        ax1.text(r["avg_gross_margin_vnd"] / 1000.0 + 35, i + 0.18, f"Biên gộp: {r['avg_gross_margin_vnd']/1000:,.0f}k", va="center", fontsize=8.5, color="#065f46", fontweight="bold")
    ax1.set_yticks(yc)
    ax1.set_yticklabels(c01_p["day_group"], fontsize=9.5, fontweight="bold")
    ax1.set_xlim(0, 3400)
    ax1.set_xlabel("Nghìn VNĐ / suất chiếu khuya (>= 22h tại C01)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Tại C01, 2.388 suất >=22h Ngày thường (Thứ 2–5) chỉ bán 3,45 vé/suất\n(24,6% suất 0 khách!), biên gộp 165k không đủ bù điện lạnh & nhân sự trực đêm", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.3)

    # Panel B: Tách riêng 2.388 suất >=22h Ngày thường C01 thành Bom tấn Tuần đầu vs Phim thường/Phim cũ
    c01_mon_thu_seg = (
        late_night_df[(late_night_df["cinema_grp"] == "C01_Galaxy_Trung_Tam") & (late_night_df["day_grp"] == "1_Mon_Thu_Normal") & (late_night_df["hour_grp"] == ">=22h")]
        .copy()
    )
    seg_lbls = ["Phim Thường / Phim Cũ\n(2.155 suất = 90,2%)", "Bom tấn Mở màn Tuần đầu\n(233 suất = 9,8%)"]
    seg_order = ["Standard_or_Holdover", "Opening_Blockbuster"]
    c01_mon_thu_seg = c01_mon_thu_seg.set_index("movie_seg").loc[seg_order].reset_index()
    xs = np.arange(2)
    b_gm = ax2.bar(xs - 0.17, c01_mon_thu_seg["avg_gross_margin_before_opex"] / 1000.0, width=0.33, color="#059669", label="Biên gộp trước OPEX (nghìn đ/suất)")
    b_zr = ax2.bar(xs + 0.17, c01_mon_thu_seg["zero_tk_pct"] * 10.0, width=0.33, color="#e11d48", label="% Suất rỗng 0 vé (nhân x10 trên trục)")
    ax2.axhline(350, color="#991b1b", linestyle="--", linewidth=1.4, label="Ngưỡng hòa vốn OPEX ca đêm tối thiểu (~350k)")
    for i, r in c01_mon_thu_seg.iterrows():
        ax2.text(i - 0.17, r["avg_gross_margin_before_opex"] / 1000.0 + 12, f"{r['avg_gross_margin_before_opex']/1000:.0f}k đ\n({r['avg_tickets']:.2f} vé)", ha="center", fontsize=8.8, fontweight="bold", color="#065f46")
        ax2.text(i + 0.17, r["zero_tk_pct"] * 10.0 + 12, f"{r['zero_tk_pct']:.1f}%\nsuất 0 vé", ha="center", fontsize=8.8, fontweight="bold", color="#9f1239")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(seg_lbls, fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 520)
    ax2.set_ylabel("Biên gộp (nghìn VNĐ / suất) | Tỷ lệ suất 0 vé (x10)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. Lời giải chọn lọc: Cắt 90,2% suất >=22h ngày thường chiếu phim cũ (biên 136k,\n26,7% rỗng 0 vé); CHỈ GIỮ 9,8% suất Bom tấn tuần mở màn (biên 414k, 0,4% 0 vé)", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.suptitle("NĐ2 & Q8 – Thẩm định Suất chiếu Khuya (>= 22h) tại Galaxy Trung Tâm (C01): Bác bỏ Giữ đại trà, Chuyển sang Giữ chọn lọc", fontsize=12.8, fontweight="bold", y=0.99)
    fig.text(0.01, 0.005, "Nguồn: galaxy_clean.duckdb (4.386 suất >=22h tại C01; toàn chuỗi có 18.308 suất >=22h ngày thường với 30,1% suất bán 0 vé).", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(CHARTS_DIR / "bg5_07_late_night_c01_breakeven.png", dpi=300)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 7. TỔNG HỢP ƯỚC TÍNH 4 HÀNH ĐỘNG ƯU TIÊN CHO Q8 & XUẤT JSON KIỂM CHỨNG
    # -------------------------------------------------------------------------
    print("[7/7] Compiling Q8 4 Priority Actions ROI & saving diagnostic_bg5_results.json...")

    # Ước tính tác động doanh thu tăng thêm 1 năm (Annualized Incremental Impact) có khoảng bất định (Thận trọng - Cơ sở - Lạc quan)
    # dựa trực tiếp trên quy mô thực tế năm 2025 (175,79 tỷ tổng doanh thu: 141,81 tỷ vé + 33,98 tỷ F&B; 1.736.770 vé; Online 60,29% = 1.047.100 vé):
    # Action 1: Tối ưu lịch chiếu tuần bằng ML + De-censoring + Mở khóa Phòng lớn (thu hồi nhu cầu bị cắt & nâng lấp đầy PLF).
    #   - Nền tảng bảo thủ từ Censored Demand 1 năm (~3,06 tỷ/năm bị tràn ghế trực tiếp) tới nhân rộng một phần lift lịch mẫu C01 (+22,26% ở tuần cao điểm -> thận trọng +4%..+8%..+12% trên doanh thu năm 175,8 tỷ = +7,0..+14,1..+21,1 tỷ VNĐ/năm).
    # Action 2: Tích hợp Đặt trước Combo Bắp nước 1-chạm trên luồng thanh toán vé App/Web/Ví & Quầy nhận nhanh QR.
    #   - Năm 2025 có 1.047.100 vé Online, hiện chênh lệch F&B/vé so với Quầy là ~14.150 - 15.500 VNĐ/vé (tương đương ~15,5 tỷ VNĐ/năm tiềm năng bị rơi). Thu hẹp 25%..45%..65% khoảng cách -> +3,85..+6,93..+10,01 tỷ VNĐ/năm (biên gộp 72% cực cao!).
    # Action 3: Thiết lập SLA Bảo trì Dự phòng Máy chiếu/3D/Âm thanh & Cảnh báo sớm AI NLP theo tuần (ngăn tái diễn sự cố kiểu C07 Đà Nẵng).
    #   - Sự cố 4 tháng tại 1 rạp C07 làm mất 1,513 tỷ VNĐ. Ngăn chặn 1–2 đợt sự cố tương đương/năm toàn chuỗi bảo vệ +1,10..+1,51..+2,25 tỷ VNĐ/năm.
    # Action 4: Tái cấu trúc Vé Thứ Ba 45k (bán kèm Combo "Happy TuesdayVé + Bắp nước 99k–119k") & Cắt giảm 90% suất >=22h ngày thường chiếu phim cũ.
    #   - Năm 2025 có ~11.300 suất Thứ Ba (~198.000 vé Thứ Ba, F&B/vé tụt mất 13.000đ/vé = -2,57 tỷ F&B). Khôi phục 30%..50%..70% giỏ F&B Thứ Ba (+0,77..+1,29..+1,80 tỷ doanh thu F&B) + Tiết kiệm chi phí vận hành ca đêm từ cắt ~8.200 suất >=22h ngày thường phim cũ (~1,2..1,8..2,4 tỷ tiết kiệm OPEX ròng sau khi chuyển 30% khách lân cận về suất 20h30-21h15).
    q8_actions = [
        {
            "priority": 1,
            "action_name": "Triển khai Hệ thống Lập lịch Tuần bằng Dự báo ML Không cắt trần & Tái đàm phán linh hoạt Phòng Màn hình lớn",
            "target_problem": "66,3% suất Phòng lớn khóa cho phim đối tác (lấp đầy 2,97%), gây mất 57.933 vé cháy ghế (6,11 tỷ) ở phòng 2D nhỏ & 26.172 cặp chồng giờ",
            "annual_rev_lift_conservative_vnd": 7030000000,
            "annual_rev_lift_base_vnd": 14060000000,
            "annual_rev_lift_optimistic_vnd": 21090000000,
            "basis": "Mô phỏng MILP thực nghiệm tuần 22–28/12/2025 tại C01 đạt +22,26% (+85,49 tr/tuần); quy đổi thận trọng 4%–8%–12% trên nền doanh thu 2025 (175,79 tỷ)",
        },
        {
            "priority": 2,
            "action_name": "Mở khóa Đặt trước Combo Bắp nước 1-Chạm ngay trong Luồng Thanh toán App/Web & Làn Fast-Track QR tại rạp",
            "target_problem": "Attach rate F&B kênh Online chỉ đạt 13,63% vs Quầy 34,90% (hệ số FE -15.499 đ/vé; 2.040 review phàn nàn không đặt trước được F&B trên App)",
            "annual_rev_lift_conservative_vnd": 4060000000,
            "annual_rev_lift_base_vnd": 7310000000,
            "annual_rev_lift_optimistic_vnd": 10550000000,
            "basis": "1.047.100 vé Online năm 2025 × khoảng hụt 15.499 đ/vé = 16,23 tỷ đ/năm dư địa; thu hẹp 25%–45%–65% khoảng cách",
        },
        {
            "priority": 3,
            "action_name": "Tái thiết kế Chương trình Thứ Ba 45k thành Gói 'Vé + Mini Combo F&B' & Cắt 90% Suất >=22h Ngày thường Phim cũ",
            "target_problem": "F&B/vé Thứ Ba sụt -52,6% (24,9k -> 11,8k) làm lợi nhuận ròng 2D gần bằng 0; 18.308 suất >=22h ngày thường toàn chuỗi có 30,1% suất 0 vé",
            "annual_rev_lift_conservative_vnd": 1550000000,
            "annual_rev_lift_base_vnd": 2450000000,
            "annual_rev_lift_optimistic_vnd": 3400000000,
            "basis": "Khôi phục +4.000..+6.500..+9.000 đ F&B/vé trên ~200k vé Thứ Ba/năm (+0,8..1,3..1,8 tỷ) + dịch chuyển khách & tiết kiệm OPEX từ cắt ~8.200 suất khuya rỗng/năm (+0,75..1,15..1,60 tỷ hiệu quả ròng)",
        },
        {
            "priority": 4,
            "action_name": "Cảnh báo Sớm NLP Đánh giá Trực tuyến hàng tuần (Z-score > 3) kết hợp SLA Bảo trì Máy chiếu/3D/Âm thanh < 72h",
            "target_problem": "Sự cố máy chiếu vệt sáng/3D tối/âm thanh rè tại Galaxy Đà Nẵng (C07) kéo dài suốt 4 tháng (03–06/2025) mới được xử lý, mất 15.564 vé",
            "annual_rev_lift_conservative_vnd": 1100000000,
            "annual_rev_lift_base_vnd": 1513000000,
            "annual_rev_lift_optimistic_vnd": 2250000000,
            "basis": "Tránh thiệt hại lặp lại tương đương đợt sự cố 4 tháng tại C07 (1,513 tỷ VNĐ doanh thu mất theo Panel DiD, p = 0,0067) bằng phát hiện ngay tuần đầu",
        },
    ]

    verdicts_7_claims = [
        {
            "claim_id": 1,
            "speaker": "Trưởng nhóm Lập lịch",
            "claim_text": "Phòng lớn phải ưu tiên phim của nhà phát hành đối tác; điều đó không ảnh hưởng doanh thu vì khách sẽ chọn suất khác.",
            "verdict": "BỊ BÁC BỎ",
            "key_evidence": "66,27% suất Màn hình lớn (28.394/42.849 suất) bị khóa cho partner_title=1 với lấp đầy chỉ 2,97% (riêng 8.766 suất phim đối tác yếu chỉ bán 2,95 vé/286 ghế = 1,03%). Khi chiếu Bom tấn không pha loãng, Phòng lớn thu 3,41 triệu đ/suất (> 2D 3,00 triệu đ). Trong 3.851 suất 2D cháy vé, có tới 91,8% trùng khung giờ phòng lớn cùng rạp chiếu phim đối tác <15% lấp đầy, gây mất ròng 57.933 vé (6,113 tỷ VNĐ).",
        },
        {
            "claim_id": 2,
            "speaker": "Quản lý rạp Galaxy Trung Tâm",
            "claim_text": "Suất 22h trở đi ngày thường vẫn nên giữ, vì đó là dấu hiệu rạp phục vụ cả ngày.",
            "verdict": "BỊ BÁC BỎ",
            "key_evidence": "Tại C01, 2.388 suất >=22h ngày thường (Thứ 2–5 không lễ) chỉ bán TB 3,45 vé/suất (lấp đầy 2,62%), 24,62% suất bán 0 vé (toàn chuỗi 18.308 suất có 30,10% bán 0 vé!), tổng thu 304,7k đ/suất, biên gộp trước điện lạnh & nhân sự chỉ còn 164,7k đ/suất (dưới xa ngưỡng hòa vốn ca đêm ~350k–500k). Chỉ 9,8% suất khuya ngày thường chiếu Bom tấn tuần đầu (8,87 vé, biên gộp 414k) và suất khuya Cuối tuần/Lễ (1,98–2,57 triệu đ/suất) là đáng giữ.",
        },
        {
            "claim_id": 3,
            "speaker": "Trưởng nhóm Marketing",
            "claim_text": "Vé 45k thứ Ba là chương trình thành công nhất: số vé tăng, doanh thu tăng.",
            "verdict": "BỊ BÁC BỎ",
            "key_evidence": (
                f"Chỉ đúng vế 'số vé tăng', BỊ BÁC BỎ ở vế 'doanh thu & hiệu quả thành công nhất' trên chính các suất áp dụng đồng giá 45k: "
                f"Theo Within-ISO-Week FE DiD trên định dạng 2D (N=78.669 suất), số vé tăng +{did_2d_only['fe_iso_week_did_primary']['tickets_sold']['coef']:.2f} vé/suất (p<1e-16), "
                f"NHƯNG việc giảm giá vé -40% cộng cú sập -52,6% chi tiêu F&B/vé (24.877 -> 11.794 đ/vé) khiến F&B/suất 2D GIẢM {did_2d_only['fe_iso_week_did_primary']['fb_rev_allocated']['coef']:,.0f} đ/suất (p={did_2d_only['fe_iso_week_did_primary']['fb_rev_allocated']['p_value']:.2g}) "
                f"và tổng doanh thu/suất 2D KHÔNG tăng ({did_2d_only['fe_iso_week_did_primary']['total_rev_total']['coef']:+,.0f} đ/suất, p={did_2d_only['fe_iso_week_did_primary']['total_rev_total']['p_value']:.3f}; trên toàn bộ suất giảm giá 2D+PLF là {did_discounted_2d_plf['fe_iso_week_did_primary']['total_rev_total']['coef']:+,.0f} đ/suất). "
                f"Sau khi trừ 50% NPH + COGS F&B + OPEX biến đổi 5k/khách, lợi nhuận ròng suất 2D GIẢM {did_2d_only['fe_iso_week_did_primary']['net_contrib_opex5k']['coef']:,.0f} đ/suất (p={did_2d_only['fe_iso_week_did_primary']['net_contrib_opex5k']['p_value']:.4f}) và âm {did_2d_only['fe_iso_week_did_primary']['net_contrib_mg30k']['coef']:,.0f} đ/suất nếu NPH áp sàn MG 30k. "
                f"Tổng doanh thu gộp Thứ Ba toàn rạp ({did_all_formats['fe_iso_week_did_primary']['total_rev_total']['coef']:+,.0f} đ/suất) chỉ dương nhẹ nhờ hiệu ứng lan tỏa khách sang suất 3D nguyên giá, nhưng lợi nhuận ròng toàn rạp sau OPEX vẫn đi ngang ({did_all_formats['fe_iso_week_did_primary']['net_contrib_opex5k']['coef']:+,.0f} đ/suất, p={did_all_formats['fe_iso_week_did_primary']['net_contrib_opex5k']['p_value']:.3f})."
            ),
        },
        {
            "claim_id": 4,
            "speaker": "Trưởng nhóm Ứng dụng",
            "claim_text": "Khách đặt vé online vẫn mua bắp nước như khách mua tại quầy.",
            "verdict": "BỊ BÁC BỎ",
            "key_evidence": "Dữ liệu nối trực tiếp (2,11 triệu booking): Attach rate khách Quầy đạt 34,90% (23.189 đ/vé) gấp 2,56 lần Online 13,63% (9.041 đ/vé; Welch t & Mann-Whitney p < 1e-300, quy mô nhóm ngang nhau 1,835 vs 1,836 vé). Kiểm định độ nhạy cấp suất chiếu (đã cộng 100% đơn quầy không quét vé): hệ số FE của tỷ trọng vé Online lên tổng F&B/vé là -15.499 đ/vé (t = -95,40). Ngay cả gán cực đoan 100% của 22,24 tỷ F&B không quét vé cho Online (19.589 đ/vé) vẫn thấp hơn sàn trực tiếp của Quầy (23.189 đ/vé), do lỗi không đặt trước được F&B trên App (2.040 phàn nàn).",
        },
        {
            "claim_id": 5,
            "speaker": "Quản lý rạp Galaxy Đà Nẵng",
            "claim_text": "Đánh giá xấu năm 2025 là do vài khách khó tính, không phản ánh chất lượng rạp.",
            "verdict": "BỊ BÁC BỎ",
            "key_evidence": "Bộ phân loại NLP (Macro F1 = 0,9566) phát hiện đợt bùng phát kéo dài 4 tháng liên tiếp (03–06/2025) tại C07 với 439/1.116 đánh giá phàn nàn lỗi Kỹ thuật (39,34% vs mức nền 6,21%, Robust Z = 13,2–18,6: 3D tối 116, màn mờ 113, máy chiếu vệt sáng 109, âm thanh rè 101). Tỷ số lấp đầy C07/8 rạp đối chứng sụt -22,92% (0,968 -> 0,746; Pearson r = -0,8935, p = 4,16e-9; Welch p = 0,0067), làm mất ước tính 15.564 vé và 1,513 tỷ VNĐ doanh thu trước khi phục hồi vào tháng 07/2025.",
        },
        {
            "claim_id": 6,
            "speaker": "Trưởng nhóm Dữ liệu",
            "claim_text": "Số vé bán ra là nhu cầu thật; dự báo chỉ cần dựa vào số vé các tuần trước.",
            "verdict": "BỊ BÁC BỎ",
            "key_evidence": "Bác bỏ cả 2 vế: (1) Tại 4.081 suất bán hết 100% ghế, số vé bán bị chặn trần làm ẩn đi 57.933 vé nhu cầu thật (6,113 tỷ VNĐ; riêng các suất có cặp phòng lớn đối chứng chưa hết ghế bán TB 97,55–111,46 vé so với trần 90 ghế). (2) Trên tập Holdout Q4/2025 (27.495 suất, khóa trễ >=7 ngày), mô hình ML Ensemble giảm 57,68% sai số MAE so với Baseline tuần trước (0,03716 vs 0,08779; 5,08 vs 14,09 vé/suất) và giảm 33,17% MAE trên 6.997 suất phim mới tuần đầu không có lịch sử tuần trước.",
        },
        {
            "claim_id": 7,
            "speaker": "Giám đốc Khối",
            "claim_text": "Tôi chỉ muốn biết tuần sau nên xếp lịch thế nào để bán được nhiều hơn.",
            "verdict": "ĐƯỢC ỦNG HỘ",
            "key_evidence": "Được ủng hộ về mục tiêu & tính khả thi kinh tế: Tổ hợp Dự báo ML trước 7 ngày + Khử cắt trần Tobit + Tối ưu hóa lịch chiếu MILP (0 chồng giờ, >=25 phút dọn phòng, giữ >=30% suất đối tác) giúp tăng +22,26% doanh thu thực nghiệm (+85,49 triệu đ/tuần tại C01). Tuy nhiên, để đạt tối đa doanh thu, xếp lịch phải đi kèm 3 điều kiện bắt buộc: dữ liệu sạch + hiệu chỉnh nhu cầu bị cắt, mở khóa đặt trước F&B trên App (+7,31 tỷ/năm) và SLA bảo trì phòng chiếu (<72h).",
        },
    ]

    summary_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "q1_overview": {
            "overall_kpis": overall_kpis,
            "yoy_2024_vs_2025": yoy_df.to_dict(orient="records"),
            "by_cinema": by_cinema.to_dict(orient="records"),
            "by_screen_type": by_screen_type.to_dict(orient="records"),
            "by_time_slot": by_time_slot.to_dict(orient="records"),
            "by_day_of_week": by_dow.to_dict(orient="records"),
            "by_season": by_season.to_dict(orient="records"),
            "by_genre": by_genre.round(4).to_dict(orient="records"),
            "by_origin": by_origin.round(4).to_dict(orient="records"),
            "kruskal_wallis_and_yoy_tests": kw_tests,
            "empirical_bayes_small_sample": {
                "prior_occ": round(prior_mu, 5),
                "shrinkage_k_shows": round(k_eb, 2),
                "largest_rank_shifts_small_n_movies": small_sample_examples.round(4).to_dict(orient="records"),
                "lowest_10_screen_time_slots_by_wilson_upper": lowest_screen_slots.round(4).to_dict(orient="records"),
            },
        },
        "test1_tuesday_45k_did": {
            "all_formats": did_all_formats,
            "format_2d_only_target": did_2d_only,
            "format_2d_plus_plf_discounted": did_discounted_2d_plf,
            "format_3d_spillover": did_3d_spillover,
            "parallel_pretrend_tests": {
                "tickets_sold_pre_all": pretrend_tickets_all,
                "total_rev_pre_all": pretrend_rev_all,
                "total_rev_pre_excl_tet_feb2024": pretrend_rev_nofeb,
            },
            "mon_wed_vs_thu_cannibalization_test": cannibal_test,
        },
        "test2_big_screen_vs_partner": {
            "stratified_table": plf_strat_table.round(3).to_dict(orient="records"),
            "fe_regression_occupancy_pct": plf_reg_occ,
            "fe_regression_tickets_sold": plf_reg_tks,
            "fe_regression_total_revenue": plf_reg_rev,
            "matched_same_movie_date_slot_2d_vs_plf": matched_pairs.round(2).to_dict(orient="records"),
            "sold_out_2d_coinciding_with_empty_partner_plf": plf_misalloc_coincidence,
        },
        "test3_online_vs_counter_fb": {
            "booking_channel_table": fb_channel_summary.round(3).to_dict(orient="records"),
            "two_proportion_z_test_attach_rate": {
                "counter_attach_pct": round(100.0 * p_cnt, 3),
                "online_attach_pct": round(100.0 * p_onl, 3),
                "diff_pct_pts": round(100.0 * (p_onl - p_cnt), 3),
                "z_stat": round(float(z_prop), 2),
                "p_value": 0.0,
            },
            "sample_300k_bookings_tests": {
                "n_bookings_sampled": int(len(bk_sample)),
                "welch_t_stat_fb_per_tk": round(float(t_welch_fb), 2),
                "welch_p_value": float(p_welch_fb),
                "mann_whitney_u_stat": float(u_mw_fb),
                "mann_whitney_p_value": float(p_mw_fb),
                "cohens_d": round(cohens_d_fb, 4),
                "controlled_fe_ols_attach_rate": bk_reg_attach["is_online"],
                "controlled_fe_ols_fb_per_tk": bk_reg_fb_per_tk["is_online"],
            },
            "showtime_allocated_sensitivity": {
                "fe_weighted_slope_direct_fb_per_tk": sh_slope_direct,
                "fe_weighted_slope_unlinked_fb_per_tk": sh_slope_unlinked,
                "fe_weighted_slope_total_fb_per_tk": sh_slope_total,
                "quartiles_online_share": fb_quartiles_plot.round(2).to_dict(orient="records"),
                "extreme_bound_100pct_unlinked_to_online_vnd_per_tk": round(extreme_online_100pct_unlinked_per_tk, 2),
                "counter_direct_floor_vnd_per_tk": round(counter_direct_per_tk, 2),
            },
            "fb_by_time_slot_and_day_regime": fb_by_hour_day.round(1).to_dict(orient="records"),
        },
        "claim2_late_night_22h": {
            "c01_summary_by_day_group": late_c01_summary.to_dict(orient="records"),
            "detailed_breakdown": late_night_df.round(2).to_dict(orient="records"),
        },
        "verdicts_7_internal_claims": verdicts_7_claims,
        "q8_four_priority_actions": q8_actions,
        "exported_charts_300dpi": sorted([p.name for p in CHARTS_DIR.glob("bg5_*.png")]),
    }

    OUT_JSON_PATH.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== DIAGNOSTIC ANALYSIS COMPLETE ===")
    print(f"Saved JSON: {OUT_JSON_PATH}")
    print(f"Exported {len(summary_payload['exported_charts_300dpi'])} charts (300 DPI): {summary_payload['exported_charts_300dpi']}")
    print("\n--- TUESDAY 2D WITHIN-ISO-WEEK DID ---")
    for k, v in did_2d_only["fe_iso_week_did_primary"].items():
        print(f"  {k:20s}: coef={v['coef']:+12.2f}, SE={v['cluster_se']:9.2f}, t={v['t_stat']:+6.2f}, p={v['p_value']:.4g}")


if __name__ == "__main__":
    main()
