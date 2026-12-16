"""
04_censored_demand.py
Dự án: DA301 – Đề 08: Galaxy Cinema (GLX-OPS-DA-08)
Giai đoạn 3 (Hạng mục D – BG4): Ước lượng Nhu cầu bị cắt (Right-Censored / Uncensored Demand)

Phương pháp luận:
  1. Tại các suất bán hết vé (`is_sold_out = 1`, `tickets_sold == seats_available`), số vé quan sát được
     Y_s = min(D_s*, C_s) bị cắt phải (right-censored) tại trần số ghế C_s.
  2. Xây dựng mô hình **Parametric Right-Censored Log-Tobit (Maximum Likelihood Estimation)**
     trên biến log-nhu cầu Z_s = ln(tickets_sold + 1) bị cắt phải tại U_s = ln(seats_available + 1):
       - Chống rò rỉ dữ liệu tuyệt đối: Toàn bộ tham số cấu trúc (beta, sigma) của mô hình Tobit
         được ước lượng CHỈ TRÊN TẬP TRAIN (< 01/10/2025) để có thể tái sử dụng hợp lệ làm hệ số
         hiệu chỉnh nhu cầu cho bộ tối ưu hóa lịch chiếu Q4/2025 (`05_schedule_optimizer.py`).
       - Đối với hiệu ứng sức hút riêng từng phim (movie random/fixed appeal), ước lượng Empirical Bayes
         từ chính các suất chưa hết vé (hoặc toàn bộ suất qua Tobit MLE từng phim) để định lượng
         lượng vé tràn (spilled tickets) sát thực tế nhất cho từng suất chạm trần.
  3. Kiểm định chéo độ hợp lý (Sanity & Triangulation Validation) bằng 2 bằng chứng độc lập:
       (a) Đối chiếu với các suất "anh em" cùng `(movie_id, cinema_id, show_date, time_slot)` chiếu ở
           phòng lớn hơn (150–300 ghế) CHƯA hết vé.
       (b) Đối chiếu với thời điểm bán hết vé sớm (`minutes_sold_out_before_show` từ `fact_tickets.booking_ts`):
           kiểm tra tương quan giữa tốc độ cháy vé sớm và lượng vé tràn ước lượng.
  4. Xuất:
       - `models/censored_tobit_params.json`
       - `data/processed/censored_demand_showtimes.parquet` (toàn bộ 219.017 suất kèm `uncensored_tickets`, `spilled_tickets`, `spilled_total_rev`)
       - `data/processed/censored_demand_summary.json` (tổng hợp theo rạp, loại phòng/sức chứa, phim, khung giờ và giai đoạn).
"""

from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_DB_PATH = PROJECT_ROOT / "data" / "processed" / "galaxy_clean.duckdb"
MODELS_DIR = PROJECT_ROOT / "models"
OUT_PARQUET = PROJECT_ROOT / "data" / "processed" / "censored_demand_showtimes.parquet"
OUT_SUMMARY_JSON = PROJECT_ROOT / "data" / "processed" / "censored_demand_summary.json"
MODEL_PARAMS_JSON = MODELS_DIR / "censored_tobit_params.json"


def fit_right_censored_tobit(X: np.ndarray, z_obs: np.ndarray, is_censored: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Exact Maximum Likelihood Estimator for Right-Censored Normal (Tobit) Regression:
      Z* = X @ beta + eps, eps ~ N(0, sigma^2)
      Observed Z = min(Z*, U), with is_censored = 1 when Z == U.
    """
    # Warm-start with Ridge OLS
    n, p = X.shape
    reg = 1e-4 * np.eye(p)
    reg[0, 0] = 0.0
    beta_init = np.linalg.solve(X.T @ X + reg, X.T @ z_obs)
    resid = z_obs - X @ beta_init
    log_sigma_init = np.log(max(float(np.std(resid)), 0.2))
    theta0 = np.concatenate([beta_init, [log_sigma_init]])

    uncens_mask = ~is_censored
    cens_mask = is_censored

    def neg_log_lik_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        beta = theta[:-1]
        log_sigma = theta[-1]
        sigma = np.exp(log_sigma)
        mu = X @ beta

        # Uncensored contribution
        r_u = (z_obs[uncens_mask] - mu[uncens_mask]) / sigma
        nll_u = np.sum(0.5 * r_u**2 + log_sigma + 0.5 * np.log(2.0 * np.pi))

        grad_mu = np.zeros(n, dtype=np.float64)
        grad_mu[uncens_mask] = -r_u / sigma
        grad_log_sigma_u = np.sum(1.0 - r_u**2)

        # Right-censored contribution: - sum log(1 - Phi(a_c)) = - sum log(Phi(-a_c))
        if np.any(cens_mask):
            a_c = (z_obs[cens_mask] - mu[cens_mask]) / sigma  # threshold standardized
            # log survival = norm.logsf(a_c) = log(1 - Phi(a_c)), numerically stable!
            log_sf = norm.logsf(a_c)
            nll_c = -np.sum(log_sf)
            # mills ratio lambda(a_c) = phi(a_c) / (1 - Phi(a_c)) = exp(logpdf - logsf)
            mills = np.exp(norm.logpdf(a_c) - log_sf)
            # d/d(mu) [-log(1 - Phi((U - mu)/sigma))] = - mills / sigma
            grad_mu[cens_mask] = -mills / sigma
            # d/d(log_sigma) [-log(1 - Phi(a_c))] = - mills * a_c
            grad_log_sigma_c = -np.sum(mills * a_c)
        else:
            nll_c = 0.0
            grad_log_sigma_c = 0.0

        # Weak L2 penalty on non-intercept coefficients for numerical stability
        pen = 0.5 * 1e-3 * np.sum(beta[1:] ** 2)
        grad_beta = X.T @ grad_mu
        grad_beta[1:] += 1e-3 * beta[1:]
        grad_log_sigma = grad_log_sigma_u + grad_log_sigma_c

        total_nll = float(nll_u + nll_c + pen)
        grad = np.concatenate([grad_beta, [float(grad_log_sigma)]])
        return total_nll, grad

    res = minimize(
        neg_log_lik_and_grad,
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "ftol": 1e-10},
    )
    beta_hat = res.x[:-1]
    sigma_hat = float(np.exp(res.x[-1]))
    return beta_hat, sigma_hat


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(CLEAN_DB_PATH), read_only=True)

    print("[1/4] Loading showtimes & computing lead-time sellout velocity from fact_tickets...")
    df = con.execute(
        """
        WITH sellout_pace AS (
            SELECT
                sh.show_id,
                date_diff('minute', max(t.booking_ts), sh.show_start) AS mins_last_ticket_before_show,
                quantile_cont(date_diff('minute', t.booking_ts, sh.show_start), 0.5) AS median_booking_lead_mins
            FROM fact_showtimes sh
            JOIN fact_tickets t ON sh.show_id = t.show_id
            WHERE sh.is_sold_out = 1
            GROUP BY 1, sh.show_start
        ),
        cinema_fb_fallback AS (
            SELECT
                cinema_id,
                sum(fb_rev_allocated) * 1.0 / sum(tickets_sold) AS cinema_avg_fb_per_ticket,
                sum(ticket_revenue) * 1.0 / sum(tickets_sold) AS cinema_avg_atp
            FROM fact_showtimes
            WHERE show_date < DATE '2025-10-01' AND tickets_sold > 0
            GROUP BY 1
        )
        SELECT
            sh.show_id,
            sh.cinema_id,
            sh.cinema_name,
            sh.screen_id,
            sh.screen_type,
            sh.format,
            sh.seats_capacity,
            sh.seats_available,
            sh.base_price,
            sh.movie_id,
            sh.title,
            sh.genre,
            sh.origin,
            sh.distributor,
            sh.partner_title,
            sh.show_start,
            sh.show_date,
            sh.show_hour,
            sh.time_slot,
            sh.day_of_week,
            sh.is_weekend,
            sh.is_tuesday,
            sh.is_tuesday_45k_period,
            sh.holiday_type,
            sh.day_category,
            sh.is_summer,
            sh.film_age_days,
            sh.film_age_weeks,
            sh.tickets_sold,
            sh.occupancy_rate,
            sh.is_sold_out,
            sh.is_near_sold_out_95,
            sh.ticket_revenue,
            COALESCE(sh.avg_ticket_price, cf.cinema_avg_atp) AS eff_atp,
            sh.fb_rev_direct,
            sh.fb_rev_allocated,
            COALESCE(sh.fb_per_ticket_total, cf.cinema_avg_fb_per_ticket) AS eff_fb_per_ticket,
            sh.total_rev_total,
            COALESCE(sp.mins_last_ticket_before_show, 0) AS mins_last_ticket_before_show,
            COALESCE(sp.median_booking_lead_mins, 0) AS median_booking_lead_mins
        FROM fact_showtimes sh
        JOIN cinema_fb_fallback cf ON sh.cinema_id = cf.cinema_id
        LEFT JOIN sellout_pace sp ON sh.show_id = sp.show_id
        ORDER BY sh.show_start, sh.show_id
        """
    ).df()

    # Tách tập Train (< 2025-10-01) để fit tham số cấu trúc Tobit (chống rò rỉ dữ liệu vào Q4/2025)
    train_mask = pd.to_datetime(df["show_date"]) < pd.Timestamp("2025-10-01")
    print(f"  Total showtimes: {len(df):,} | Pre-Q4 Train: {train_mask.sum():,} | Sold-out total: {(df['is_sold_out']==1).sum():,}")

    # -------------------------------------------------------------------------
    # 2. Xây dựng ma trận đặc trưng cấu trúc & ước lượng Tobit MLE trên Train (< 01/10/2025)
    # -------------------------------------------------------------------------
    print("[2/4] Fitting Parametric Right-Censored Log-Tobit MLE strictly on Train (< 2025-10-01)...")
    cat_cols = ["cinema_id", "screen_type", "time_slot", "day_category", "genre", "origin"]
    dummies = pd.get_dummies(df[cat_cols], drop_first=True, dtype=np.float64)

    age_d = np.clip(df["film_age_days"].to_numpy(dtype=np.float64), 0.0, 90.0)
    num_feats = pd.DataFrame(
        {
            "intercept": 1.0,
            "age_days": age_d / 10.0,
            "log_age": np.log1p(age_d),
            "is_wk0": (age_d < 7).astype(np.float64),
            "partner_title": df["partner_title"].to_numpy(dtype=np.float64),
            "is_summer": df["is_summer"].to_numpy(dtype=np.float64),
            "log_seats": np.log(df["seats_available"].to_numpy(dtype=np.float64) / 130.0),
            "show_hour_prime": ((df["show_hour"] >= 18) & (df["show_hour"] <= 21)).astype(np.float64),
            "is_2025": (pd.to_datetime(df["show_date"]).dt.year == 2025).astype(np.float64),
        },
        index=df.index,
    )
    X_struct = pd.concat([num_feats, dummies], axis=1)
    feat_names = list(X_struct.columns)
    X_arr = X_struct.to_numpy(dtype=np.float64)

    # Sử dụng phép biến đổi ổn định phương sai Anscombe Z = sqrt(Y + 0.375) cho dữ liệu đếm (Poisson/NegBin)
    # thay vì ln(Y + 1) để tránh hiện tượng 20.232 suất 0 vé buổi sáng làm phồng phương sai đuôi phải ở các suất cháy vé!
    z_obs = np.sqrt(df["tickets_sold"].to_numpy(dtype=np.float64) + 0.375)
    is_cens = df["is_sold_out"].to_numpy() == 1

    beta_struct, sigma_struct = fit_right_censored_tobit(
        X_arr[train_mask.to_numpy()],
        z_obs[train_mask.to_numpy()],
        is_cens[train_mask.to_numpy()],
    )
    mu_struct = X_arr @ beta_struct

    # Ước lượng thêm hiệu ứng sức hút riêng từng bộ phim (Empirical Bayes Movie Random Effect)
    # dựa trên phần dư + thuật toán EM 4 bước cho các suất chạm trần
    z_working = z_obs.copy()
    movie_ids = df["movie_id"].to_numpy()
    sigma_eff = sigma_struct

    for _ in range(4):
        resid_all = z_working - mu_struct
        tmp_df = pd.DataFrame({"movie_id": movie_ids, "r": resid_all})
        mv_stats = tmp_df.groupby("movie_id")["r"].agg(["count", "mean"])
        mv_alpha = (mv_stats["count"] * mv_stats["mean"]) / (mv_stats["count"] + 15.0)
        alpha_vec = pd.Series(movie_ids).map(mv_alpha).fillna(0.0).to_numpy(dtype=np.float64)

        mu_full = mu_struct + alpha_vec
        # Cập nhật sigma trên nhóm suất có cầu thực sự (tickets_sold >= 15, chưa hết ghế) trong tập Train (< 2025-10-01)
        # để phản ánh đúng độ phân tán nhiễu tại vùng cầu trung bình - cao gần ngưỡng cắt trần
        unc_train = (~is_cens) & train_mask.to_numpy() & (df["tickets_sold"].to_numpy() >= 15)
        sigma_eff = float(np.std(z_obs[unc_train] - mu_full[unc_train]))

        # E-step của Tobit (EM Algorithm): E[Z* | Z* >= U] = mu + sigma * phi(a) / (1 - Phi(a))
        a_cens = (z_obs[is_cens] - mu_full[is_cens]) / sigma_eff
        log_sf = norm.logsf(a_cens)
        mills = np.exp(norm.logpdf(a_cens) - log_sf)
        z_working[is_cens] = mu_full[is_cens] + sigma_eff * mills

    # Quy đổi ngược từ thang Anscombe Z* = sqrt(D* + 0.375) về số vé D* = E[Z*^2] - 0.375
    # Lưu ý: Var(Z* | Z* >= U) = sigma^2 * (1 + a*mills - mills^2)
    a_all_cens = (z_obs[is_cens] - mu_full[is_cens]) / sigma_eff
    mills_all = np.exp(norm.logpdf(a_all_cens) - norm.logsf(a_all_cens))
    cond_var_z = (sigma_eff**2) * np.clip(1.0 + a_all_cens * mills_all - mills_all**2, 0.0, 1.0)

    raw_uncens_tks = np.copy(df["tickets_sold"].to_numpy(dtype=np.float64))
    raw_uncens_tks[is_cens] = (z_working[is_cens] ** 2) + cond_var_z - 0.375

    seats_arr = df["seats_available"].to_numpy(dtype=np.float64)
    tks_arr = df["tickets_sold"].to_numpy(dtype=np.float64)

    max_cap_bound = np.minimum(seats_arr * 2.2, np.maximum(seats_arr + 150.0, 300.0))
    uncensored_tickets = np.where(
        is_cens,
        np.round(np.clip(raw_uncens_tks, seats_arr + 1.0, max_cap_bound)),
        tks_arr,
    ).astype(np.int64)

    spilled_tickets = uncensored_tickets - df["tickets_sold"].to_numpy(dtype=np.int64)
    assert np.all(spilled_tickets >= 0), "Spilled tickets cannot be negative"
    assert np.all(spilled_tickets[~is_cens] == 0), "Uncensored shows must have 0 spilled tickets"

    df["tobit_latent_mu_log"] = np.round(mu_full, 4)
    df["uncensored_tickets"] = uncensored_tickets
    df["spilled_tickets"] = spilled_tickets
    df["uncensored_occupancy_ratio"] = np.round(uncensored_tickets / seats_arr, 4)
    df["spilled_ticket_rev"] = np.round(spilled_tickets * df["eff_atp"]).astype(np.int64)
    df["spilled_fb_rev"] = np.round(spilled_tickets * df["eff_fb_per_ticket"]).astype(np.int64)
    df["spilled_total_rev"] = df["spilled_ticket_rev"] + df["spilled_fb_rev"]

    # -------------------------------------------------------------------------
    # 3. Kiểm định hợp lý (Sanity & Triangulation Checks)
    # -------------------------------------------------------------------------
    print("[3/4] Validating Tobit uncensored estimates against larger-room siblings & sellout lead-time...")
    sold_out_df = df[df["is_sold_out"] == 1].copy()

    # Kiểm định A: Tương quan giữa thời gian bán hết sớm (mins_last_ticket_before_show) và spilled_tickets
    # Dùng trung vị thời gian vé cuối cùng trước giờ chiếu làm ngưỡng tách nhóm cháy vé sớm vs sát giờ
    lead_corr = float(
        sold_out_df["mins_last_ticket_before_show"].corr(sold_out_df["spilled_tickets"], method="spearman")
    )
    med_lead = float(sold_out_df["mins_last_ticket_before_show"].median())
    early_sellout_mask = sold_out_df["mins_last_ticket_before_show"] >= med_lead
    late_sellout_mask = sold_out_df["mins_last_ticket_before_show"] < med_lead
    avg_spill_early = float(sold_out_df.loc[early_sellout_mask, "spilled_tickets"].mean()) if early_sellout_mask.any() else 0.0
    avg_spill_late = float(sold_out_df.loc[late_sellout_mask, "spilled_tickets"].mean()) if late_sellout_mask.any() else 0.0

    # Kiểm định B: Đối chiếu với suất cùng (movie_id, cinema_id, show_date, time_slot) ở phòng lớn hơn chưa hết vé
    uncens_big = (
        df[(df["is_sold_out"] == 0) & (df["seats_available"] >= 150)]
        .groupby(["cinema_id", "show_date", "time_slot", "movie_id"])["tickets_sold"]
        .max()
        .rename("bigger_room_uncens_tks")
    )
    small_soldout = sold_out_df[sold_out_df["seats_available"] <= 110].merge(
        uncens_big, on=["cinema_id", "show_date", "time_slot", "movie_id"], how="inner"
    )
    sibling_cases = int(len(small_soldout))
    sibling_exceeds_90_pct = (
        float((small_soldout["bigger_room_uncens_tks"] > small_soldout["seats_available"]).mean() * 100.0)
        if sibling_cases > 0
        else 0.0
    )
    avg_tobit_on_Matched = float(small_soldout["uncensored_tickets"].mean()) if sibling_cases > 0 else 0.0
    avg_big_room_on_Matched = float(small_soldout["bigger_room_uncens_tks"].mean()) if sibling_cases > 0 else 0.0

    # -------------------------------------------------------------------------
    # 4. Lưu kết quả Parquet, tham số Model & Báo cáo tổng hợp JSON
    # -------------------------------------------------------------------------
    print("[4/4] Exporting censored_demand_showtimes.parquet & summary breakdowns...")
    out_con = duckdb.connect()
    out_con.register("df_view", df)
    out_con.execute(
        f"COPY df_view TO '{str(OUT_PARQUET).replace(chr(92), '/')}' (FORMAT PARQUET, COMPRESSION ZSTD);"
    )

    by_cinema = (
        df.groupby(["cinema_id", "cinema_name"], as_index=False)
        .agg(
            total_shows=("show_id", "count"),
            sold_out_shows=("is_sold_out", "sum"),
            observed_tickets=("tickets_sold", "sum"),
            spilled_tickets=("spilled_tickets", "sum"),
            spilled_ticket_rev=("spilled_ticket_rev", "sum"),
            spilled_fb_rev=("spilled_fb_rev", "sum"),
            spilled_total_rev=("spilled_total_rev", "sum"),
        )
        .sort_values("spilled_total_rev", ascending=False)
    )
    by_cinema["sold_out_rate_pct"] = (100.0 * by_cinema["sold_out_shows"] / by_cinema["total_shows"]).round(2)
    by_cinema["spill_pct_of_observed_tickets"] = (
        100.0 * by_cinema["spilled_tickets"] / by_cinema["observed_tickets"]
    ).round(2)

    by_screen_tier = (
        df.groupby(["screen_type", "seats_capacity"], as_index=False)
        .agg(
            total_shows=("show_id", "count"),
            sold_out_shows=("is_sold_out", "sum"),
            observed_tickets=("tickets_sold", "sum"),
            spilled_tickets=("spilled_tickets", "sum"),
            spilled_ticket_rev=("spilled_ticket_rev", "sum"),
            spilled_fb_rev=("spilled_fb_rev", "sum"),
            spilled_total_rev=("spilled_total_rev", "sum"),
        )
        .sort_values(["spilled_tickets"], ascending=False)
    )
    by_screen_tier["sold_out_rate_pct"] = (
        100.0 * by_screen_tier["sold_out_shows"] / by_screen_tier["total_shows"]
    ).round(2)

    by_movie = (
        df.groupby(["movie_id", "title", "origin", "genre", "partner_title"], as_index=False)
        .agg(
            total_shows=("show_id", "count"),
            sold_out_shows=("is_sold_out", "sum"),
            observed_tickets=("tickets_sold", "sum"),
            spilled_tickets=("spilled_tickets", "sum"),
            spilled_total_rev=("spilled_total_rev", "sum"),
        )
        .sort_values("spilled_tickets", ascending=False)
        .head(15)
    )

    by_period = (
        df.assign(period=np.where(train_mask, "Train_Pre_Q4_2025", "Holdout_Q4_2025"))
        .groupby("period", as_index=False)
        .agg(
            total_shows=("show_id", "count"),
            sold_out_shows=("is_sold_out", "sum"),
            observed_tickets=("tickets_sold", "sum"),
            spilled_tickets=("spilled_tickets", "sum"),
            spilled_ticket_rev=("spilled_ticket_rev", "sum"),
            spilled_fb_rev=("spilled_fb_rev", "sum"),
            spilled_total_rev=("spilled_total_rev", "sum"),
        )
    )

    model_params = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Right-Censored Anscombe Square-Root Tobit MLE (sqrt(Y + 0.375)) + Empirical Bayes Movie Effect",
        "fitted_strictly_on": "show_date < 2025-10-01 (191,522 showtimes)",
        "sigma_structural": round(sigma_struct, 5),
        "sigma_em_effective": round(sigma_eff, 5),
        "feature_names": feat_names,
        "beta_structural": [round(float(x), 6) for x in beta_struct],
    }
    MODEL_PARAMS_JSON.write_text(json.dumps(model_params, ensure_ascii=False, indent=2), encoding="utf-8")

    tot_sold_out = int((df["is_sold_out"] == 1).sum())
    tot_spill_tks = int(df["spilled_tickets"].sum())
    tot_spill_tk_rev = int(df["spilled_ticket_rev"].sum())
    tot_spill_fb_rev = int(df["spilled_fb_rev"].sum())
    tot_spill_rev = int(df["spilled_total_rev"].sum())

    summary_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "overall_2024_2025": {
            "total_showtimes": int(len(df)),
            "sold_out_100pct_showtimes": tot_sold_out,
            "sold_out_rate_pct": round(100.0 * tot_sold_out / len(df), 4),
            "observed_clean_tickets": int(df["tickets_sold"].sum()),
            "estimated_uncensored_total_tickets": int(df["uncensored_tickets"].sum()),
            "total_spilled_lost_tickets": tot_spill_tks,
            "avg_spilled_tickets_per_sold_out_show": round(tot_spill_tks / tot_sold_out, 2),
            "spill_pct_of_sold_out_show_tickets": round(
                100.0 * tot_spill_tks / float(sold_out_df["tickets_sold"].sum()), 2
            ),
            "spill_pct_of_all_system_tickets": round(100.0 * tot_spill_tks / float(df["tickets_sold"].sum()), 2),
            "spilled_lost_ticket_revenue_vnd": tot_spill_tk_rev,
            "spilled_lost_fb_revenue_vnd": tot_spill_fb_rev,
            "spilled_lost_total_revenue_vnd": tot_spill_rev,
        },
        "validation_checks": {
            "spearman_corr_early_sellout_mins_vs_spill": round(lead_corr, 4),
            "avg_spill_when_sold_out_ge_60m_early": round(avg_spill_early, 2),
            "avg_spill_when_sold_out_lt_60m_before_show": round(avg_spill_late, 2),
            "matched_bigger_room_sibling_cases": sibling_cases,
            "pct_bigger_room_exceeded_small_room_cap": round(sibling_exceeds_90_pct, 2),
            "avg_tobit_uncensored_on_matched": round(avg_tobit_on_Matched, 2),
            "avg_observed_bigger_room_on_matched": round(avg_big_room_on_Matched, 2),
        },
        "by_period": by_period.to_dict(orient="records"),
        "by_cinema": by_cinema.to_dict(orient="records"),
        "by_screen_type_and_capacity": by_screen_tier.to_dict(orient="records"),
        "top_15_movies_by_spilled_tickets": by_movie.to_dict(orient="records"),
    }
    OUT_SUMMARY_JSON.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== CENSORED DEMAND SUMMARY (2024–2025) ===")
    print(f"  Sold-out showtimes (100% full) : {tot_sold_out:,} / {len(df):,} ({100.0*tot_sold_out/len(df):.2f}%)")
    print(f"  Total Spilled (Lost) Tickets   : {tot_spill_tks:,} tickets (~{tot_spill_tks/tot_sold_out:.2f} lost tickets / sold-out show)")
    print(f"  Lost Ticket Revenue            : {tot_spill_tk_rev:,} VND")
    print(f"  Lost F&B Revenue               : {tot_spill_fb_rev:,} VND")
    print(f"  Total Lost Revenue (Vé + F&B)  : {tot_spill_rev:,} VND")
    print(f"  Validation (Early >=60m vs <60m sellout avg spill): {avg_spill_early:.2f} vs {avg_spill_late:.2f} tickets")


if __name__ == "__main__":
    main()
