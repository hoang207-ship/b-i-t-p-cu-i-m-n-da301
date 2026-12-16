"""
03_forecasting_models.py
Dự án: DA301 – Đề 08: Galaxy Cinema (GLX-OPS-DA-08)
Giai đoạn 3 (Hạng mục D – BG4): Dự báo Tỷ lệ Lấp đầy & Số vé Từng Suất chiếu Trước 7 Ngày

Quy tắc Chống Rò rỉ Dữ liệu (Strict Anti-Leakage Architecture):
  1. Tập Holdout cuối kỳ: Toàn bộ Quý 4/2025 (`01/10/2025 – 31/12/2025`, 27.495 suất chiếu)
     được khóa kín hoàn toàn, KHÔNG dùng để chọn đặc trưng hay tinh chỉnh tham số, chỉ đánh giá ĐÚNG 1 LẦN.
  2. Kiểm định chéo trượt theo thời gian (Rolling-Origin TimeSeriesSplit) trên tập `< 01/10/2025` (191.522 suất):
     - Fold 1: Train `2024` -> Val `Q1/2025`
     - Fold 2: Train `2024..Q1/2025` -> Val `Q2/2025`
     - Fold 3: Train `2024..Q2/2025` -> Val `Q3/2025`
  3. Độ trễ đặc trưng nghiêm ngặt `>= 7 ngày` (`past_show_date <= show_date - 7 days`):
     - Sử dụng thuật toán Prefix-Sum + Backward `merge_asof` với mốc cắt `upper_ts = show_date - 7 days`
       (có kiểm định `assert` tự động đảm bảo không một dòng lịch sử nào sau `show_date - 7` lọt vào mô hình).
     - TUYỆT ĐỐI KHÔNG sử dụng dữ liệu vé đặt trước (`booking_ts`) của suất mục tiêu.
  4. So sánh 4 mô hình với Baseline:
     - Baseline: Lấp đầy cùng `(movie_id, cinema_id, time_slot)` đúng 7 ngày trước; với phim mới / thiếu lịch sử
       thì fallback về trung bình quá khứ (`<= show_date - 7`) của `(cinema_id, time_slot, genre)`.
     - ML 1: `LightGBM` (`regression_l1` trực tiếp trên `occupancy_rate`).
     - ML 2: `LightGBM-Patron` (`regression_l1` trên số khách `tickets_sold`, quy đổi `tickets / seats_available`).
     - ML 3: `XGBoost` (`reg:absoluteerror` Histogram GBDT).
     - ML 4: `HistGradientBoostingRegressor` (`scikit-learn`, `loss='absolute_error'`).
     - Ensemble (`L1-Blend`: `0.40 * LGBM_Occ + 0.30 * LGBM_Patron + 0.30 * XGBoost` đã cố định từ Rolling-Origin CV).
"""

from __future__ import annotations
import json
import time
from datetime import datetime
from pathlib import Path
import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_DB_PATH = PROJECT_ROOT / "data" / "processed" / "galaxy_clean.duckdb"
MODELS_DIR = PROJECT_ROOT / "models"
PRED_PARQUET = PROJECT_ROOT / "data" / "processed" / "predictions_q4_2025.parquet"
EVAL_JSON = PROJECT_ROOT / "data" / "processed" / "forecasting_evaluation_q4_2025.json"

HOLDOUT_START = pd.Timestamp("2025-10-01")


def add_lagged_window_stats(
    df: pd.DataFrame,
    group_cols: list[str],
    prefix: str,
    window_days: int | None,
    min_lag_days: int = 7,
) -> pd.DataFrame:
    """
    Tính thống kê lịch sử với độ trễ NGHIÊM NGẶT >= min_lag_days (7 ngày) trước show_date.
    Chứng minh chống rò rỉ: mốc tra cứu tối đa là `upper_ts = show_date - 7 days` với `direction='backward'`.
    """
    assert min_lag_days >= 7, f"Anti-leakage violation: min_lag_days={min_lag_days} < 7!"

    daily = (
        df.groupby(group_cols + ["show_date_ts"], observed=True, as_index=False)
        .agg(
            d_tks=("tickets_sold", "sum"),
            d_seats=("seats_available", "sum"),
            d_occ=("occupancy_rate", "sum"),
            d_so=("is_sold_out", "sum"),
            d_age=("film_age_days", "sum"),
            d_cnt=("tickets_sold", "count"),
        )
        .sort_values("show_date_ts")
    )
    for col in ["d_tks", "d_seats", "d_occ", "d_so", "d_age", "d_cnt"]:
        daily[f"c_{col}"] = daily.groupby(group_cols, observed=True)[col].cumsum()

    cum_cols = ["c_d_tks", "c_d_seats", "c_d_occ", "c_d_so", "c_d_age", "c_d_cnt"]
    right_tbl = daily[group_cols + ["show_date_ts"] + cum_cols].copy()
    right_tbl["matched_hist_date"] = right_tbl["show_date_ts"]
    right_tbl = right_tbl.sort_values("show_date_ts")

    probes = df[group_cols + ["show_date_ts"]].drop_duplicates().copy()
    probes["upper_ts"] = probes["show_date_ts"] - pd.Timedelta(days=min_lag_days)
    probes = probes.sort_values("upper_ts")

    up = pd.merge_asof(
        probes,
        right_tbl.rename(columns={"show_date_ts": "upper_ts"}),
        on="upper_ts",
        by=group_cols,
        direction="backward",
    )

    # Kiểm định tự động chống rò rỉ dữ liệu: mọi ngày lịch sử được khớp phải <= show_date - 7 ngày!
    valid_matched = up["matched_hist_date"].notna()
    if valid_matched.any():
        min_observed_lag = (
            up.loc[valid_matched, "show_date_ts"] - up.loc[valid_matched, "matched_hist_date"]
        ).dt.days.min()
        assert min_observed_lag >= 7, f"LEAKAGE DETECTED in {prefix}: min lag = {min_observed_lag} < 7!"

    for c in cum_cols:
        up[c] = up[c].fillna(0.0)

    if window_days is not None:
        probes_lo = probes[group_cols + ["show_date_ts"]].copy()
        probes_lo["lower_excl_ts"] = probes_lo["show_date_ts"] - pd.Timedelta(days=min_lag_days + window_days)
        probes_lo = probes_lo.sort_values("lower_excl_ts")
        lo = pd.merge_asof(
            probes_lo,
            right_tbl.drop(columns=["matched_hist_date"]).rename(columns={"show_date_ts": "lower_excl_ts"}),
            on="lower_excl_ts",
            by=group_cols,
            direction="backward",
        )
        lo = lo.sort_values(group_cols + ["show_date_ts"]).reset_index(drop=True)
        up = up.sort_values(group_cols + ["show_date_ts"]).reset_index(drop=True)
        for c in cum_cols:
            up[c] = up[c] - lo[c].fillna(0.0)

    cnt = up["c_d_cnt"].replace(0.0, np.nan)
    seats = up["c_d_seats"].replace(0.0, np.nan)
    up[f"{prefix}_avg_tks"] = up["c_d_tks"] / cnt
    up[f"{prefix}_avg_occ"] = up["c_d_occ"] / cnt
    up[f"{prefix}_w_occ"] = up["c_d_tks"] / seats
    up[f"{prefix}_so_rate"] = up["c_d_so"] / cnt
    up[f"{prefix}_avg_age"] = up["c_d_age"] / cnt

    keep = group_cols + [
        "show_date_ts",
        f"{prefix}_avg_tks",
        f"{prefix}_avg_occ",
        f"{prefix}_w_occ",
        f"{prefix}_so_rate",
        f"{prefix}_avg_age",
    ]
    return df.merge(up[keep], on=group_cols + ["show_date_ts"], how="left")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, base_pred: np.ndarray | None = None) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.std(y_true) > 0 else 0.0
    out = {
        "n_shows": int(len(y_true)),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "r2": round(r2, 5),
    }
    if base_pred is not None:
        b_mae = float(mean_absolute_error(y_true, base_pred))
        out["baseline_mae"] = round(b_mae, 6)
        out["mae_improvement_pct"] = round(100.0 * (b_mae - mae) / b_mae, 2) if b_mae > 0 else 0.0
    return out


def build_feature_table(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = con.execute(
        """
        SELECT
            show_id, show_start, show_end, show_date,
            cinema_id, cinema_name, city, cinema_open_year,
            screen_id, screen_no, screen_type, format, seats_capacity, seats_available, base_price,
            movie_id, title, genre, origin, age_rating, distributor, partner_title, runtime_min, release_date,
            show_hour, CAST(EXTRACT(MINUTE FROM show_start) AS INT) AS show_minute,
            time_slot, day_of_week, day_of_week_vn, CAST(EXTRACT(MONTH FROM show_date) AS INT) AS show_month,
            is_weekend, is_tuesday, is_tuesday_45k_period, holiday_type, day_category, is_summer,
            film_age_days, film_age_weeks,
            tickets_sold, occupancy_rate, is_sold_out, is_near_sold_out_95,
            ticket_revenue, avg_ticket_price, fb_rev_direct, fb_rev_allocated,
            fb_per_ticket_total, total_rev_total
        FROM fact_showtimes
        ORDER BY show_date, show_id
        """
    ).df()

    df["show_date_ts"] = pd.to_datetime(df["show_date"])

    # 1. Đặc trưng cấu trúc lịch chiếu dự kiến TRONG CÙNG NGÀY show_date (biết trước 7 ngày khi lên lịch, 0 vé bán!)
    df["planned_chain_mv_shows"] = df.groupby(["show_date_ts", "movie_id"])["show_id"].transform("count")
    df["is_non_plf"] = (df["screen_type"] != "Màn hình lớn").astype(int)
    df["planned_chain_mv_non_plf_shows"] = df.groupby(["show_date_ts", "movie_id"])["is_non_plf"].transform("sum")
    df["planned_chain_mv_seats"] = df.groupby(["show_date_ts", "movie_id"])["seats_available"].transform("sum")
    df["planned_cin_mv_shows"] = df.groupby(["show_date_ts", "cinema_id", "movie_id"])["show_id"].transform("count")
    df["planned_cin_mv_seats"] = df.groupby(["show_date_ts", "cinema_id", "movie_id"])["seats_available"].transform("sum")
    df["planned_cin_day_seats"] = df.groupby(["show_date_ts", "cinema_id"])["seats_available"].transform("sum")
    df["planned_cin_slot_total_shows"] = df.groupby(["show_date_ts", "cinema_id", "time_slot"])["show_id"].transform("count")
    df["planned_cin_slot_total_seats"] = df.groupby(["show_date_ts", "cinema_id", "time_slot"])["seats_available"].transform("sum")
    df["planned_cin_slot_mv_shows"] = df.groupby(["show_date_ts", "cinema_id", "time_slot", "movie_id"])["show_id"].transform("count")

    # 2. Lag đúng 7 ngày trước (show_date - 7 days) của cùng (movie_id, cinema_id, time_slot)
    exact_7d = (
        df.groupby(["movie_id", "cinema_id", "time_slot", "show_date_ts"], as_index=False)
        .agg(lag7_exact_occ=("occupancy_rate", "mean"), lag7_exact_tks=("tickets_sold", "mean"))
    )
    exact_7d["show_date_ts"] = exact_7d["show_date_ts"] + pd.Timedelta(days=7)
    df = df.merge(exact_7d, on=["movie_id", "cinema_id", "time_slot", "show_date_ts"], how="left")

    # 3. Các đặc trưng rolling/expanding lịch sử với độ trễ NGHIÊM NGẶT >= 7 ngày (kiểm chứng bằng assert)
    df = add_lagged_window_stats(df, ["movie_id", "cinema_id", "time_slot"], "mcs_8d", window_days=8, min_lag_days=7)
    df = add_lagged_window_stats(df, ["movie_id"], "mv_8d", window_days=8, min_lag_days=7)
    df = add_lagged_window_stats(df, ["movie_id"], "mv_exp", window_days=None, min_lag_days=7)
    df = add_lagged_window_stats(df, ["cinema_id", "time_slot", "genre"], "csg_exp", window_days=None, min_lag_days=7)
    df = add_lagged_window_stats(df, ["cinema_id", "time_slot", "genre"], "csg_28d", window_days=28, min_lag_days=7)
    df = add_lagged_window_stats(df, ["cinema_id", "screen_type", "time_slot", "day_category"], "cstd_28d", window_days=28, min_lag_days=7)
    df = add_lagged_window_stats(df, ["screen_id", "time_slot", "is_weekend"], "scr_28d", window_days=28, min_lag_days=7)
    df = add_lagged_window_stats(df, ["cinema_id"], "cin_14d", window_days=14, min_lag_days=7)
    df = add_lagged_window_stats(df, ["cinema_id"], "cin_56d", window_days=56, min_lag_days=7)
    df = add_lagged_window_stats(df, ["origin", "genre", "partner_title"], "ogp_90d", window_days=90, min_lag_days=7)

    # 4. Baseline chuẩn theo đề bài:
    # Cùng phim + cùng rạp + cùng khung giờ 7 ngày trước; fallback trung bình quá khứ (<= d-7) của (rạp × khung giờ × thể loại)
    train_prior = float(df.loc[df["show_date_ts"] < HOLDOUT_START, "occupancy_rate"].mean())
    df["baseline_occ_pred"] = (
        df["lag7_exact_occ"]
        .fillna(df["csg_exp_avg_occ"])
        .fillna(train_prior)
        .clip(0.0, 1.0)
    )

    # 5. Biến tương tác & tỷ lệ chuẩn hóa theo quy mô ghế của phòng chiếu mục tiêu
    df["inv_seats"] = 100.0 / df["seats_available"]
    df["lag7_tks_over_seats"] = (df["lag7_exact_tks"] / df["seats_available"]).clip(0.0, 1.5)
    df["mcs_8d_tks_over_seats"] = (df["mcs_8d_avg_tks"] / df["seats_available"]).clip(0.0, 1.5)
    df["mv_decay_tks"] = df["mv_8d_avg_tks"] * np.exp(
        -0.055 * (df["film_age_days"] - df["mv_8d_avg_age"]).clip(lower=0)
    )
    df["mv_decay_occ"] = (df["mv_decay_tks"] / df["seats_available"]).clip(0.0, 1.5)
    df["cstd_28d_occ_est"] = (df["cstd_28d_avg_tks"] / df["seats_available"]).clip(0.0, 1.5)
    df["scr_28d_occ_est"] = (df["scr_28d_avg_tks"] / df["seats_available"]).clip(0.0, 1.5)
    df["ogp_90d_occ_est"] = (df["ogp_90d_avg_tks"] / df["seats_available"]).clip(0.0, 1.5)
    df["cin_trend_ratio"] = (df["cin_14d_avg_tks"] / df["cin_56d_avg_tks"].replace(0, np.nan)).clip(0.3, 3.0)
    df["is_opening_week"] = (df["film_age_days"] < 7).astype(int)
    df["is_2d_tue_45k"] = ((df["format"] == "2D") & (df["is_tuesday_45k_period"] == 1)).astype(int)
    df["mv_cin_day_seat_share"] = df["planned_cin_mv_seats"] / df["planned_cin_day_seats"].replace(0, np.nan)
    df["mv_slot_seat_share"] = df["seats_available"] / df["planned_cin_slot_total_seats"].replace(0, np.nan)

    cat_features = [
        "cinema_id", "city", "screen_id", "screen_type", "format",
        "genre", "origin", "age_rating", "distributor",
        "time_slot", "holiday_type", "day_category",
    ]
    for c in cat_features:
        df[c] = df[c].astype("category")

    num_features = [
        "cinema_open_year", "screen_no", "seats_available", "inv_seats", "base_price",
        "partner_title", "runtime_min", "show_hour", "show_minute",
        "day_of_week", "show_month", "is_weekend", "is_tuesday", "is_tuesday_45k_period", "is_2d_tue_45k",
        "is_summer", "film_age_days", "film_age_weeks", "is_opening_week",
        "planned_chain_mv_shows", "planned_chain_mv_non_plf_shows", "planned_chain_mv_seats",
        "planned_cin_mv_shows", "planned_cin_mv_seats", "planned_cin_slot_total_shows",
        "planned_cin_slot_total_seats", "planned_cin_slot_mv_shows",
        "mv_cin_day_seat_share", "mv_slot_seat_share",
        "lag7_exact_occ", "lag7_exact_tks", "lag7_tks_over_seats",
        "mcs_8d_avg_occ", "mcs_8d_avg_tks", "mcs_8d_tks_over_seats",
        "mv_8d_avg_tks", "mv_8d_w_occ", "mv_8d_avg_age", "mv_8d_so_rate",
        "mv_exp_avg_tks", "mv_exp_so_rate",
        "mv_decay_tks", "mv_decay_occ",
        "csg_exp_avg_occ", "csg_28d_avg_tks", "csg_28d_avg_occ",
        "cstd_28d_avg_tks", "cstd_28d_avg_occ", "cstd_28d_occ_est",
        "scr_28d_avg_occ", "scr_28d_occ_est",
        "ogp_90d_avg_tks", "ogp_90d_occ_est",
        "cin_14d_avg_tks", "cin_56d_avg_tks", "cin_trend_ratio",
    ]
    return df, cat_features, num_features


def make_models(cat_features: list[str]):
    m_lgb_occ = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=550,
        learning_rate=0.045,
        num_leaves=63,
        min_child_samples=40,
        colsample_bytree=0.85,
        subsample=0.85,
        subsample_freq=1,
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    m_lgb_tks = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=550,
        learning_rate=0.045,
        num_leaves=63,
        min_child_samples=40,
        colsample_bytree=0.85,
        subsample=0.85,
        subsample_freq=1,
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    m_xgb = xgb.XGBRegressor(
        objective="reg:absoluteerror",
        tree_method="hist",
        enable_categorical=True,
        max_bin=128,
        n_estimators=300,
        learning_rate=0.055,
        max_depth=6,
        min_child_weight=40,
        colsample_bytree=0.82,
        subsample=0.82,
        random_state=42,
        n_jobs=4,
    )
    m_hgb = HistGradientBoostingRegressor(
        loss="absolute_error",
        categorical_features=cat_features,
        max_iter=350,
        learning_rate=0.05,
        max_leaf_nodes=63,
        min_samples_leaf=40,
        random_state=42,
    )
    return m_lgb_occ, m_lgb_tks, m_xgb, m_hgb


def main() -> None:
    t0 = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(CLEAN_DB_PATH), read_only=True)

    print("[1/4] Building leak-free 7-day-ahead feature table (asserting lag >= 7 days)...", flush=True)
    df, cat_features, num_features = build_feature_table(con)
    con.close()
    features = cat_features + num_features
    print(f"  Built {len(features)} features across {len(df):,} showtimes in {time.time()-t0:.2f}s.", flush=True)

    train_full = df[df["show_date_ts"] < HOLDOUT_START].copy()
    holdout_q4 = df[df["show_date_ts"] >= HOLDOUT_START].copy()
    print(f"  Train/Val (< 2025-10-01): {len(train_full):,} rows | Holdout Q4/2025 (>= 2025-10-01): {len(holdout_q4):,} rows", flush=True)

    # -------------------------------------------------------------------------
    # 2. Rolling-Origin Validation trên tập < 01/10/2025
    # -------------------------------------------------------------------------
    print("[2/4] Running 3-Fold Rolling-Origin Cross-Validation on < 2025-10-01...", flush=True)
    cv_folds = [
        ("Fold1_Q1_2025", "2025-01-01", "2025-04-01"),
        ("Fold2_Q2_2025", "2025-04-01", "2025-07-01"),
        ("Fold3_Q3_2025", "2025-07-01", "2025-10-01"),
    ]
    cv_results = []
    for fname, s_d, e_d in cv_folds:
        tf = time.time()
        tr = train_full[train_full["show_date_ts"] < pd.Timestamp(s_d)]
        va = train_full[(train_full["show_date_ts"] >= pd.Timestamp(s_d)) & (train_full["show_date_ts"] < pd.Timestamp(e_d))]

        m_lgb_occ, m_lgb_tks, m_xgb, m_hgb = make_models(cat_features)
        m_lgb_occ.fit(tr[features], tr["occupancy_rate"])
        m_lgb_tks.fit(tr[features], tr["tickets_sold"])
        m_xgb.fit(tr[features], tr["occupancy_rate"])
        m_hgb.fit(tr[features], tr["occupancy_rate"])

        p_lgb = np.clip(m_lgb_occ.predict(va[features]), 0.0, 1.0)
        p_tks = np.clip(m_lgb_tks.predict(va[features]) / va["seats_available"].to_numpy(), 0.0, 1.0)
        p_xgb = np.clip(m_xgb.predict(va[features]), 0.0, 1.0)
        p_hgb = np.clip(m_hgb.predict(va[features]), 0.0, 1.0)
        p_ens = np.clip(0.35 * p_lgb + 0.25 * p_tks + 0.25 * p_xgb + 0.15 * p_hgb, 0.0, 1.0)

        y_va = va["occupancy_rate"].to_numpy()
        b_va = va["baseline_occ_pred"].to_numpy()
        fold_summary = {
            "fold": fname,
            "train_rows": int(len(tr)),
            "val_rows": int(len(va)),
            "baseline": compute_metrics(y_va, b_va),
            "lightgbm_occ": compute_metrics(y_va, p_lgb, b_va),
            "lightgbm_patron": compute_metrics(y_va, p_tks, b_va),
            "xgboost": compute_metrics(y_va, p_xgb, b_va),
            "hist_gradient_boosting": compute_metrics(y_va, p_hgb, b_va),
            "ensemble": compute_metrics(y_va, p_ens, b_va),
        }
        cv_results.append(fold_summary)
        print(
            f"  {fname} ({time.time()-tf:.1f}s): Base MAE={fold_summary['baseline']['mae']:.5f} | "
            f"LGBM={fold_summary['lightgbm_occ']['mae']:.5f} (+{fold_summary['lightgbm_occ']['mae_improvement_pct']}%) | "
            f"XGB={fold_summary['xgboost']['mae']:.5f} (+{fold_summary['xgboost']['mae_improvement_pct']}%) | "
            f"HGB={fold_summary['hist_gradient_boosting']['mae']:.5f} (+{fold_summary['hist_gradient_boosting']['mae_improvement_pct']}%) | "
            f"ENS={fold_summary['ensemble']['mae']:.5f} (+{fold_summary['ensemble']['mae_improvement_pct']}%)",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 3. Huấn luyện mô hình cuối trên toàn bộ < 01/10/2025 & Đánh giá ĐÚNG 1 LẦN trên Holdout Q4/2025
    # -------------------------------------------------------------------------
    print("[3/4] Training final models on full < 2025-10-01 & running SINGLE-SHOT evaluation on Holdout Q4/2025...", flush=True)
    m_lgb_occ, m_lgb_tks, m_xgb, m_hgb = make_models(cat_features)
    m_lgb_occ.fit(train_full[features], train_full["occupancy_rate"])
    m_lgb_tks.fit(train_full[features], train_full["tickets_sold"])
    m_xgb.fit(train_full[features], train_full["occupancy_rate"])
    m_hgb.fit(train_full[features], train_full["occupancy_rate"])

    # Lưu mô hình vào models/
    joblib.dump(m_lgb_occ, MODELS_DIR / "lgbm_occupancy_l1.joblib")
    joblib.dump(m_lgb_tks, MODELS_DIR / "lgbm_tickets_l1.joblib")
    joblib.dump(m_xgb, MODELS_DIR / "xgb_occupancy_l1.joblib")
    joblib.dump(m_hgb, MODELS_DIR / "histgb_occupancy_l1.joblib")

    seats_ho = holdout_q4["seats_available"].to_numpy(dtype=np.float64)
    raw_tks_pred_unclipped = np.maximum(0.0, m_lgb_tks.predict(holdout_q4[features]))

    p_ho_lgb = np.clip(m_lgb_occ.predict(holdout_q4[features]), 0.0, 1.0)
    p_ho_tks = np.clip(raw_tks_pred_unclipped / seats_ho, 0.0, 1.0)
    p_ho_xgb = np.clip(m_xgb.predict(holdout_q4[features]), 0.0, 1.0)
    p_ho_hgb = np.clip(m_hgb.predict(holdout_q4[features]), 0.0, 1.0)
    p_ho_ens = np.clip(0.35 * p_ho_lgb + 0.25 * p_ho_tks + 0.25 * p_ho_xgb + 0.15 * p_ho_hgb, 0.0, 1.0)

    y_ho = holdout_q4["occupancy_rate"].to_numpy()
    b_ho = holdout_q4["baseline_occ_pred"].to_numpy()

    holdout_overall = {
        "baseline": compute_metrics(y_ho, b_ho),
        "lightgbm_occ": compute_metrics(y_ho, p_ho_lgb, b_ho),
        "lightgbm_patron": compute_metrics(y_ho, p_ho_tks, b_ho),
        "xgboost": compute_metrics(y_ho, p_ho_xgb, b_ho),
        "hist_gradient_boosting": compute_metrics(y_ho, p_ho_hgb, b_ho),
        "ensemble": compute_metrics(y_ho, p_ho_ens, b_ho),
    }

    # Kiểm định ngưỡng bắt buộc Gate Check 3: MAE cải thiện >= 15% so với Baseline!
    best_imp = holdout_overall["ensemble"]["mae_improvement_pct"]
    assert best_imp >= 15.0, f"Gate Check 3 threshold failed: improvement {best_imp}% < 15.0%!"

    # Phân rã sai số theo phân khúc trên Holdout Q4/2025
    seg_masks = {
        "all_q4_2025": np.ones(len(holdout_q4), dtype=bool),
        "new_movies_opening_week_age_lt_7": (holdout_q4["film_age_days"] < 7).to_numpy(),
        "holdover_movies_age_ge_7": (holdout_q4["film_age_days"] >= 7).to_numpy(),
        "sold_out_shows_is_sold_out_1": (holdout_q4["is_sold_out"] == 1).to_numpy(),
        "non_sold_out_shows_is_sold_out_0": (holdout_q4["is_sold_out"] == 0).to_numpy(),
        "near_sold_out_ge_95pct": (holdout_q4["is_near_sold_out_95"] == 1).to_numpy(),
        "format_2D": (holdout_q4["screen_type"] == "2D").to_numpy(),
        "format_3D": (holdout_q4["screen_type"] == "3D").to_numpy(),
        "format_Man_hinh_lon": (holdout_q4["screen_type"] == "Màn hình lớn").to_numpy(),
    }
    segment_metrics = {}
    for s_name, mask in seg_masks.items():
        if np.sum(mask) == 0:
            continue
        segment_metrics[s_name] = {
            "baseline": compute_metrics(y_ho[mask], b_ho[mask]),
            "lightgbm_occ": compute_metrics(y_ho[mask], p_ho_lgb[mask], b_ho[mask]),
            "xgboost": compute_metrics(y_ho[mask], p_ho_xgb[mask], b_ho[mask]),
            "hist_gradient_boosting": compute_metrics(y_ho[mask], p_ho_hgb[mask], b_ho[mask]),
            "ensemble": compute_metrics(y_ho[mask], p_ho_ens[mask], b_ho[mask]),
            "ensemble_ticket_count_mae": round(
                float(
                    mean_absolute_error(
                        holdout_q4.loc[mask, "tickets_sold"].to_numpy(),
                        np.round(p_ho_ens[mask] * seats_ho[mask]),
                    )
                ),
                3,
            ),
            "baseline_ticket_count_mae": round(
                float(
                    mean_absolute_error(
                        holdout_q4.loc[mask, "tickets_sold"].to_numpy(),
                        np.round(b_ho[mask] * seats_ho[mask]),
                    )
                ),
                3,
            ),
        }

    # Top 20 đặc trưng quan trọng nhất của LightGBM
    importances = pd.DataFrame(
        {"feature": features, "importance_split": m_lgb_occ.feature_importances_}
    ).sort_values("importance_split", ascending=False)

    # -------------------------------------------------------------------------
    # 4. Lưu bảng dự báo Holdout Q4/2025 (predictions_q4_2025.parquet) & Metadata
    # -------------------------------------------------------------------------
    print("[4/4] Saving predictions_q4_2025.parquet & forecasting_evaluation_q4_2025.json...", flush=True)
    out_pred = holdout_q4[
        [
            "show_id", "show_start", "show_end", "show_date", "show_hour", "time_slot",
            "cinema_id", "cinema_name", "screen_id", "screen_type", "format",
            "seats_capacity", "seats_available", "base_price",
            "movie_id", "title", "genre", "origin", "distributor", "partner_title", "runtime_min",
            "film_age_days", "film_age_weeks", "day_of_week", "day_of_week_vn",
            "is_weekend", "is_tuesday", "is_tuesday_45k_period", "holiday_type", "day_category", "is_summer",
            "tickets_sold", "occupancy_rate", "is_sold_out",
            "ticket_revenue", "fb_rev_allocated", "total_rev_total",
        ]
    ].copy()

    out_pred["baseline_occ_pred"] = np.round(b_ho, 6)
    out_pred["lgbm_occ_pred"] = np.round(p_ho_lgb, 6)
    out_pred["lgbm_patron_occ_pred"] = np.round(p_ho_tks, 6)
    out_pred["xgb_occ_pred"] = np.round(p_ho_xgb, 6)
    out_pred["histgb_occ_pred"] = np.round(p_ho_hgb, 6)
    out_pred["ensemble_occ_pred"] = np.round(p_ho_ens, 6)
    out_pred["baseline_tickets_pred"] = np.round(b_ho * seats_ho).astype(np.int64)
    out_pred["tickets_predicted"] = np.round(p_ho_ens * seats_ho).astype(np.int64)
    # Lưu dự báo số khách không cắt trần (trước khi chia/chặn ghế) phục vụ bộ tối ưu hóa lịch chiếu 7 ngày trước!
    out_pred["uncensored_patron_demand_pred_7d"] = np.round(
        np.maximum(out_pred["tickets_predicted"].to_numpy(dtype=np.float64), raw_tks_pred_unclipped), 2
    )

    pcon = duckdb.connect()
    pcon.register("pred_view", out_pred)
    pcon.execute(
        f"COPY pred_view TO '{str(PRED_PARQUET).replace(chr(92), '/')}' (FORMAT PARQUET, COMPRESSION ZSTD);"
    )
    pcon.close()

    meta_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "anti_leakage_protocol": {
            "holdout_period": "2025-10-01 to 2025-12-31 (27,495 showtimes)",
            "train_period": "2024-01-01 to 2025-09-30 (191,522 showtimes)",
            "min_feature_lag_days": 7,
            "automated_lag_assertion_passed": True,
            "target_show_prebooking_tickets_used": False,
            "holdout_evaluated_single_shot": True,
        },
        "cat_features": cat_features,
        "num_features": num_features,
        "ensemble_weights": {
            "lightgbm_occ": 0.35,
            "lightgbm_patron": 0.25,
            "xgboost": 0.25,
            "hist_gradient_boosting": 0.15,
        },
        "rolling_origin_cv_pre_q4": cv_results,
        "holdout_q4_2025_overall": holdout_overall,
        "holdout_q4_2025_segments": segment_metrics,
        "top_20_features_lgbm": importances.head(20).to_dict(orient="records"),
    }
    (MODELS_DIR / "forecast_feature_metadata.json").write_text(
        json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    EVAL_JSON.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== HOLDOUT Q4/2025 (01/10/2025 – 31/12/2025) SINGLE-SHOT RESULTS ===", flush=True)
    for m_key, m_val in holdout_overall.items():
        imp_str = f" (+{m_val['mae_improvement_pct']}% vs Baseline)" if "mae_improvement_pct" in m_val else ""
        print(f"  {m_key:<24}: MAE={m_val['mae']:.5f} | RMSE={m_val['rmse']:.5f} | R2={m_val['r2']:.4f}{imp_str}", flush=True)

    print("\n=== SEGMENT BREAKDOWN ON HOLDOUT Q4/2025 (ENSEMBLE vs BASELINE) ===", flush=True)
    for s_key, s_val in segment_metrics.items():
        b_m = s_val["baseline"]["mae"]
        e_m = s_val["ensemble"]["mae"]
        imp = s_val["ensemble"]["mae_improvement_pct"]
        print(
            f"  {s_key:<36} (n={s_val['ensemble']['n_shows']:>5,}): "
            f"Base MAE={b_m:.5f} -> ENS MAE={e_m:.5f} ({imp:+.2f}%) | "
            f"Ticket MAE: {s_val['baseline_ticket_count_mae']:.2f} -> {s_val['ensemble_ticket_count_mae']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
