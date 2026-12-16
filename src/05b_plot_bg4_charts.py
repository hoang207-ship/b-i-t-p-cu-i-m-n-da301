"""
05b_plot_bg4_charts.py
Dự án: DA301 – Đề 08: Galaxy Cinema (GLX-OPS-DA-08)
Sinh bộ 4 biểu đồ PNG chuẩn xuất bản (300 DPI) cho Báo cáo Giai đoạn 3 (`BG4_Du_bao_va_Toi_uu_lich_chieu.md`).
"""

from __future__ import annotations
import json
from pathlib import Path
import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHARTS_DIR = PROJECT_ROOT / "deliverables" / "charts"
EVAL_JSON = PROJECT_ROOT / "data" / "processed" / "forecasting_evaluation_q4_2025.json"
CENS_JSON = PROJECT_ROOT / "data" / "processed" / "censored_demand_summary.json"
OPT_JSON = PROJECT_ROOT / "data" / "processed" / "schedule_optimization_summary.json"
PRED_PQ = PROJECT_ROOT / "data" / "processed" / "predictions_q4_2025.parquet"

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    cens_data = json.loads(CENS_JSON.read_text(encoding="utf-8"))
    opt_data = json.loads(OPT_JSON.read_text(encoding="utf-8"))
    pred_df = duckdb.query(f"SELECT * FROM read_parquet('{str(PRED_PQ).replace(chr(92), '/')}')").df()

    # -------------------------------------------------------------------------
    # Chart 1: So sánh MAE trên Holdout Q4/2025 (Tổng thể & Phân khúc)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    ov = eval_data["holdout_q4_2025_overall"]
    models = ["baseline", "lightgbm_occ", "xgboost", "hist_gradient_boosting", "ensemble"]
    labels = ["Baseline\n(Lag 7d + Fallback)", "LightGBM\n(L1 MAE)", "XGBoost\n(Hist L1)", "HistGBDT\n(Sklearn L1)", "Ensemble\n(Chốt GĐ3)"]
    maes = [ov[m]["mae"] for m in models]
    colors = ["#8c969e", "#2b7bba", "#3b9ab2", "#5ab4ac", "#d95f02"]

    bars = axes[0].bar(labels, maes, color=colors, width=0.58, edgecolor="#222222", linewidth=0.6)
    target_15 = ov["baseline"]["mae"] * 0.85
    axes[0].axhline(target_15, color="#c0392b", linestyle="--", linewidth=1.4, label=f"Ngưỡng bắt buộc -15% ({target_15:.4f})")
    for b, m_key in zip(bars, models):
        h = b.get_height()
        imp = ov[m_key].get("mae_improvement_pct", 0.0)
        txt = f"{h:.4f}\n(-{imp:.1f}%)" if imp > 0 else f"{h:.4f}"
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.002, txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, max(maes) * 1.24)
    axes[0].set_ylabel("MAE Tỷ lệ lấp đầy (occupancy_rate)")
    axes[0].set_title("A. So sánh MAE trên Tập Holdout Q4/2025 (N = 27.495 suất)", fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    segs = eval_data["holdout_q4_2025_segments"]
    seg_keys = [
        ("all_q4_2025", "Toàn bộ Q4/2025"),
        ("new_movies_opening_week_age_lt_7", "Phim mới tuần đầu\n(age < 7 ngày)"),
        ("holdover_movies_age_ge_7", "Phim chiếu tiếp\n(age >= 7 ngày)"),
        ("non_sold_out_shows_is_sold_out_0", "Suất chưa hết vé"),
        ("sold_out_shows_is_sold_out_1", "Suất bán hết vé\n(is_sold_out = 1)"),
    ]
    x = np.arange(len(seg_keys))
    w = 0.35
    b_vals = [segs[k]["baseline"]["mae"] for k, _ in seg_keys]
    e_vals = [segs[k]["ensemble"]["mae"] for k, _ in seg_keys]
    r1 = axes[1].bar(x - w / 2, b_vals, w, label="Baseline", color="#8c969e", edgecolor="#222222", linewidth=0.5)
    r2 = axes[1].bar(x + w / 2, e_vals, w, label="ML Ensemble", color="#d95f02", edgecolor="#222222", linewidth=0.5)
    for idx, (k, _) in enumerate(seg_keys):
        imp = segs[k]["ensemble"]["mae_improvement_pct"]
        axes[1].text(x[idx] + w / 2, e_vals[idx] + 0.006, f"{e_vals[idx]:.3f}\n({imp:+.1f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#9c3d00")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in seg_keys], fontsize=8.5)
    axes[1].set_ylim(0, max(max(b_vals), max(e_vals)) * 1.24)
    axes[1].set_ylabel("MAE Tỷ lệ lấp đầy")
    axes[1].set_title("B. Sai số MAE theo Phân khúc trên Holdout Q4/2025", fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "bg4_01_model_comparison_q4_2025.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------------------
    # Chart 2: Feature Importance & Đường chuẩn định (Calibration) trên Q4/2025
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    top_f = pd.DataFrame(eval_data["top_20_features_lgbm"]).head(14).iloc[::-1]
    axes[0].barh(top_f["feature"], top_f["importance_split"], color="#2b7bba", edgecolor="#1b4f72", height=0.68)
    axes[0].set_xlabel("Số lần chia nhánh (Split Importance - LightGBM L1)")
    axes[0].set_title("A. Top 14 Đặc trưng Dự báo Trước 7 Ngày (Lag >= 7d)", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.25)

    pred_df["decile"] = pd.qcut(pred_df["ensemble_occ_pred"].rank(method="first"), 10, labels=False) + 1
    calib = pred_df.groupby("decile", as_index=False).agg(
        actual_occ=("occupancy_rate", "mean"),
        ens_occ=("ensemble_occ_pred", "mean"),
        base_occ=("baseline_occ_pred", "mean"),
    )
    axes[1].plot(calib["decile"], calib["actual_occ"] * 100, "o-", color="#111111", linewidth=2.2, label="Thực tế Q4/2025")
    axes[1].plot(calib["decile"], calib["ens_occ"] * 100, "s--", color="#d95f02", linewidth=2.0, label="Dự báo ML Ensemble (trước 7 ngày)")
    axes[1].plot(calib["decile"], calib["base_occ"] * 100, "^:", color="#7f8c8d", linewidth=1.6, label="Dự báo Baseline")
    axes[1].set_xticks(range(1, 11))
    axes[1].set_xlabel("Thập phân vị dự báo (Decile 1 = Thấp nhất -> Decile 10 = Cao nhất)")
    axes[1].set_ylabel("Tỷ lệ lấp đầy trung bình (%)")
    axes[1].set_title("B. Độ chuẩn định Dự báo vs Thực tế trên Holdout Q4/2025", fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "bg4_02_feature_importance_and_calibration.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------------------
    # Chart 3: Nhu cầu bị cắt (Spilled Tickets & Lost Revenue) theo Rạp & Loại phòng
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.3), dpi=300)
    by_cin = pd.DataFrame(cens_data["by_cinema"]).sort_values("spilled_total_rev", ascending=True)
    axes[0].barh(
        by_cin["cinema_id"] + " - " + by_cin["cinema_name"].str.replace("Galaxy ", ""),
        by_cin["spilled_total_rev"] / 1e9,
        color="#c0392b",
        edgecolor="#641e16",
        height=0.65,
    )
    for idx, row in enumerate(by_cin.itertuples()):
        axes[0].text(
            row.spilled_total_rev / 1e9 + 0.03,
            idx,
            f"{row.spilled_total_rev/1e9:.2f} tỷ ({row.spilled_tickets:,} vé)",
            va="center",
            fontsize=8,
        )
    axes[0].set_xlim(0, (by_cin["spilled_total_rev"].max() / 1e9) * 1.38)
    axes[0].set_xlabel("Doanh thu bị mất do hết ghế: Vé + F&B (Tỷ VNĐ)")
    axes[0].set_title("A. Doanh thu & Vé Bị Mất Do Hết Ghế theo Cụm Rạp (2024–2025)", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.25)

    by_scr = pd.DataFrame(cens_data["by_screen_type_and_capacity"])
    by_scr["label"] = by_scr["screen_type"] + "\n(" + by_scr["seats_capacity"].astype(str) + " ghế)"
    by_scr = by_scr.sort_values("seats_capacity")
    axes[1].bar(by_scr["label"], by_scr["spilled_tickets"], color="#e67e22", edgecolor="#784212", width=0.6)
    for idx, row in enumerate(by_scr.itertuples()):
        axes[1].text(
            idx,
            row.spilled_tickets + max(by_scr["spilled_tickets"]) * 0.02,
            f"{row.spilled_tickets:,}\n({row.sold_out_shows:,} suất)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )
    axes[1].set_ylim(0, by_scr["spilled_tickets"].max() * 1.24)
    axes[1].tick_params(axis="x", labelsize=7.8)
    axes[1].set_ylabel("Tổng số vé bị mất ước lượng (Spilled Tickets)")
    axes[1].set_title("B. Nhu cầu Bị Cắt Tập trung Đột biến ở Phòng 2D Nhỏ (90–130 ghế)", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "bg4_03_censored_demand_by_cinema_and_screen.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------------------
    # Chart 4: Đối sánh Tối ưu hóa Lịch chiếu 1 Tuần Mẫu tại C01 – Galaxy Trung Tâm
    # -------------------------------------------------------------------------
    act = opt_data["actual_week_baseline"]
    sc_a = opt_data["proposed_scenario_A_contract_compliant"]
    sc_b = opt_data["proposed_scenario_B_relaxed_partner"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    names = [
        "Lịch Thực Tế\n(Đang vận hành)",
        "Lịch Đề Xuất A\n(Giữ cam kết NPH,\n25p dọn phòng)",
        "Lịch Đề Xuất B\n(Nới lỏng NPH >=15%,\ncắt khuya vắng)",
    ]
    plf_occs = [
        act["realized_actual_schedule"]["big_screen_plf_occupancy_pct"],
        sc_a["expost_counterfactual_eval"]["big_screen_plf_occupancy_pct"],
        sc_b["expost_counterfactual_eval"]["big_screen_plf_occupancy_pct"],
    ]
    sm_occs = [
        act["realized_actual_schedule"]["small_rooms_2d_occupancy_pct"],
        sc_a["expost_counterfactual_eval"]["small_rooms_2d_occupancy_pct"],
        sc_b["expost_counterfactual_eval"]["small_rooms_2d_occupancy_pct"],
    ]
    x = np.arange(len(names))
    w = 0.34
    axes[0].bar(x - w / 2, plf_occs, w, label="Phòng Màn hình lớn (260 ghế)", color="#1f78b4", edgecolor="#222")
    axes[0].bar(x + w / 2, sm_occs, w, label="Các phòng 2D nhỏ (90–150 ghế)", color="#33a02c", edgecolor="#222")
    for i in range(len(names)):
        axes[0].text(i - w / 2, plf_occs[i] + 0.5, f"{plf_occs[i]:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        axes[0].text(i + w / 2, sm_occs[i] + 0.5, f"{sm_occs[i]:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=8.5)
    axes[0].set_ylim(0, max(max(plf_occs), max(sm_occs)) * 1.25)
    axes[0].set_ylabel("Tỷ lệ lấp đầy gia quyền ghế (%)")
    axes[0].set_title(f"A. Cân bằng Lấp đầy Phòng Lớn vs Phòng Nhỏ ({act['week_start']}..{act['week_end']})", fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    revs_f = [
        act["forecast_7d_on_actual_schedule"]["total_revenue_vnd"] / 1e6,
        sc_a["forecast_7d_eval"]["total_revenue_vnd"] / 1e6,
        sc_b["forecast_7d_eval"]["total_revenue_vnd"] / 1e6,
    ]
    revs_r = [
        act["realized_actual_schedule"]["total_revenue_vnd"] / 1e6,
        sc_a["expost_counterfactual_eval"]["total_revenue_vnd"] / 1e6,
        sc_b["expost_counterfactual_eval"]["total_revenue_vnd"] / 1e6,
    ]
    axes[1].bar(x - w / 2, revs_f, w, label="Theo Cầu Dự báo trước 7 ngày (Ex-ante)", color="#ff7f00", edgecolor="#222")
    axes[1].bar(x + w / 2, revs_r, w, label="Theo Cầu Thực tế Khử cắt trần (Ex-post)", color="#6a3d9a", edgecolor="#222")
    for i in range(len(names)):
        axes[1].text(i - w / 2, revs_f[i] + 3, f"{revs_f[i]:.1f}M", ha="center", va="bottom", fontsize=8, fontweight="bold")
        axes[1].text(i + w / 2, revs_r[i] + 3, f"{revs_r[i]:.1f}M", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, fontsize=8.5)
    axes[1].set_ylim(0, max(max(revs_f), max(revs_r)) * 1.22)
    axes[1].set_ylabel("Tổng doanh thu tuần: Vé + Bắp nước (Triệu VNĐ)")
    axes[1].set_title("B. Doanh thu Tuần Tăng thêm tại Galaxy Trung Tâm (0 Chồng giờ)", fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "bg4_04_schedule_optimization_comparison.png", dpi=300)
    plt.close()
    print("[OK] Generated 4 BG4 300-DPI charts in deliverables/charts/")


if __name__ == "__main__":
    main()
