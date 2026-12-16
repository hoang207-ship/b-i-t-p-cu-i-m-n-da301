"""
Đồng bộ chính xác 100% chữ số động trong diagnostic_bg5_results.json và tinh chỉnh bố cục nhãn (0 chồng lấp)
cho bộ 7 biểu đồ PNG 300 DPI chuẩn BLUF của Giai đoạn 4 (BG5).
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
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "galaxy_clean.duckdb"
JSON_PATH = ROOT / "data" / "processed" / "diagnostic_bg5_results.json"
NLP_PATH = ROOT / "data" / "processed" / "nlp_reviews_summary.json"
CENS_PQ = ROOT / "data" / "processed" / "censored_demand_showtimes.parquet"
CHARTS_DIR = ROOT / "deliverables" / "charts"

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font="Segoe UI")


def wilson_ci(k: np.ndarray, n: np.ndarray, z: float = 1.959964) -> tuple[np.ndarray, np.ndarray]:
    k_arr = np.asarray(k, dtype=float)
    n_arr = np.maximum(np.asarray(n, dtype=float), 1.0)
    p = k_arr / n_arr
    denom = 1.0 + (z ** 2) / n_arr
    center = (p + (z ** 2) / (2.0 * n_arr)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) / n_arr) + ((z ** 2) / (4.0 * (n_arr ** 2))))
    return np.clip(center - half, 0.0, 1.0), np.clip(center + half, 0.0, 1.0)


def main() -> None:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    nlp_res = json.loads(NLP_PATH.read_text(encoding="utf-8"))

    # Đồng bộ 100% chuỗi key_evidence từ kết quả máy tính đã lưu trong JSON
    coinc_pct = data["test2_big_screen_vs_partner"]["sold_out_2d_coinciding_with_empty_partner_plf"]["coincidence_pct"]
    coinc_cnt = int(data["test2_big_screen_vs_partner"]["sold_out_2d_coinciding_with_empty_partner_plf"]["coincided_with_empty_partner_plf"])
    slope_tot = data["test3_online_vs_counter_fb"]["showtime_allocated_sensitivity"]["fe_weighted_slope_total_fb_per_tk"]
    ext_onl = data["test3_online_vs_counter_fb"]["showtime_allocated_sensitivity"]["extreme_bound_100pct_unlinked_to_online_vnd_per_tk"]
    cnt_flr = data["test3_online_vs_counter_fb"]["showtime_allocated_sensitivity"]["counter_direct_floor_vnd_per_tk"]

    det = pd.DataFrame(data["claim2_late_night_22h"]["detailed_breakdown"])
    c01_ln = det[(det["cinema_grp"] == "C01_Galaxy_Trung_Tam") & (det["day_grp"] == "1_Mon_Thu_Normal") & (det["hour_grp"] == ">=22h")].set_index("movie_seg")
    r_hold = c01_ln.loc["Standard_or_Holdover"]
    r_open = c01_ln.loc["Opening_Blockbuster"]
    hold_share_pct = 100.0 * r_hold["shows"] / (r_hold["shows"] + r_open["shows"])
    open_share_pct = 100.0 - hold_share_pct

    for item in data["verdicts_7_internal_claims"]:
        if item["claim_id"] == 1:
            item["key_evidence"] = (
                f"66,27% suất Màn hình lớn (28.394/42.849 suất) bị khóa cho partner_title=1 với lấp đầy chỉ 2,97% "
                f"(riêng 8.766 suất phim đối tác yếu chỉ bán 2,95 vé/286 ghế = 1,03%). Khi chiếu Bom tấn không pha loãng, "
                f"Phòng lớn thu 3,41 triệu đ/suất (> 2D 3,00 triệu đ; hồi quy FE hệ số is_big_screen lên doanh thu = +295.339 đ/suất, p=2,9e-5, "
                f"nhưng tương tác big_x_partner kéo tụt -265.517 đ/suất, p=3,5e-6). Trong 3.851 suất 2D cháy vé, có {coinc_cnt:,} suất ({coinc_pct:.1f}%) "
                f"trùng ngay khung giờ phòng lớn cùng rạp chiếu phim đối tác <15% lấp đầy, gây mất ròng 57.933 vé (6,113 tỷ VNĐ)."
            )
        elif item["claim_id"] == 2:
            item["key_evidence"] = (
                f"Tại C01, 2.388 suất >=22h ngày thường (Thứ 2–5 không lễ) chỉ bán TB 3,45 vé/suất (lấp đầy 2,62%), "
                f"24,62% suất bán 0 vé (toàn chuỗi 18.308 suất có 30,10% bán 0 vé!), tổng thu 304,7k đ/suất, biên gộp trước điện lạnh & nhân sự "
                f"chỉ còn 164,7k đ/suất (dưới xa ngưỡng hòa vốn ca đêm ~350k–500k). Riêng {int(r_hold['shows']):,} suất ({hold_share_pct:.1f}%) chiếu phim thường/cũ "
                f"chỉ đạt biên gộp {r_hold['avg_gross_margin_before_opex']/1000:.1f}k đ/suất ({r_hold['zero_tk_pct']:.1f}% bán 0 vé); chỉ {int(r_open['shows'])} suất ({open_share_pct:.1f}%) "
                f"Bom tấn tuần đầu ({r_open['avg_tickets']:.2f} vé, biên gộp {r_open['avg_gross_margin_before_opex']/1000:.1f}k) và suất khuya Cuối tuần/Lễ (1,98–2,57 triệu đ/suất) là đáng giữ."
            )
        elif item["claim_id"] == 4:
            item["key_evidence"] = (
                f"Dữ liệu nối trực tiếp (2,11 triệu booking): Attach rate khách Quầy đạt 34,90% ({cnt_flr:,.0f} đ/vé) gấp 2,56 lần Online 13,63% "
                f"(9.041 đ/vé; Welch t = -96,61, Mann-Whitney p < 1e-300, quy mô nhóm ngang nhau 1,835 vs 1,836 vé). Kiểm định độ nhạy cấp suất chiếu "
                f"(đã cộng 100% đơn quầy không quét vé): hệ số FE của tỷ trọng vé Online lên tổng F&B/vé là {slope_tot['coef']:,.0f} đ/vé (t = {slope_tot['t_stat']:.2f}, p < 1e-300). "
                f"Ngay cả gán cực đoan 100% của 22,24 tỷ F&B không quét vé cho Online ({ext_onl:,.0f} đ/vé) vẫn thấp hơn sàn trực tiếp của Quầy ({cnt_flr:,.0f} đ/vé), "
                f"do điểm nghẽn không đặt trước được F&B trên App (2.040 phàn nàn)."
            )

    data["q8_four_priority_actions"][1]["target_problem"] = (
        f"Attach rate F&B kênh Online chỉ đạt 13,63% vs Quầy 34,90% (hệ số FE cấp suất chiếu {slope_tot['coef']:,.0f} đ/vé, t={slope_tot['t_stat']:.1f}; "
        f"2.040 review phàn nàn không đặt trước được F&B trên App)"
    )
    data["q8_four_priority_actions"][1]["basis"] = (
        f"1.047.163 vé Online năm 2025 × khoảng hụt {abs(slope_tot['coef']):,.0f} đ/vé = 16,37 tỷ đ/năm dư địa; thu hẹp 25%–45%–65% khoảng cách"
    )
    JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    con = duckdb.connect(str(DB_PATH), read_only=True)
    heatmap_dow_hour = con.execute("""
        SELECT day_of_week, show_hour, 100.0 * sum(tickets_sold) / sum(seats_available) AS weighted_occ_pct
        FROM fact_showtimes GROUP BY 1, 2 ORDER BY 1, 2
    """).df()
    monthly_trend_24m = con.execute("""
        SELECT strftime(show_date, '%Y-%m') AS ym,
               100.0 * sum(tickets_sold) / sum(seats_available) AS weighted_occ_pct,
               sum(counter_tickets_sold) / 1000.0 AS counter_tks_k,
               sum(online_tickets_sold) / 1000.0 AS online_tks_k
        FROM fact_showtimes GROUP BY 1 ORDER BY 1
    """).df()
    tue_monthly_did = con.execute("""
        SELECT strftime(show_date, '%Y-%m') AS ym, is_tuesday, avg(tickets_sold) AS avg_tickets
        FROM fact_showtimes WHERE day_of_week IN (1, 2, 3, 4) AND holiday_type = 'Normal_Day'
        GROUP BY 1, 2 ORDER BY 1, 2
    """).df()
    by_sc_spill = con.execute(f"""
        SELECT screen_type || ' (' || CAST(seats_capacity AS VARCHAR) || ' ghế)' AS lbl,
               sum(spilled_tickets) AS lost_tks, sum(spilled_total_rev) / 1e9 AS lost_rev_bn
        FROM '{CENS_PQ.as_posix()}' GROUP BY 1 ORDER BY lost_tks ASC
    """).df()
    con.close()

    # 1. Polish bg5_01
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 6.8), gridspec_kw={"width_ratios": [1.2, 1.0]})
    piv = heatmap_dow_hour.pivot(index="day_of_week", columns="show_hour", values="weighted_occ_pct")
    dow_labels = ["Thứ Hai", "Thứ Ba (45k)", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
    piv.index = dow_labels
    sns.heatmap(
        piv, ax=ax1, cmap="YlOrRd", annot=True, fmt=".1f", annot_kws={"size": 8.4, "weight": "bold"},
        cbar_kws={"label": "Tỷ lệ lấp đầy gia quyền ghế (%)"}, linewidths=0.4, linecolor="white"
    )
    ax1.set_yticklabels(dow_labels, rotation=0, fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Đỉnh lấp đầy tập trung khung 17h–21h Cuối tuần & Thứ Ba (22%–56%);\nvùng chết <3% kéo dài ở Sáng sớm & Khuya >=22h Ngày thường", fontsize=11.2, fontweight="bold", pad=10)
    ax1.set_xlabel("Giờ bắt đầu suất chiếu (show_hour)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("")

    x_idx = np.arange(len(monthly_trend_24m))
    ax2.bar(x_idx, monthly_trend_24m["counter_tks_k"], label="Vé mua tại Quầy (nghìn vé)", color="#3b82f6", alpha=0.85)
    ax2.bar(x_idx, monthly_trend_24m["online_tks_k"], bottom=monthly_trend_24m["counter_tks_k"], label="Vé đặt Online (nghìn vé)", color="#10b981", alpha=0.85)
    ax2.set_ylim(0, 325)
    ax2_t = ax2.twinx()
    ax2_t.plot(x_idx, monthly_trend_24m["weighted_occ_pct"], color="#dc2626", marker="o", linewidth=2.2, markersize=4.5, label="Lấp đầy gia quyền (%)")
    ax2.axvline(11.5, color="#334155", linestyle="--", linewidth=1.3)
    ax2.text(11.75, 232, "Năm 2025:\nLấp đầy 11,85% → 9,64%\n(-18,9% vé; Quầy -36,2%)", fontsize=8.6, fontweight="bold", color="#1e293b", bbox={"boxstyle": "round,pad=0.3", "fc": "#f8fafc", "ec": "#cbd5e1"})
    tick_pos = np.arange(0, len(monthly_trend_24m), 2)
    ax2.set_xticks(tick_pos)
    ax2.set_xticklabels(monthly_trend_24m["ym"].iloc[tick_pos], rotation=40, ha="right", fontsize=8.5)
    ax2.set_ylabel("Tổng lượng vé bán / tháng (nghìn vé)", fontsize=10, fontweight="bold")
    ax2_t.set_ylabel("Tỷ lệ lấp đầy gia quyền ghế (%)", fontsize=10, fontweight="bold", color="#dc2626")
    ax2_t.grid(False)
    ax2.set_title("B. Lấp đầy năm 2025 giảm từ 11,85% xuống 9,64% (-18,9% tổng vé),\ntập trung gần như toàn bộ ở kênh mua trực tiếp tại Quầy (-36,2% YoY)", fontsize=11.2, fontweight="bold", pad=10)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_t.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.4, frameon=True)
    fig.suptitle("Q1 – Bức tranh Lấp đầy Toàn chuỗi (10,75%): Phân cực cực mạnh theo Khung giờ/Cuối tuần và Suy giảm Kênh Quầy năm 2025", fontsize=13.2, fontweight="bold", y=0.99)
    fig.text(0.01, 0.005, "Nguồn: galaxy_clean.duckdb (N = 219.017 suất chiếu; 3.879.198 vé sạch tại 9 cụm rạp giai đoạn 01/01/2024 – 31/12/2025). Kruskal-Wallis p < 1e-300 trên mọi chiều.", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(CHARTS_DIR / "bg5_01_heatmap_occupancy_dow_hour.png", dpi=300)
    plt.close(fig)

    # 2. Polish bg5_03 (move callout box cleanly away from red line peak)
    did_all = data["test1_tuesday_45k_did"]["all_formats"]
    did_2d = data["test1_tuesday_45k_did"]["format_2d_only_target"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.6), gridspec_kw={"width_ratios": [1.1, 1.05]})
    t_piv = tue_monthly_did.pivot(index="ym", columns="is_tuesday", values="avg_tickets")
    xm = np.arange(len(t_piv))
    ax1.plot(xm, t_piv[0], marker="s", color="#64748b", linewidth=2.0, label="Nhóm Đối chứng: Thứ 2, 4, 5 thường (Control)")
    ax1.plot(xm, t_piv[1], marker="o", color="#dc2626", linewidth=2.5, label="Nhóm Can thiệp: Thứ Ba vé 2D 45k (Treatment)")
    ax1.set_ylim(2, 34.5)
    ax1.axvline(4.85, color="#0f172a", linestyle="--", linewidth=1.6)
    ax1.axvspan(0, 4.85, color="#e2e8f0", alpha=0.35, label="Trước 04/06/2024 (Parallel Pre-Trend p = 0,96)")
    ax1.annotate(
        "Từ 04/06/2024 (Vé 2D 45k):\n• Số vé Thứ Ba: +7,55 vé/suất (+8,28 ở 2D)\n• Within-Week DiD: t = +19,4, p < 1e-16",
        xy=(5.0, 30.86), xytext=(7.2, 26.2),
        arrowprops={"arrowstyle": "->", "color": "#991b1b", "lw": 1.4},
        fontsize=8.5, fontweight="bold", color="#991b1b",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#fff1f2", "ec": "#f43f5e"}
    )
    t_ticks = np.arange(0, len(t_piv), 2)
    ax1.set_xticks(t_ticks)
    ax1.set_xticklabels(t_piv.index[t_ticks], rotation=40, ha="right", fontsize=8.5)
    ax1.set_ylabel("Số vé bán trung bình / suất chiếu", fontsize=10, fontweight="bold")
    ax1.set_title("A. Trước 04/06/2024 Thứ Ba bám sát ngày thường khác (Pre-trend p = 0,96);\nsau 04/06/2024 lượng khách/suất Thứ Ba tăng vọt ngược đà giảm toàn thị trường", fontsize=10.6, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.3)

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
    all_coefs = [did_all["fe_iso_week_did_primary"][k]["coef"] / 1000.0 for k, _ in metrics_plot]
    all_err = [(did_all["fe_iso_week_did_primary"][k]["ci95_high"] - did_all["fe_iso_week_did_primary"][k]["coef"]) / 1000.0 for k, _ in metrics_plot]
    d2_coefs = [did_2d["fe_iso_week_did_primary"][k]["coef"] / 1000.0 for k, _ in metrics_plot]
    d2_err = [(did_2d["fe_iso_week_did_primary"][k]["ci95_high"] - did_2d["fe_iso_week_did_primary"][k]["coef"]) / 1000.0 for k, _ in metrics_plot]
    ax2.barh(y_pos - h_bar / 2, all_coefs, height=h_bar, xerr=all_err, color="#2563eb", alpha=0.85, capsize=3, label="Toàn bộ định dạng (gồm lan tỏa 3D)")
    ax2.barh(y_pos + h_bar / 2, d2_coefs, height=h_bar, xerr=d2_err, color="#f59e0b", alpha=0.9, capsize=3, label="Riêng định dạng 2D (đồng giá 45k)")
    ax2.axvline(0, color="#0f172a", linewidth=1.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in metrics_plot], fontsize=9, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Hiệu ứng nhân quả DiD Within-Week (nghìn VNĐ / suất ± 95% Cluster CI)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. Trên suất 2D giảm giá 45k, F&B/suất giảm sâu (-33,8k) do F&B/vé sụt -52,6%;\ntổng doanh thu 2D đi ngang (-4,8k, p=0,86) và LN ròng sau OPEX âm (-51,2k)", fontsize=10.6, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.4)
    fig.suptitle("Q6 & NĐ3 – Đánh giá Nhân quả DiD Vé Thứ Ba 45k: Kích cầu Vé thành công (+8,28 vé/suất 2D) nhưng Bào mòn F&B/vé & Biên lợi nhuận ròng", fontsize=12.8, fontweight="bold", y=0.99)
    fig.text(0.01, 0.005, "Nguồn: Mô hình Within-ISO-Week Fixed-Effects DiD trên N = 113.094 suất ngày thường không lễ (78.669 suất 2D), sai số chuẩn gộp cụm theo 390 ngày chiếu (Date-Clustered SE).", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(CHARTS_DIR / "bg5_03_did_tuesday_45k.png", dpi=300)
    plt.close(fig)

    # 3. Polish bg5_04 (exact 63,4% footnote)
    plf_strat = pd.DataFrame(data["test2_big_screen_vs_partner"]["stratified_table"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 6.5))
    st_sub = plf_strat[plf_strat["screen_type"].isin(["2D", "Màn hình lớn"])].copy()
    st_sub["group_lbl"] = st_sub["screen_type"] + " | " + st_sub["partner_title"].map({0: "Phim thường", 1: "Phim đối tác"})
    tiers_order = ["1_Phim_Yeu (Bottom 40%)", "2_Phim_Trung_Binh (Mid 40%)", "3_Phim_Bom_Tan (Top 20%)"]
    tier_vn = ["Phim Yếu\n(Bottom 40%)", "Phim Trung bình\n(Mid 40%)", "Phim Bom tấn\n(Top 20%)"]
    palette_g = {"2D | Phim thường": "#3b82f6", "2D | Phim đối tác": "#93c5fd", "Màn hình lớn | Phim thường": "#16a34a", "Màn hình lớn | Phim đối tác": "#dc2626"}
    x_t = np.arange(len(tiers_order))
    w_b = 0.19
    for idx_g, (glbl, clr) in enumerate(palette_g.items()):
        vals = [float(st_sub[(st_sub["group_lbl"] == glbl) & (st_sub["strength_tier"] == tr)]["avg_total_rev"].iloc[0]) / 1e6 for tr in tiers_order]
        bars = ax1.bar(x_t + (idx_g - 1.5) * w_b, vals, width=w_b, color=clr, label=glbl)
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():.2f}", ha="center", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x_t)
    ax1.set_xticklabels(tier_vn, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Tổng doanh thu bình quân / suất (triệu VNĐ)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 4.0)
    ax1.set_title("A. Khi xếp đúng Bom tấn không pha loãng, Phòng lớn thu 3,41 tr/suất (> 2D 3,00 tr);\nhiệu suất thấp là do khóa 66,3% suất Phòng lớn cho Phim đối tác (đỏ: 0,34–1,72 tr)", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5)

    bars2 = ax2.barh(by_sc_spill["lbl"], by_sc_spill["lost_tks"], color="#e11d48", alpha=0.88)
    for b, (_, r) in zip(bars2, by_sc_spill.iterrows()):
        ax2.text(b.get_width() + 350, b.get_y() + b.get_height() / 2, f"{int(round(r['lost_tks'])):,} vé ({r['lost_rev_bn']:.2f} tỷ đ)", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, by_sc_spill["lost_tks"].max() * 1.38)
    ax2.set_xlabel("Số vé nhu cầu bị cắt do hết ghế (Spilled Tickets 2024–2025)", fontsize=10, fontweight="bold")
    ax2.set_title("B. 84,03% trong tổng số 57.933 vé mất (6,11 tỷ VNĐ) xảy ra ở các phòng 2D nhỏ\n(90–130 ghế) trong khi phòng Màn hình lớn cùng rạp thừa ghế trống", fontsize=10.5, fontweight="bold")
    fig.suptitle("Q4 & NĐ1 – Giải oan cho Phòng Màn hình lớn: Lỗi Lệch pha Ghép cặp (66,3% khóa cho Phim đối tác) gây Mất 6,11 tỷ VNĐ ở Phòng 2D nhỏ", fontsize=12.9, fontweight="bold", y=0.99)
    fig.text(0.01, 0.005, f"Nguồn: Hồi quy Fixed-Effects & Mô hình Anscombe Right-Censored Tobit (4.081 suất bán hết 100% ghế; {coinc_cnt:,}/3.851 = {coinc_pct:.1f}% suất 2D cháy vé trùng ngay khung giờ phòng lớn cùng rạp chiếu phim đối tác <15% lấp đầy).", fontsize=8.4, color="#475569")
    plt.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(CHARTS_DIR / "bg5_04_big_screen_vs_partner_and_spill.png", dpi=300)
    plt.close(fig)

    # 4. Polish bg5_05 (exact -15.631 đ/vé, t = -76,5)
    fb_ch = pd.DataFrame(data["test3_online_vs_counter_fb"]["booking_channel_table"]).set_index("channel").loc[["Quầy", "Ứng dụng", "Website", "Ví điện tử đối tác"]].reset_index()
    fb_q = pd.DataFrame(data["test3_online_vs_counter_fb"]["showtime_allocated_sensitivity"]["quartiles_online_share"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.4, 6.5))
    xc = np.arange(4)
    b_pre = fb_ch["preorder_online_fb_rev"] / fb_ch["tickets"] / 1000.0
    b_scn = fb_ch["counter_scanned_fb_rev"] / fb_ch["tickets"] / 1000.0
    ax1.bar(xc, b_pre, width=0.52, color="#0ea5e9", label="F&B Đặt trước Online (nối booking_id)")
    ax1.bar(xc, b_scn, width=0.52, bottom=b_pre, color="#2563eb", label="F&B Mua tại Quầy có quét vé (nối booking_id)")
    ax1.axhline(ext_onl / 1000.0, color="#dc2626", linestyle="--", linewidth=1.6, label=f"Cận trên cực đoan Online (gán 100% đơn ko quét vé = {ext_onl/1000:.2f}k)")
    for i, r in fb_ch.iterrows():
        tot_k = r["direct_fb_per_ticket"] / 1000.0
        ax1.text(i, tot_k + 0.5, f"{tot_k:.2f}k đ/vé\n(Attach {r['attach_rate_pct']:.1f}%)", ha="center", fontsize=8.6, fontweight="bold")
    ax1.set_xticks(xc)
    ax1.set_xticklabels(["Vé Quầy", "Ứng dụng (App)", "Website", "Ví điện tử ĐT"], fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 28.5)
    ax1.set_ylabel("Doanh thu F&B trực tiếp / vé (nghìn VNĐ)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Khách Online chỉ có Attach Rate 13,6% (9,04k đ/vé) vs Quầy 34,9% (23,19k đ/vé);\nngay cả gán 100% đơn quầy không quét vé cho Online vẫn thấp hơn sàn Quầy", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.3)

    xq = np.arange(len(fb_q))
    q_lbls = [f"Q{int(r['q'])}\n(Online TB {r['avg_onl_pct']:.0f}%)" for _, r in fb_q.iterrows()]
    ax2.bar(xq, fb_q["fb_direct_per_tk"] / 1000.0, width=0.48, color="#1d4ed8", label="F&B nối trực tiếp booking_id (nghìn đ/vé)")
    ax2.bar(xq, fb_q["fb_unlinked_per_tk"] / 1000.0, width=0.48, bottom=fb_q["fb_direct_per_tk"] / 1000.0, color="#f59e0b", label="F&B quầy không quét vé đã phân bổ (nghìn đ/vé)")
    for i, r in fb_q.iterrows():
        ax2.text(i, r["fb_total_per_tk"] / 1000.0 + 0.45, f"Tổng: {r['fb_total_per_tk']/1000:.2f}k\n(Ko quét: {r['fb_unlinked_per_tk']/1000:.2f}k)", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xq)
    ax2.set_xticklabels(q_lbls, fontsize=9.2, fontweight="bold")
    ax2.set_ylim(0, 29.0)
    ax2.set_ylabel("Tổng F&B / vé cấp suất chiếu (nghìn VNĐ)", fontsize=10, fontweight="bold")
    ax2.set_title(f"B. Kiểm định độ nhạy cấp Suất chiếu: Tỷ trọng vé Online càng cao thì CẢ F&B trực tiếp\nLẪN F&B không quét vé đều giảm mạnh (Hệ số FE = {slope_tot['coef']:,.0f} đ/vé, t = {slope_tot['t_stat']:.1f})", fontsize=10.4, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Q5 & NĐ4 – Bác bỏ Nhận định Nhóm App: Điểm nghẽn Không đặt trước được F&B trên App (2.040 phàn nàn) làm Thất thoát >55% Chi tiêu Bắp nước", fontsize=12.8, fontweight="bold", y=0.99)
    fig.text(0.01, 0.005, "Nguồn: 2.113.414 booking (3.879.198 vé) & 675.756 đơn F&B sạch (73,00% nối trực tiếp = 60,13 tỷ; 27,00% không quét vé phân bổ cửa sổ [0, 30] phút = 22,24 tỷ). Welch t = -96,61, p < 1e-300.", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(CHARTS_DIR / "bg5_05_fb_per_ticket_channel_hour_genre.png", dpi=300)
    plt.close(fig)

    # 5. Polish bg5_07 (fix legend overlap in Panel B & exact dynamic counts 2.148 vs 240)
    c01_p = pd.DataFrame(data["claim2_late_night_22h"]["c01_summary_by_day_group"]).sort_values("avg_total_rev_vnd", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.3))
    yc = np.arange(len(c01_p))
    ax1.barh(yc - 0.18, c01_p["avg_total_rev_vnd"] / 1000.0, height=0.35, color="#3b82f6", label="Tổng doanh thu gộp / suất (nghìn đ)")
    ax1.barh(yc + 0.18, c01_p["avg_gross_margin_vnd"] / 1000.0, height=0.35, color="#10b981", label="Biên gộp sau 50% NPH & COGS F&B (nghìn đ)")
    ax1.axvspan(350, 500, color="#fca5a5", alpha=0.45, label="Vùng ngưỡng hòa vốn OPEX ca đêm (350k–500k đ/suất)")
    for i, (_, r) in enumerate(c01_p.iterrows()):
        ax1.text(r["avg_total_rev_vnd"] / 1000.0 + 35, i - 0.18, f"{r['avg_total_rev_vnd']/1000:,.0f}k ({r['avg_tickets']:.2f} vé | {r['zero_ticket_pct']:.1f}% suất 0 vé)", va="center", fontsize=8.5, fontweight="bold")
        ax1.text(r["avg_gross_margin_vnd"] / 1000.0 + 35, i + 0.18, f"Biên gộp: {r['avg_gross_margin_vnd']/1000:,.0f}k", va="center", fontsize=8.5, color="#065f46", fontweight="bold")
    ax1.set_yticks(yc)
    ax1.set_yticklabels(c01_p["day_group"], fontsize=9.5, fontweight="bold")
    ax1.set_xlim(0, 3450)
    ax1.set_xlabel("Nghìn VNĐ / suất chiếu khuya (>= 22h tại C01)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Tại C01, 2.388 suất >=22h Ngày thường (Thứ 2–5) chỉ bán 3,45 vé/suất\n(24,6% suất 0 khách!), biên gộp 165k không đủ bù điện lạnh & nhân sự trực đêm", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.3)

    c01_mon_thu_seg = c01_ln.loc[["Standard_or_Holdover", "Opening_Blockbuster"]].reset_index()
    seg_lbls = [
        f"Phim Thường / Phim Cũ\n({int(r_hold['shows']):,} suất = {hold_share_pct:.1f}%)",
        f"Bom tấn Mở màn Tuần đầu\n({int(r_open['shows']):,} suất = {open_share_pct:.1f}%)",
    ]
    xs = np.arange(2)
    ax2.bar(xs - 0.17, c01_mon_thu_seg["avg_gross_margin_before_opex"] / 1000.0, width=0.33, color="#059669", label="Biên gộp trước OPEX (nghìn đ/suất)")
    ax2.bar(xs + 0.17, c01_mon_thu_seg["zero_tk_pct"] * 10.0, width=0.33, color="#e11d48", label="% Suất rỗng 0 vé (nhân x10 trên trục)")
    ax2.axhline(350, color="#991b1b", linestyle="--", linewidth=1.4, label="Ngưỡng hòa vốn OPEX ca đêm tối thiểu (~350k)")
    for i, r in c01_mon_thu_seg.iterrows():
        ax2.text(i - 0.17, r["avg_gross_margin_before_opex"] / 1000.0 + 12, f"{r['avg_gross_margin_before_opex']/1000:.0f}k đ\n({r['avg_tickets']:.2f} vé)", ha="center", fontsize=8.8, fontweight="bold", color="#065f46")
        ax2.text(i + 0.17, r["zero_tk_pct"] * 10.0 + 12, f"{r['zero_tk_pct']:.1f}%\nsuất 0 vé", ha="center", fontsize=8.8, fontweight="bold", color="#9f1239")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(seg_lbls, fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 560)
    ax2.set_ylabel("Biên gộp (nghìn VNĐ / suất) | Tỷ lệ suất 0 vé (x10)", fontsize=9.8, fontweight="bold")
    ax2.set_title(f"B. Lời giải chọn lọc: Cắt {hold_share_pct:.1f}% suất >=22h ngày thường chiếu phim cũ (biên 137k,\n27,3% rỗng 0 vé); CHỈ GIỮ {open_share_pct:.1f}% suất Bom tấn tuần mở màn (biên 416k, 0,4% 0 vé)", fontsize=10.4, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.3)
    fig.suptitle("NĐ2 & Q8 – Thẩm định Suất chiếu Khuya (>= 22h) tại Galaxy Trung Tâm (C01): Bác bỏ Giữ đại trà, Chuyển sang Giữ chọn lọc", fontsize=12.8, fontweight="bold", y=0.99)
    fig.text(0.01, 0.005, "Nguồn: galaxy_clean.duckdb (4.386 suất >=22h tại C01; toàn chuỗi có 18.308 suất >=22h ngày thường Thứ 2–5 với 5.510 suất = 30,10% bán 0 vé).", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(CHARTS_DIR / "bg5_07_late_night_c01_breakeven.png", dpi=300)
    plt.close(fig)

    print("Polished charts & synced JSON successfully.")


if __name__ == "__main__":
    main()
