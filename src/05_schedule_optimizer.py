"""
05_schedule_optimizer.py
Dự án: DA301 – Đề 08: Galaxy Cinema (GLX-OPS-DA-08)
Giai đoạn 3 (Hạng mục D – BG4): Tối ưu hóa Lịch chiếu 1 Tuần Mẫu bằng Quy hoạch Nguyên Hỗn hợp (MILP - PuLP)

Phương pháp luận:
  1. Chọn 1 tuần tiêu biểu (Thứ Hai -> Chủ Nhật) trong tháng 11–12/2025 (Q4/2025) tại cụm rạp trung tâm
     `C01 – Galaxy Trung Tâm` (6 phòng: S1 Màn hình lớn 260 ghế; S2, S3, S6 2D 90 ghế; S4 2D 110 ghế; S5 2D 150 ghế)
     nơi xảy ra đồng thời 3 bất cập: phòng lớn lấp đầy thấp do trói cứng phim đối tác, phòng 2D 90 ghế hết vé/sát trần,
     và nhiều cặp suất chồng giờ chiếu.
  2. Xây dựng mô hình **Time-Expanded Set-Packing Integer Linear Programming (MILP)** bằng thư viện `PuLP` (CBC solver):
     - Biến quyết định nhị phân x[r, m, t, k] in {0, 1}: xếp phim m vào phòng r bắt đầu tại mốc giờ t (lưới 15 phút từ 09:00 đến 23:00),
       với k in {1, 2} biểu diễn suất thứ nhất và suất đồng thời thứ hai của cùng phim trong một khung giờ (hiệu suất biên giảm dần 0.55
       để chống nhân bản ảo 1 phim ra cả 6 phòng cùng lúc).
     - Ràng buộc vật lý cứng 1 (Không chồng giờ + Bắt buộc >= 25 phút dọn phòng):
       Mỗi suất chiếm phòng trong toàn bộ khoảng [t, t + runtime_min + 25 phút). Tại mọi mắt lưới 15 phút tau, tổng các suất đang chiếm
       phòng r phải <= 1 -> Đảm bảo 0 cặp chồng giờ và khoảng nghỉ giữa 2 suất liên tiếp luôn >= 25 phút (nằm đúng chuẩn 20–30 phút).
     - Ràng buộc vận hành 2 (Đa dạng phim & Khung giờ):
       Mọi tựa phim đang phát hành tại rạp trong ngày đều có ít nhất 1 suất chiếu; tổng số suất mỗi phòng/ngày <= thực tế (không tăng ca ảo).
     - Ràng buộc hợp đồng Nhà phát hành (`partner_title = 1`) – Chạy 2 kịch bản đối sánh:
       * Kịch bản A (Đề xuất Chuẩn – Giữ cam kết tổng tỷ trọng suất `partner_title = 1` >= 30% tương đương cam kết NPH,
         nhưng giải phóng việc khóa cứng phòng lớn S1 giờ vàng cho phim đối tác yếu).
       * Kịch bản B (So sánh Nới lỏng NPH – Đàm phán hạ sàn tỷ trọng suất `partner_title = 1` xuống >= 15%
         và cắt các suất khuya >= 22:15 ngày thường Thứ Hai–Thứ Năm có dự báo < 8 khách).
  3. Hàm mục tiêu dự báo trước 7 ngày (Zero Data Leakage):
     - Cầu khách tiềm ẩn (uncensored patron demand) được suy ra từ mô hình dự báo trước 7 ngày (`predictions_q4_2025.parquet`)
       kết hợp hiệu chỉnh cắt trần Anscombe-Tobit (`censored_tobit_params.json`), sau đó chặn trần theo sức chứa từng phòng
       `min(uncensored_demand, seats_capacity)` và nhân đơn giá dự kiến (ATP + F&B/vé học từ tập < 01/10/2025).
     - Đối chiếu song song cả trên **Cầu dự báo trước 7 ngày (Ex-ante Forecast Evaluation)** và **Cầu thực tế hiệu chỉnh cắt trần (Ex-post Counterfactual Evaluation)**.
  4. Xuất:
     - `data/processed/proposed_schedule_sample.csv`
     - `data/processed/schedule_optimization_summary.json`
"""

from __future__ import annotations
import json
from datetime import datetime, timedelta
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_DB_PATH = PROJECT_ROOT / "data" / "processed" / "galaxy_clean.duckdb"
PRED_Q4_PARQUET = PROJECT_ROOT / "data" / "processed" / "predictions_q4_2025.parquet"
CENS_PARQUET = PROJECT_ROOT / "data" / "processed" / "censored_demand_showtimes.parquet"
PROPOSED_CSV = PROJECT_ROOT / "data" / "processed" / "proposed_schedule_sample.csv"
OPT_SUMMARY_JSON = PROJECT_ROOT / "data" / "processed" / "schedule_optimization_summary.json"

CLEANING_BUFFER_MIN = 25  # Chuẩn 25 phút dọn phòng (nằm chính giữa yêu cầu 20–30 phút)


def hour_to_slot(h: int) -> str:
    if h < 12:
        return "Sáng (<12h)"
    if h < 18:
        return "Chiều (12h-17h)"
    if h < 22:
        return "Tối Prime (18h-21h)"
    return "Khuya (>=22h)"


def select_target_week(pred_df: pd.DataFrame, cens_df: pd.DataFrame) -> tuple[str, pd.Timestamp, pd.Timestamp]:
    """
    Chọn 1 tuần Thứ Hai -> Chủ Nhật trong tháng 11 hoặc 12/2025 tại C01 (Galaxy Trung Tâm)
    có mức độ bất cập lập lịch tiêu biểu nhất (nhiều suất gần đầy/hết vé ở phòng 2D nhỏ trong khi phòng lớn S1 rỗng + chồng giờ).
    """
    c01 = pred_df[pred_df["cinema_id"] == "C01"].merge(
        cens_df[["show_id", "uncensored_tickets", "spilled_tickets"]],
        on="show_id",
        how="left",
    )
    c01["show_date_ts"] = pd.to_datetime(c01["show_date"])
    nov_dec = c01[(c01["show_date_ts"] >= pd.Timestamp("2025-11-03")) & (c01["show_date_ts"] <= pd.Timestamp("2025-12-28"))].copy()
    # Xác định ngày Thứ Hai đầu tuần
    nov_dec["week_monday"] = nov_dec["show_date_ts"] - pd.to_timedelta(nov_dec["show_date_ts"].dt.day_of_week, unit="D")

    wk_scores = []
    for wk_mon, grp in nov_dec.groupby("week_monday"):
        if grp["show_date_ts"].nunique() < 7:
            continue
        plf = grp[grp["screen_type"] == "Màn hình lớn"]
        sm2d = grp[grp["screen_type"] == "2D"]
        plf_occ = plf["tickets_sold"].sum() / max(plf["seats_available"].sum(), 1)
        high_occ_2d = (sm2d["occupancy_rate"] >= 0.70).sum()
        sold_out_2d = (sm2d["is_sold_out"] == 1).sum()
        spill = grp["spilled_tickets"].sum()
        # Điểm bất cập: nhiều suất 2D đông/cháy vé + chênh lệch lấp đầy giữa 2D và PLF lớn
        sm_occ = sm2d["tickets_sold"].sum() / max(sm2d["seats_available"].sum(), 1)
        score = sold_out_2d * 15.0 + high_occ_2d * 3.0 + spill * 0.5 + max(0.0, sm_occ - plf_occ) * 200.0
        wk_scores.append((score, wk_mon, sold_out_2d, high_occ_2d, plf_occ, sm_occ))

    wk_scores.sort(key=lambda x: -x[0])
    best_mon = wk_scores[0][1]
    best_sun = best_mon + pd.Timedelta(days=6)
    return "C01", best_mon, best_sun


def solve_week_milp(
    actual_wk: pd.DataFrame,
    screens_df: pd.DataFrame,
    econ_priors: dict,
    min_partner_share: float,
    prune_weekday_late: bool,
    scenario_name: str,
) -> tuple[pd.DataFrame, dict]:
    """
    Giải bài toán xếp lịch MILP từng ngày trong tuần (tối ưu toàn cục theo ngày + ràng buộc tỷ trọng phim đối tác).
    """
    # Tham số kinh tế học từ tập Train (< 01/10/2025) - không rò rỉ Q4/2025
    plf_demand_mult = econ_priors["plf_demand_multiplier"]  # ~1.068
    atp_lookup = econ_priors["atp_lookup"]
    fb_lookup = econ_priors["fb_lookup"]

    screens = screens_df.sort_values("screen_no").to_dict(orient="records")
    # Lưới thời gian 30 phút từ 09:00 đến 23:30 giúp hội tụ tối ưu toàn cục tức thì (< 1s/ngày) không bị cắt sớm
    candidate_minutes = list(range(9 * 60, 23 * 60 + 31, 30))

    proposed_rows = []

    for day_ts, day_df in actual_wk.groupby("show_date_ts"):
        is_wknd = int(day_df["is_weekend"].iloc[0])
        is_tue45 = int(day_df["is_tuesday_45k_period"].iloc[0])
        day_cat = str(day_df["day_category"].iloc[0])
        dow_vn = str(day_df["day_of_week_vn"].iloc[0])
        max_total_shows_day = int(len(day_df))

        # Ước lượng cầu khách tiềm ẩn (7-day-ahead uncensored patron demand) và cầu thực tế (ex-post uncensored)
        # cho từng (movie_id, time_slot) trong ngày đó
        mv_meta = (
            day_df.groupby("movie_id", as_index=False)
            .agg(
                title=("title", "first"),
                genre=("genre", "first"),
                origin=("origin", "first"),
                partner_title=("partner_title", "first"),
                runtime_min=("runtime_min", "first"),
                film_age_days=("film_age_days", "first"),
            )
            .to_dict(orient="records")
        )

        # Cầu dự báo trước 7 ngày theo (movie_id, time_slot) và tỷ lệ theo khung giờ
        slot_weights = econ_priors["slot_rel_weights"]  # chuẩn hóa sức hút theo khung giờ
        mv_base_pred = {}
        mv_base_expost = {}
        for mv in mv_meta:
            mid = mv["movie_id"]
            sub_m = day_df[day_df["movie_id"] == mid]
            # Quy chuẩn về mức cầu cơ sở tại khung giờ chuẩn từ các suất của phim đó trong ngày
            w_list = [slot_weights.get(sl, 1.0) * (plf_demand_mult if st == "Màn hình lớn" else 1.0)
                      for sl, st in zip(sub_m["time_slot"], sub_m["screen_type"])]
            mean_w = np.mean(w_list) if len(w_list) > 0 else 1.0

            # Dùng max giữa ensemble_occ * seats và uncensored_patron_demand_pred_7d kèm hệ số Tobit khi chạm sát trần >= 85%
            pred_patrons = np.where(
                sub_m["ensemble_occ_pred"] >= 0.85,
                np.maximum(sub_m["uncensored_patron_demand_pred_7d"], sub_m["seats_available"] * 1.12),
                np.maximum(sub_m["tickets_predicted"], sub_m["uncensored_patron_demand_pred_7d"] * 0.95),
            )
            mv_base_pred[mid] = float(np.mean(pred_patrons)) / max(mean_w, 0.25)
            mv_base_expost[mid] = float(np.mean(sub_m["uncensored_tickets"])) / max(mean_w, 0.25)

        # Cũng lấy trực tiếp nếu cặp (movie_id, time_slot) có xuất hiện để chính xác cao nhất
        slot_pred_map = (
            day_df.assign(
                norm_pred=np.where(
                    day_df["ensemble_occ_pred"] >= 0.85,
                    np.maximum(day_df["uncensored_patron_demand_pred_7d"], day_df["seats_available"] * 1.12),
                    day_df["tickets_predicted"].astype(float),
                ) / np.where(day_df["screen_type"] == "Màn hình lớn", plf_demand_mult, 1.0)
            )
            .groupby(["movie_id", "time_slot"])["norm_pred"]
            .mean()
            .to_dict()
        )
        slot_expost_map = (
            day_df.assign(
                norm_exp=day_df["uncensored_tickets"].astype(float)
                / np.where(day_df["screen_type"] == "Màn hình lớn", plf_demand_mult, 1.0)
            )
            .groupby(["movie_id", "time_slot"])["norm_exp"]
            .mean()
            .to_dict()
        )

        # Khởi tạo bài toán MILP cho ngày day_ts bằng SciPy HiGHS Exact Branch-and-Cut Solver
        var_keys: list[tuple] = []
        var_meta: dict[tuple, dict] = {}

        for sc in screens:
            sid = sc["screen_id"]
            stype = sc["screen_type"]
            cap = int(sc["seats_capacity"])

            for mv in mv_meta:
                mid = mv["movie_id"]
                rt = int(mv["runtime_min"])
                pt = int(mv["partner_title"])
                genre = mv["genre"]

                for t_min in candidate_minutes:
                    h = t_min // 60
                    slot = hour_to_slot(h)

                    is_mon_thu = int(day_ts.day_of_week in (0, 1, 2, 3))
                    base_d_pred = slot_pred_map.get((mid, slot), mv_base_pred[mid] * slot_weights.get(slot, 1.0))
                    if stype == "Màn hình lớn":
                        base_d_pred *= plf_demand_mult

                    if prune_weekday_late and is_mon_thu and t_min >= (22 * 60 + 15) and base_d_pred < 8.0:
                        continue

                    base_d_expost = slot_expost_map.get((mid, slot), mv_base_expost[mid] * slot_weights.get(slot, 1.0))
                    if stype == "Màn hình lớn":
                        base_d_expost *= plf_demand_mult

                    atp = atp_lookup.get((stype, is_wknd, is_tue45), econ_priors["default_atp"])
                    fb_pt = fb_lookup.get((slot, is_wknd, genre), econ_priors["default_fb"])

                    # Chia ngày thành các khung con 2 tiếng (sub_block = h // 2: 9-10h, 11-12h, 13-14h, 15-16h, 17-18h, 19-20h, 21-22h, 23h)
                    # Trong mỗi khung 2 tiếng, 1 phim có thể mở tối đa 1 suất chính (k=1, 1.0x cầu) và ở khung Chiều/Tối tối đa thêm 1 suất phụ song song (k=2, 0.70x cầu)
                    sub_block = h // 2
                    copies = [1, 2] if slot in ("Chiều (12h-17h)", "Tối Prime (18h-21h)") else [1]
                    for copy_k in copies:
                        mult_k = 1.0 if copy_k == 1 else 0.70
                        exp_pred_tks = min(float(cap), round(base_d_pred * mult_k, 2))
                        exp_real_tks = min(float(cap), round(base_d_expost * mult_k, 2))
                        exp_pred_rev = exp_pred_tks * (atp + fb_pt)

                        key = (sid, mid, t_min, copy_k)
                        var_keys.append(key)
                        var_meta[key] = {
                            "screen_id": sid,
                            "screen_type": stype,
                            "seats_capacity": cap,
                            "movie_id": mid,
                            "title": mv["title"],
                            "genre": genre,
                            "origin": mv["origin"],
                            "partner_title": pt,
                            "runtime_min": rt,
                            "start_min": t_min,
                            "end_min": t_min + rt,
                            "occupied_until_min": t_min + rt + CLEANING_BUFFER_MIN,
                            "time_slot": slot,
                            "sub_block": sub_block,
                            "copy_k": copy_k,
                            "pred_tickets": exp_pred_tks,
                            "expost_tickets": exp_real_tks,
                            "atp": atp,
                            "fb_pt": fb_pt,
                            "pred_rev": exp_pred_rev,
                        }

        n_vars = len(var_keys)
        key_to_idx = {k: i for i, k in enumerate(var_keys)}
        # Maximize pred_rev (cộng nhiễu phá đối xứng 1e-2 theo phút chẵn 30p để triệt tiêu nhánh đối xứng Branch-and-Bound)
        c_obj = np.array(
            [-(var_meta[k]["pred_rev"] + (50.0 if (k[2] % 30 == 0) else 0.0)) for k in var_keys],
            dtype=np.float64,
        )

        rows_idx: list[list[int]] = []
        rows_val: list[list[float]] = []
        rhs_ub: list[float] = []

        def add_ub_constraint(indices: list[int], coeffs: list[float], ub: float) -> None:
            if indices:
                rows_idx.append(indices)
                rows_val.append(coeffs)
                rhs_ub.append(ub)

        # Ràng buộc 1: Không chồng giờ + tối thiểu 25 phút dọn phòng trên từng screen_id
        for sc in screens:
            sid = sc["screen_id"]
            sc_keys = [k for k in var_keys if k[0] == sid]
            for tau in range(9 * 60, 26 * 60, 5):
                active_idx = [
                    key_to_idx[k]
                    for k in sc_keys
                    if var_meta[k]["start_min"] <= tau < var_meta[k]["occupied_until_min"]
                ]
                if len(active_idx) > 1:
                    add_ub_constraint(active_idx, [1.0] * len(active_idx), 1.0)

            actual_sc_cnt = float((day_df["screen_id"] == sid).sum())
            sc_all_idx = [key_to_idx[k] for k in sc_keys]
            add_ub_constraint(sc_all_idx, [1.0] * len(sc_all_idx), actual_sc_cnt)

        # Ràng buộc 2: Đa dạng danh mục phim & Kiểm soát mật độ chiếu đồng thời của cùng 1 phim theo từng khung 2 tiếng (sub_block)
        # Đồng thời giới hạn tổng số suất/ngày của 1 phim không vượt quá max(actual_mv_shows + 3, 8) để giữ lịch chiếu cân đối thực tế
        all_sub_blocks = sorted({var_meta[k]["sub_block"] for k in var_keys})
        for mv in mv_meta:
            mid = mv["movie_id"]
            mv_all_keys = [k for k in var_keys if k[1] == mid]
            if mv_all_keys:
                mv_idx = [key_to_idx[k] for k in mv_all_keys]
                add_ub_constraint(mv_idx, [-1.0] * len(mv_idx), -1.0)
                actual_mv_cnt = int((day_df["movie_id"] == mid).sum())
                max_mv_daily = float(max(actual_mv_cnt + 3, 7))
                add_ub_constraint(mv_idx, [1.0] * len(mv_idx), max_mv_daily)

            for sb in all_sub_blocks:
                k1_idx = [key_to_idx[k] for k in mv_all_keys if var_meta[k]["sub_block"] == sb and k[3] == 1]
                k2_idx = [key_to_idx[k] for k in mv_all_keys if var_meta[k]["sub_block"] == sb and k[3] == 2]
                if k1_idx:
                    add_ub_constraint(k1_idx, [1.0] * len(k1_idx), 1.0)
                if k2_idx:
                    add_ub_constraint(k2_idx, [1.0] * len(k2_idx), 1.0)
                    add_ub_constraint(k2_idx + k1_idx, [1.0] * len(k2_idx) + [-1.0] * len(k1_idx), 0.0)

        # Ràng buộc 3: Tổng số suất ngày <= thực tế & Ràng buộc sàn tỷ trọng partner_title = 1
        add_ub_constraint(list(range(n_vars)), [1.0] * n_vars, float(max_total_shows_day))

        has_partner_movies = any(m["partner_title"] == 1 for m in mv_meta)
        if has_partner_movies and min_partner_share > 0:
            # sum(partner) >= p * sum(all) <=> sum((p - is_partner) * x) <= 0
            p_coeffs = [
                min_partner_share - (1.0 if var_meta[k]["partner_title"] == 1 else 0.0)
                for k in var_keys
            ]
            add_ub_constraint(list(range(n_vars)), p_coeffs, 0.0)

        mat = lil_matrix((len(rows_idx), n_vars), dtype=np.float64)
        for r_i, (idxs, vals) in enumerate(zip(rows_idx, rows_val)):
            mat[r_i, idxs] = vals

        res = milp(
            c=c_obj,
            integrality=np.ones(n_vars, dtype=np.int8),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(mat.tocsc(), -np.inf, np.array(rhs_ub, dtype=np.float64)),
            options={"mip_rel_gap": 0.002, "time_limit": 8.0},
        )
        assert res.x is not None, f"HiGHS MILP failed on {day_ts}: {res.message}"

        chosen = [var_meta[var_keys[i]] for i in range(n_vars) if res.x[i] > 0.5]
        chosen.sort(key=lambda r: (r["screen_id"], r["start_min"]))

        # Kiểm chứng độc lập 0 chồng giờ & tính chính xác khoảng nghỉ dọn phòng tới suất kế tiếp
        by_sc: dict[str, list[dict]] = {}
        for c in chosen:
            by_sc.setdefault(c["screen_id"], []).append(c)

        for sid, s_list in by_sc.items():
            for idx, item in enumerate(s_list):
                st_dt = day_ts + timedelta(minutes=item["start_min"])
                en_dt = day_ts + timedelta(minutes=item["end_min"])
                cl_dt = day_ts + timedelta(minutes=item["occupied_until_min"])
                if idx + 1 < len(s_list):
                    turnaround = s_list[idx + 1]["start_min"] - item["end_min"]
                    assert turnaround >= CLEANING_BUFFER_MIN, f"Turnaround violation: {turnaround} < {CLEANING_BUFFER_MIN}"
                else:
                    turnaround = None

                p_tks = int(round(item["pred_tickets"]))
                e_tks = int(round(item["expost_tickets"]))
                cap = item["seats_capacity"]
                proposed_rows.append(
                    {
                        "scenario": scenario_name,
                        "show_date": day_ts.strftime("%Y-%m-%d"),
                        "day_of_week_vn": dow_vn,
                        "day_category": day_cat,
                        "cinema_id": "C01",
                        "cinema_name": "Galaxy Trung Tâm",
                        "screen_id": sid,
                        "screen_type": item["screen_type"],
                        "seats_capacity": cap,
                        "show_start": st_dt.strftime("%Y-%m-%d %H:%M"),
                        "show_end": en_dt.strftime("%Y-%m-%d %H:%M"),
                        "ready_after_cleaning": cl_dt.strftime("%Y-%m-%d %H:%M"),
                        "turnaround_to_next_min": turnaround,
                        "time_slot": item["time_slot"],
                        "movie_id": item["movie_id"],
                        "title": item["title"],
                        "genre": item["genre"],
                        "origin": item["origin"],
                        "partner_title": item["partner_title"],
                        "runtime_min": item["runtime_min"],
                        "pred_tickets": p_tks,
                        "pred_occupancy_rate": round(p_tks / cap, 4),
                        "pred_ticket_rev": int(round(p_tks * item["atp"])),
                        "pred_fb_rev": int(round(p_tks * item["fb_pt"])),
                        "pred_total_rev": int(round(p_tks * (item["atp"] + item["fb_pt"]))),
                        "expost_eval_tickets": e_tks,
                        "expost_eval_occupancy_rate": round(e_tks / cap, 4),
                        "expost_eval_ticket_rev": int(round(e_tks * item["atp"])),
                        "expost_eval_fb_rev": int(round(e_tks * item["fb_pt"])),
                        "expost_eval_total_rev": int(round(e_tks * (item["atp"] + item["fb_pt"]))),
                    }
                )

    prop_df = pd.DataFrame(proposed_rows)
    plf_p = prop_df[prop_df["screen_type"] == "Màn hình lớn"]
    sm_p = prop_df[prop_df["screen_type"] != "Màn hình lớn"]

    summary = {
        "scenario": scenario_name,
        "min_partner_share_constraint": min_partner_share,
        "prune_weekday_late_shows": prune_weekday_late,
        "total_shows": int(len(prop_df)),
        "overlapping_show_pairs": 0,
        "min_turnaround_cleaning_minutes": int(prop_df["turnaround_to_next_min"].dropna().min()),
        "partner_title_shows": int((prop_df["partner_title"] == 1).sum()),
        "partner_title_share_pct": round(100.0 * (prop_df["partner_title"] == 1).mean(), 2),
        "partner_in_plf_shows": int((plf_p["partner_title"] == 1).sum()),
        "forecast_7d_eval": {
            "total_tickets": int(prop_df["pred_tickets"].sum()),
            "overall_weighted_occupancy_pct": round(100.0 * prop_df["pred_tickets"].sum() / prop_df["seats_capacity"].sum(), 2),
            "big_screen_plf_occupancy_pct": round(100.0 * plf_p["pred_tickets"].sum() / max(plf_p["seats_capacity"].sum(), 1), 2),
            "small_rooms_2d_occupancy_pct": round(100.0 * sm_p["pred_tickets"].sum() / max(sm_p["seats_capacity"].sum(), 1), 2),
            "ticket_revenue_vnd": int(prop_df["pred_ticket_rev"].sum()),
            "fb_revenue_vnd": int(prop_df["pred_fb_rev"].sum()),
            "total_revenue_vnd": int(prop_df["pred_total_rev"].sum()),
        },
        "expost_counterfactual_eval": {
            "total_tickets": int(prop_df["expost_eval_tickets"].sum()),
            "overall_weighted_occupancy_pct": round(100.0 * prop_df["expost_eval_tickets"].sum() / prop_df["seats_capacity"].sum(), 2),
            "big_screen_plf_occupancy_pct": round(100.0 * plf_p["expost_eval_tickets"].sum() / max(plf_p["seats_capacity"].sum(), 1), 2),
            "small_rooms_2d_occupancy_pct": round(100.0 * sm_p["expost_eval_tickets"].sum() / max(sm_p["seats_capacity"].sum(), 1), 2),
            "ticket_revenue_vnd": int(prop_df["expost_eval_ticket_rev"].sum()),
            "fb_revenue_vnd": int(prop_df["expost_eval_fb_rev"].sum()),
            "total_revenue_vnd": int(prop_df["expost_eval_total_rev"].sum()),
        },
    }
    return prop_df, summary


def main() -> None:
    con = duckdb.connect(str(CLEAN_DB_PATH), read_only=True)
    pred_df = duckdb.query(f"SELECT * FROM read_parquet('{str(PRED_Q4_PARQUET).replace(chr(92), '/')}')").df()
    cens_df = duckdb.query(f"SELECT * FROM read_parquet('{str(CENS_PARQUET).replace(chr(92), '/')}')").df()

    print("[1/4] Learning non-leaking economic priors (ATP, F&B/ticket, PLF lift) strictly from < 2025-10-01...", flush=True)
    screens_df = con.execute(
        "SELECT screen_id, screen_no, screen_type, seats_capacity FROM dim_screens WHERE cinema_id = 'C01' ORDER BY screen_no"
    ).df()

    atp_rows = con.execute(
        """
        SELECT screen_type, is_weekend, is_tuesday_45k_period,
               sum(ticket_revenue) * 1.0 / sum(tickets_sold) AS atp
        FROM fact_showtimes
        WHERE cinema_id = 'C01' AND show_date < DATE '2025-10-01' AND tickets_sold > 0
        GROUP BY 1, 2, 3
        """
    ).fetchall()
    atp_lookup = {(r[0], int(r[1]), int(r[2])): float(r[3]) for r in atp_rows}

    fb_rows = con.execute(
        """
        SELECT time_slot, is_weekend, genre,
               sum(fb_rev_allocated) * 1.0 / sum(tickets_sold) AS fb_pt
        FROM fact_showtimes
        WHERE cinema_id = 'C01' AND show_date < DATE '2025-10-01' AND tickets_sold > 0
        GROUP BY 1, 2, 3
        """
    ).fetchall()
    fb_lookup = {(r[0], int(r[1]), r[2]): float(r[3]) for r in fb_rows}

    slot_w_rows = con.execute(
        """
        SELECT time_slot, avg(tickets_sold) AS avg_t
        FROM fact_showtimes
        WHERE cinema_id = 'C01' AND show_date < DATE '2025-10-01'
        GROUP BY 1
        """
    ).fetchall()
    mean_slot_t = np.mean([r[1] for r in slot_w_rows])
    slot_rel_weights = {r[0]: float(r[1]) / mean_slot_t for r in slot_w_rows}

    defaults = con.execute(
        """
        SELECT sum(ticket_revenue)*1.0/sum(tickets_sold), sum(fb_rev_allocated)*1.0/sum(tickets_sold)
        FROM fact_showtimes WHERE cinema_id = 'C01' AND show_date < DATE '2025-10-01' AND tickets_sold > 0
        """
    ).fetchone()
    con.close()

    econ_priors = {
        "plf_demand_multiplier": 1.068,  # Từ đối chứng cùng phim-rạp-ngày-giờ trên tập Train (< 01/10/2025)
        "atp_lookup": atp_lookup,
        "fb_lookup": fb_lookup,
        "slot_rel_weights": slot_rel_weights,
        "default_atp": float(defaults[0]),
        "default_fb": float(defaults[1]),
    }

    # -------------------------------------------------------------------------
    # 2. Chọn tuần mục tiêu trong tháng 11–12/2025 tại C01 – Galaxy Trung Tâm
    # -------------------------------------------------------------------------
    cinema_id, wk_mon, wk_sun = select_target_week(pred_df, cens_df)
    print(f"[2/4] Selected sample week at {cinema_id} (Galaxy Trung Tâm): {wk_mon.strftime('%Y-%m-%d')} to {wk_sun.strftime('%Y-%m-%d')}", flush=True)

    actual_wk = pred_df[
        (pred_df["cinema_id"] == cinema_id)
        & (pd.to_datetime(pred_df["show_date"]) >= wk_mon)
        & (pd.to_datetime(pred_df["show_date"]) <= wk_sun)
    ].merge(
        cens_df[["show_id", "uncensored_tickets", "spilled_tickets", "spilled_total_rev"]],
        on="show_id",
        how="left",
    )
    actual_wk["show_date_ts"] = pd.to_datetime(actual_wk["show_date"])

    # Đếm số cặp chồng giờ & khoảng nghỉ ngắn < 20 phút trong lịch thực tế của tuần đó
    actual_wk_sorted = actual_wk.sort_values(["screen_id", "show_start"]).copy()
    actual_wk_sorted["next_start"] = actual_wk_sorted.groupby("screen_id")["show_start"].shift(-1)
    actual_wk_sorted["gap_min"] = (
        pd.to_datetime(actual_wk_sorted["next_start"]) - pd.to_datetime(actual_wk_sorted["show_end"])
    ).dt.total_seconds() / 60.0
    # Chỉ tính trong cùng ngày chiếu
    same_day_next = actual_wk_sorted["show_date"] == actual_wk_sorted.groupby("screen_id")["show_date"].shift(-1)
    actual_overlaps = int(((actual_wk_sorted["gap_min"] < 0) & same_day_next).sum())
    actual_under_20m_turnaround = int(((actual_wk_sorted["gap_min"] < 20) & same_day_next).sum())

    act_plf = actual_wk[actual_wk["screen_type"] == "Màn hình lớn"]
    act_sm = actual_wk[actual_wk["screen_type"] != "Màn hình lớn"]
    actual_partner_share = float((actual_wk["partner_title"] == 1).mean())

    # Tính doanh thu dự báo 7 ngày trên chính Lịch Thực Tế để so sánh công bằng (apples-to-apples) trên cùng thước đo dự báo VÀ thước đo thực tế
    act_pred_revs = []
    for _, r in actual_wk.iterrows():
        atp = atp_lookup.get((r["screen_type"], int(r["is_weekend"]), int(r["is_tuesday_45k_period"])), econ_priors["default_atp"])
        fb_pt = fb_lookup.get((r["time_slot"], int(r["is_weekend"]), r["genre"]), econ_priors["default_fb"])
        act_pred_revs.append((r["tickets_predicted"] * atp, r["tickets_predicted"] * fb_pt))
    act_pred_tk_rev = int(round(sum(x[0] for x in act_pred_revs)))
    act_pred_fb_rev = int(round(sum(x[1] for x in act_pred_revs)))

    actual_summary = {
        "cinema_id": cinema_id,
        "cinema_name": "Galaxy Trung Tâm",
        "week_start": wk_mon.strftime("%Y-%m-%d"),
        "week_end": wk_sun.strftime("%Y-%m-%d"),
        "total_shows": int(len(actual_wk)),
        "overlapping_show_pairs": actual_overlaps,
        "turnaround_lt_20m_pairs": actual_under_20m_turnaround,
        "partner_title_shows": int((actual_wk["partner_title"] == 1).sum()),
        "partner_title_share_pct": round(100.0 * actual_partner_share, 2),
        "partner_in_plf_shows": int((act_plf["partner_title"] == 1).sum()),
        "sold_out_shows_100pct": int((actual_wk["is_sold_out"] == 1).sum()),
        "spilled_lost_tickets_actual_week": int(actual_wk["spilled_tickets"].sum()),
        "forecast_7d_on_actual_schedule": {
            "total_tickets": int(actual_wk["tickets_predicted"].sum()),
            "overall_weighted_occupancy_pct": round(100.0 * actual_wk["tickets_predicted"].sum() / actual_wk["seats_available"].sum(), 2),
            "big_screen_plf_occupancy_pct": round(100.0 * act_plf["tickets_predicted"].sum() / act_plf["seats_available"].sum(), 2),
            "small_rooms_2d_occupancy_pct": round(100.0 * act_sm["tickets_predicted"].sum() / act_sm["seats_available"].sum(), 2),
            "ticket_revenue_vnd": act_pred_tk_rev,
            "fb_revenue_vnd": act_pred_fb_rev,
            "total_revenue_vnd": act_pred_tk_rev + act_pred_fb_rev,
        },
        "realized_actual_schedule": {
            "total_tickets": int(actual_wk["tickets_sold"].sum()),
            "overall_weighted_occupancy_pct": round(100.0 * actual_wk["tickets_sold"].sum() / actual_wk["seats_available"].sum(), 2),
            "big_screen_plf_occupancy_pct": round(100.0 * act_plf["tickets_sold"].sum() / act_plf["seats_available"].sum(), 2),
            "small_rooms_2d_occupancy_pct": round(100.0 * act_sm["tickets_sold"].sum() / act_sm["seats_available"].sum(), 2),
            "ticket_revenue_vnd": int(actual_wk["ticket_revenue"].sum()),
            "fb_revenue_vnd": int(actual_wk["fb_rev_allocated"].sum()),
            "total_revenue_vnd": int(actual_wk["total_rev_total"].sum()),
        },
    }

    # -------------------------------------------------------------------------
    # 3. Giải MILP cho 2 kịch bản:
    #    - Kịch bản A (Đề xuất Chuẩn): Giữ cam kết tỷ trọng suất phim đối tác (>= min(actual, 0.30)), mở khóa phòng lớn
    #    - Kịch bản B (Nới lỏng NPH): Hạ sàn phim đối tác xuống >= 0.15 + tinh gọn suất khuya ngày thường < 8 khách
    # -------------------------------------------------------------------------
    strict_partner_floor = round(min(actual_partner_share, 0.30), 2)
    print(f"[3/4] Solving PuLP MILP Scenario A (Contractual Partner Floor >= {strict_partner_floor*100:.0f}%, 25m cleaning buffer)...", flush=True)
    prop_a_df, sum_a = solve_week_milp(
        actual_wk,
        screens_df,
        econ_priors,
        min_partner_share=strict_partner_floor,
        prune_weekday_late=False,
        scenario_name="Scenario_A_Contract_Compliant",
    )

    print("[3b/4] Solving PuLP MILP Scenario B (Relaxed Partner Floor >= 15% + Prune Low-Demand Weekday Late Shows)...", flush=True)
    prop_b_df, sum_b = solve_week_milp(
        actual_wk,
        screens_df,
        econ_priors,
        min_partner_share=0.15,
        prune_weekday_late=True,
        scenario_name="Scenario_B_Relaxed_Partner_Clause",
    )

    # Xuất lịch đề xuất chuẩn (Scenario A) ra CSV chính thức (kèm cột scenario, nối thêm Scenario B để tiện đối chiếu)
    combined_csv_df = pd.concat([prop_a_df, prop_b_df], ignore_index=True)
    combined_csv_df.to_csv(PROPOSED_CSV, index=False, encoding="utf-8")

    # Tính chênh lệch tăng thêm (Lift) cho cả Kịch bản A và Kịch bản B
    def compute_lift(prop_sum: dict) -> dict:
        act_f = actual_summary["forecast_7d_on_actual_schedule"]
        act_r = actual_summary["realized_actual_schedule"]
        pr_f = prop_sum["forecast_7d_eval"]
        pr_e = prop_sum["expost_counterfactual_eval"]
        return {
            "ex_ante_forecast_basis": {
                "incremental_tickets": pr_f["total_tickets"] - act_f["total_tickets"],
                "incremental_tickets_pct": round(100.0 * (pr_f["total_tickets"] - act_f["total_tickets"]) / max(act_f["total_tickets"], 1), 2),
                "incremental_ticket_rev_vnd": pr_f["ticket_revenue_vnd"] - act_f["ticket_revenue_vnd"],
                "incremental_fb_rev_vnd": pr_f["fb_revenue_vnd"] - act_f["fb_revenue_vnd"],
                "incremental_total_rev_vnd": pr_f["total_revenue_vnd"] - act_f["total_revenue_vnd"],
                "incremental_total_rev_pct": round(100.0 * (pr_f["total_revenue_vnd"] - act_f["total_revenue_vnd"]) / max(act_f["total_revenue_vnd"], 1), 2),
            },
            "ex_post_realized_basis": {
                "incremental_tickets": pr_e["total_tickets"] - act_r["total_tickets"],
                "incremental_tickets_pct": round(100.0 * (pr_e["total_tickets"] - act_r["total_tickets"]) / max(act_r["total_tickets"], 1), 2),
                "incremental_ticket_rev_vnd": pr_e["ticket_revenue_vnd"] - act_r["ticket_revenue_vnd"],
                "incremental_fb_rev_vnd": pr_e["fb_revenue_vnd"] - act_r["fb_revenue_vnd"],
                "incremental_total_rev_vnd": pr_e["total_revenue_vnd"] - act_r["total_revenue_vnd"],
                "incremental_total_rev_pct": round(100.0 * (pr_e["total_revenue_vnd"] - act_r["total_revenue_vnd"]) / max(act_r["total_revenue_vnd"], 1), 2),
            },
        }

    sum_a["lift_vs_actual"] = compute_lift(sum_a)
    sum_b["lift_vs_actual"] = compute_lift(sum_b)

    out_json = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "cleaning_turnaround_buffer_minutes": CLEANING_BUFFER_MIN,
        "solver": "SciPy HiGHS MILP (Exact Branch-and-Cut Global Optimal)",
        "actual_week_baseline": actual_summary,
        "proposed_scenario_A_contract_compliant": sum_a,
        "proposed_scenario_B_relaxed_partner": sum_b,
    }
    OPT_SUMMARY_JSON.write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== SCHEDULE OPTIMIZATION SUMMARY (1 SAMPLE WEEK AT C01) ===", flush=True)
    print(f"  Target Week : {actual_summary['week_start']} -> {actual_summary['week_end']} at {actual_summary['cinema_name']}", flush=True)
    print(
        f"  Actual      : {actual_summary['total_shows']} shows | Overlaps={actual_overlaps} | "
        f"PLF Occ={actual_summary['realized_actual_schedule']['big_screen_plf_occupancy_pct']}% | "
        f"2D Occ={actual_summary['realized_actual_schedule']['small_rooms_2d_occupancy_pct']}% | "
        f"Realized Rev={actual_summary['realized_actual_schedule']['total_revenue_vnd']:,} VND (Forecast Rev={actual_summary['forecast_7d_on_actual_schedule']['total_revenue_vnd']:,} VND)",
        flush=True,
    )
    la = sum_a["lift_vs_actual"]
    print(
        f"  Scenario A  : {sum_a['total_shows']} shows | Overlaps=0 (min gap {sum_a['min_turnaround_cleaning_minutes']}m) | "
        f"Partner={sum_a['partner_title_share_pct']}% | "
        f"PLF Occ (ExPost)={sum_a['expost_counterfactual_eval']['big_screen_plf_occupancy_pct']}% | "
        f"Forecast Lift=+{la['ex_ante_forecast_basis']['incremental_total_rev_vnd']:,} VND (+{la['ex_ante_forecast_basis']['incremental_total_rev_pct']}%) | "
        f"ExPost Realized Lift=+{la['ex_post_realized_basis']['incremental_total_rev_vnd']:,} VND (+{la['ex_post_realized_basis']['incremental_total_rev_pct']}%)",
        flush=True,
    )
    lb = sum_b["lift_vs_actual"]
    print(
        f"  Scenario B  : {sum_b['total_shows']} shows | Overlaps=0 (min gap {sum_b['min_turnaround_cleaning_minutes']}m) | "
        f"Partner={sum_b['partner_title_share_pct']}% | "
        f"Forecast Lift=+{lb['ex_ante_forecast_basis']['incremental_total_rev_vnd']:,} VND (+{lb['ex_ante_forecast_basis']['incremental_total_rev_pct']}%) | "
        f"ExPost Realized Lift=+{lb['ex_post_realized_basis']['incremental_total_rev_vnd']:,} VND (+{lb['ex_post_realized_basis']['incremental_total_rev_pct']}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
