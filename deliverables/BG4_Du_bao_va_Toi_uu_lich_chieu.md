# BG4 – Báo cáo Dự báo Tỷ lệ Lấp đầy Trước 7 Ngày, Nhu cầu Bị Cắt & Tối ưu Hóa Lịch Chiếu
**Dự án:** DA301 – Đề 08: Galaxy Cinema (`GLX-OPS-DA-08`)  
**Mã nguồn thực thi:**
- Dự báo trước 7 ngày: `src/03_forecasting_models.py` $\rightarrow$ `models/*.joblib` & `data/processed/predictions_q4_2025.parquet`
- Nhu cầu bị cắt (`Censored Demand`): `src/04_censored_demand.py` $\rightarrow$ `data/processed/censored_demand_showtimes.parquet`
- Tối ưu hóa lịch chiếu tuần (`MILP`): `src/05_schedule_optimizer.py` $\rightarrow$ `data/processed/proposed_schedule_sample.csv`
- Minh họa biểu đồ `300 DPI`: `src/05b_plot_bg4_charts.py` $\rightarrow$ `deliverables/charts/bg4_01..04_*.png`

---

## 1. Thiết kế Chống Rò rỉ Dữ liệu Nghiêm ngặt (Strict Anti-Leakage Architecture)

> [!IMPORTANT]
> Toàn bộ pipeline dự báo tuân thủ 3 chốt chặn kỹ thuật bắt buộc của bài toán lập lịch trước 1 tuần:
> 1. **Khóa cứng Tập Holdout Quý 4/2025 (`01/10/2025 – 31/12/2025`, `27.495` suất chiếu):** Hoàn toàn không sử dụng dữ liệu Q4/2025 trong quá trình khảo sát, tạo đặc trưng, chọn biến hay tinh chỉnh siêu tham số; chỉ mở ra đánh giá **đúng 1 lần duy nhất (Single-Shot Evaluation)** sau khi chốt mô hình trên tập Validation.
> 2. **Kiểm định trượt theo thời gian (Rolling-Origin TimeSeriesSplit) trên tập `< 01/10/2025` (`191.522` suất):**
>    - `Fold 1`: Train `01/01/2024 – 31/12/2024` (`109.673` suất) $\rightarrow$ Validate `Q1/2025` (`27.008` suất)
>    - `Fold 2`: Train `01/01/2024 – 31/03/2025` (`136.681` suất) $\rightarrow$ Validate `Q2/2025` (`27.290` suất)
>    - `Fold 3`: Train `01/01/2024 – 30/06/2025` (`163.971` suất) $\rightarrow$ Validate `Q3/2025` (`27.551` suất)
> 3. **Ràng buộc độ trễ `>= 7 ngày` (`past_show_date <= show_date - 7 days`):** Mọi biến trễ/trượt (`lag/rolling`) đều được tính qua thuật toán `Prefix-Sum + Backward merge_asof` với mốc cắt cứng `upper_ts = show_date - 7 days`, kèm câu lệnh kiểm định tự động `assert min_observed_lag >= 7` trên từng nhóm biến. **Tuyệt đối không dùng số vé đặt trước (`booking_ts`) của suất mục tiêu.**

### Hệ thống 68 Đặc trưng Dự báo Trước 7 Ngày (`12` biến phân loại + `56` biến định lượng)
- **Nhóm 1 – Thuộc tính tĩnh Rạp – Phòng – Phim – Lịch VN (`29` biến):** `cinema_id`, `city`, `cinema_open_year`, `screen_id`, `screen_no`, `screen_type`, `format`, `seats_available`, `inv_seats` ($100 / \text{seats}$), `base_price`, `genre`, `origin`, `age_rating`, `distributor`, `partner_title`, `runtime_min`, `show_hour`, `show_minute`, `time_slot`, `day_of_week`, `show_month`, `is_weekend`, `is_tuesday`, `is_tuesday_45k_period`, `is_2d_tue_45k`, `holiday_type`, `day_category`, `is_summer`, `film_age_days`, `film_age_weeks`, `is_opening_week`.
- **Nhóm 2 – Mật độ cạnh tranh trên Lịch chiếu Dự kiến của Ngày `show_date` (`9` biến, không dùng dữ liệu vé bán):** Số suất và tổng ghế dự kiến của phim trong ngày trên chuỗi/tại rạp (`planned_chain_mv_shows`, `planned_chain_mv_non_plf_shows`, `planned_cin_mv_shows`, `mv_cin_day_seat_share`) và mật độ suất cạnh tranh cùng khung giờ tại rạp (`planned_cin_slot_total_shows`, `mv_slot_seat_share`). Đây là tín hiệu cold-start hợp lệ giúp nhận diện quy mô phát hành của phim mới tuần đầu trước 7 ngày.
- **Nhóm 3 – Đặc trưng Lịch sử Trễ Nghiêm ngặt `>= 7 Ngày` (`30` biến, chỉ đọc `past_show_date <= show_date - 7`):**
  - Lag đúng 7 ngày & cửa sổ `[d-14, d-7]` của `(movie_id, cinema_id, time_slot)` chuẩn hóa theo quy mô ghế phòng hiện tại (`lag7_tks_over_seats`, `mcs_8d_tks_over_seats`).
  - Sức mạnh phim toàn chuỗi `[d-14, d-7]` kết hợp hàm suy giảm mũ theo tuổi phim: $\widehat{\text{Decay\_Occ}} = \frac{\bar{Y}_{[d-14, d-7]} \cdot e^{-0.055(\text{age}_d - \bar{\text{age}})}}{\text{seats\_available}}$ *(bằng `NaN` tự nhiên với phim mới tuần đầu `film_age_days < 7`)*.
  - Mức cầu nền 28 ngày `[d-35, d-7]` của `(cinema_id, screen_type, time_slot, day_category)`, `(screen_id, time_slot, is_weekend)`, `(origin, genre, partner_title)` `[d-96, d-7]` và chỉ số xu hướng rạp `cin_trend_ratio` (`14d / 56d` trễ `>= 7` ngày).

---

## 2. Kết quả Huấn luyện & Đánh giá Mô hình Dự báo Trước 7 Ngày

### 2.1. Kết quả Kiểm định Trượt Rolling-Origin CV trên Tập `< 01/10/2025`

| Kỳ Validation | Số suất | Baseline MAE | LightGBM (L1 Occ) | LightGBM-Patron | XGBoost (Hist L1) | HistGBDT (Sklearn) | **ML Ensemble MAE** | **% Cải thiện vs Baseline** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Fold 1 (Q1/2025)` | `27.008` | `0,13122` | `0,06858` | `0,06776` | `0,06798` | `0,06825` | **`0,06757`** | **`+48,51%`** |
| `Fold 2 (Q2/2025)` | `27.290` | `0,11854` | `0,05996` | `0,05959` | `0,06117` | `0,05997` | **`0,05963`** | **`+49,70%`** |
| `Fold 3 (Q3/2025)` | `27.551` | `0,12272` | `0,06118` | `0,06078` | `0,06187` | `0,06142` | **`0,06081`** | **`+50,45%`** |

*(Trọng số Ensemble được cố định từ CV trước khi mở Holdout: `0,35 × LightGBM_Occ + 0,25 × LightGBM_Patron + 0,25 × XGBoost + 0,15 × HistGBDT`).*

### 2.2. Kết quả Đánh giá Đúng 1 Lần trên Tập Holdout Quý 4/2025 (`01/10/2025 – 31/12/2025`, `N = 27.495`)

![So sánh MAE trên Holdout Q4/2025](charts/bg4_01_model_comparison_q4_2025.png)

| Mô hình dự báo trước 7 ngày | MAE (`occupancy_rate`) | RMSE (`occupancy_rate`) | $R^2$ | MAE quy đổi số vé (`vé/suất`) | **% Cải thiện MAE so với Baseline** | Đánh giá Ngưỡng `>= 15%` |
|---|---:|---:|---:|---:|---:|:---:|
| **Baseline** *(Cùng phim-rạp-khung giờ `-7d` + Fallback `rạp×giờ×thể loại`)* | `0,08779` | `0,13270` | `-0,2650` | `14,09` vé | — | Đối chứng gốc |
| **ML 1: LightGBM (`regression_l1` trực tiếp trên lấp đầy)** | `0,03718` | `0,07119` | `+0,6360` | `5,09` vé | **`+57,65%`** | Vượt `3,8×` ngưỡng |
| **ML 2: LightGBM-Patron (`regression_l1` trên số khách / số ghế)** | `0,03780` | `0,07198` | `+0,6278` | `5,15` vé | **`+56,94%`** | Vượt `3,8×` ngưỡng |
| **ML 3: XGBoost (`reg:absoluteerror` Histogram GBDT)** | `0,03776` | `0,07154` | `+0,6323` | `5,14` vé | **`+56,99%`** | Vượt `3,8×` ngưỡng |
| **ML 4: HistGradientBoosting (`scikit-learn` L1)** | `0,03745` | `0,07173` | `+0,6304` | `5,12` vé | **`+57,34%`** | Vượt `3,8×` ngưỡng |
| **ML Ensemble (Mô hình Chốt Chính thức)** | **`0,03716`** | **`0,07101`** | **`+0,6378`** | **`5,08` vé** | **`+57,68%`** | **ĐẠT XUẤT SẮC (`>= 15%`)** |

### 2.3. Phân tích Sai số Chi tiết theo Từng Phân khúc trên Holdout Q4/2025

| Phân khúc đánh giá trên Holdout Q4/2025 | Số suất (`n`) | Baseline MAE | ML Ensemble MAE | RMSE (Ensemble) | $R^2$ (Ensemble) | MAE Số vé (`Baseline` $\rightarrow$ `Ensemble`) | **% Cải thiện MAE** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1. Toàn bộ Tập Holdout Q4/2025** | **`27.495`** | `0,08779` | **`0,03716`** | `0,07101` | `+0,6378` | `14,09` $\rightarrow$ **`5,08` vé** | **`+57,68%`** |
| **2. Phim mới tuần đầu (`film_age_days < 7` – Cold-Start)** | **`6.997`** | `0,09859` | **`0,06589`** | `0,10648` | `+0,5890` | `14,54` $\rightarrow$ **`9,02` vé** | **`+33,17%`** |
| **3. Phim chiếu tiếp từ tuần 2+ (`film_age_days >= 7`)** | **`20.498`** | `0,08410` | **`0,02735`** | `0,05378` | `+0,6336` | `13,94` $\rightarrow$ **`3,73` vé** | **`+67,48%`** |
| **4. Suất bán hết vé (`is_sold_out = 1`, chạm trần 100%)** | **`74`** | `0,70061` | **`0,42971`** | `0,46775` | *(Hằng số $y=1$)* | `74,26` $\rightarrow$ **`47,16` vé** | **`+38,67%`** |
| **5. Suất chưa hết vé (`is_sold_out = 0`)** | **`27.421`** | `0,08614` | **`0,03610`** | `0,06682` | `+0,6162` | `13,93` $\rightarrow$ **`4,96` vé** | **`+58,10%`** |
| **6. Phòng `2D` (`90 – 180` ghế)** | **`19.140`** | `0,08983` | **`0,04512`** | `0,08097` | `+0,6226` | `11,32` $\rightarrow$ **`5,49` vé** | **`+49,78%`** |
| **7. Phòng `3D` (`150 – 180` ghế)** | **`2.989`** | `0,07569` | **`0,02892`** | `0,05493` | `+0,5803` | `12,59` $\rightarrow$ **`4,78` vé** | **`+61,78%`** |
| **8. Phòng `Màn hình lớn` (`260 – 300` ghế)** | **`5.366`** | `0,08725` | **`0,01335`** | `0,02769` | `+0,5726` | `24,82` $\rightarrow$ **`3,78` vé** | **`+84,70%`** |

![Đặc trưng quan trọng & Đường chuẩn định Q4/2025](charts/bg4_02_feature_importance_and_calibration.png)

- **Nhận định chuyên môn về Phim mới tuần đầu (`film_age_days < 7`):** Dù hoàn toàn không có biến lag doanh thu tuần trước của chính bộ phim đó, mô hình vẫn giảm **`33,17%`** sai số so với Baseline (`MAE = 6,59%` lấp đầy, tương đương `~9,02` vé/suất, $R^2 = 0,589$) nhờ kết hợp tín hiệu mật độ phát hành dự kiến (`planned_chain_mv_non_plf_shows`, `mv_cin_day_seat_share`), lịch sử 90 ngày của tổ hợp `(origin, genre, partner_title)` (`ogp_90d_avg_tks`) và đặc tính phòng chiếu (`screen_id`).
- **Nhận định về Suất bán hết vé (`is_sold_out = 1`):** Mặc dù ML Ensemble giảm **`38,67%`** sai số so với Baseline (`0,7006` $\rightarrow$ `0,4297`), các suất cháy vé 100% là đuôi cực đại của phân phối nhu cầu (nhiều phim bùng nổ truyền miệng đột biến vượt kỳ vọng trung vị L1). Hơn nữa, vì hàm mất mát L1 huấn luyện trên biến quan sát bị chặn trần $Y_s \le C_s$, dự báo trực tiếp sẽ luôn đánh giá thấp nhu cầu thật tại vùng sát trần — đây chính là lý do bắt buộc phải kết hợp mô hình **Nhu cầu bị cắt (`Censored Demand`)** ở Mục 3.

---

## 3. Phân tích & Định lượng Nhu cầu Bị Cắt (`Censored Demand`)

### 3.1. Cơ sở Thống kê & Bài học Hiệu chuẩn Phương sai (Anscombe Square-Root Right-Censored Tobit)
- **Vì sao huấn luyện trực tiếp trên `tickets_sold` đánh giá thấp nhu cầu thật?**  
  Tại mọi suất bán hết vé (`4.081` suất có `tickets_sold = seats_available`), ta chỉ quan sát được $Y_s = \min(D_s^*, C_s) = C_s$, trong khi nhu cầu thật tiềm ẩn $D_s^* \ge C_s$. Theo định lý kỳ vọng phân phối chuẩn cắt cụt trái tại ngưỡng chuẩn hóa $a_s = (U_s - \mu_s)/\sigma$:
  $$\mathbb{E}[Z_s^* \mid Z_s^* \ge U_s] = \mu_s + \sigma \cdot \frac{\phi(a_s)}{1 - \Phi(a_s)} > U_s$$
  Mọi mô hình hồi quy thông thường coi $Y_s = C_s$ là cầu thật đều bỏ qua số hạng tỷ số Mills nghịch đảo $\sigma \frac{\phi(a_s)}{1-\Phi(a_s)} > 0$, dẫn tới đánh giá thấp sức hút phim hot và tiếp tục xếp chúng vào phòng nhỏ!
- **Phát hiện kiểm chứng quan trọng ("Suýt kết luận sai" nếu dùng Log-Tobit ngây thơ):**  
  Khi thử nghiệm ban đầu trên thang $\ln(Y_s + 1)$, sự hiện diện của `20.232` suất `0` vé buổi sáng làm phồng phương sai phần dư thang log ($\hat{\sigma}_{\log} \approx 0,85$), đẩy ước lượng trên `1.330` cặp đối chứng phòng lớn vọt lên `158,23` vé (cao bất hợp lý so với mức trung bình thực tế `97,55` vé của các suất anh em cùng phim-rạp-ngày-khung giờ chiếu ở phòng lớn `150–300` ghế chưa hết vé!).  
  Chuyển sang **phép biến đổi ổn định phương sai Anscombe $Z_s = \sqrt{Y_s + 3/8}$ trong mô hình Right-Censored Tobit MLE** (ước lượng tham số cấu trúc $\hat{\beta}, \hat{\sigma}$ nghiêm ngặt trên tập `< 01/10/2025`), kỳ vọng có điều kiện trên nhóm đối chứng phòng lớn đạt **`111,46` vé** — khớp sát lý thuyết kỳ vọng cắt cụt $\mathbb{E}[D \mid D \ge C_{\text{nhỏ}}] \approx 113,6$ vé trên nền trung bình không cắt `97,55` vé!

![Nhu cầu bị cắt theo Rạp và Loại phòng](charts/bg4_03_censored_demand_by_cinema_and_screen.png)

### 3.2. Tổng hợp Số Vé & Doanh thu Bị Mất Do Hết Ghế (2024–2025: `57.933` Vé = `6,11 Tỷ VNĐ`)

- **Toàn hệ thống (`2024–2025`):** Có **`4.081 / 219.017` suất bán hết 100% ghế (`1,86%`)**, làm mất tổng cộng **`57.933` vé tràn (`14,20` vé mất / suất cháy vé**, tương đương `12,14%` vượt trần tại các suất hết ghế), gây thiệt hại **`4.861.788.868 VNĐ` doanh thu vé + `1.251.466.448 VNĐ` doanh thu F&B = `6.113.255.316 VNĐ`**. *(Riêng Quý 4/2025 có `74` suất hết vé, mất `781` vé = `78.907.657 VNĐ`)*.

#### Bảng 3.2a. Phân bổ Vé & Doanh thu Bị Mất Theo Loại Phòng & Sức chứa (`2D 90–130 ghế` chiếm `84,03%` vé mất!)

| Loại phòng | Sức chứa (`ghế`) | Tổng số suất | Số suất bán hết (`100%`) | Tỷ lệ cháy vé (`%`) | Số vé bị mất (`Spilled Tickets`) | Tỷ trọng vé mất toàn chuỗi | Doanh thu bị mất: Vé + F&B (`VNĐ`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`2D`** | **`90`** | `33.302` | **`1.742`** | **`5,23%`** | **`26.982`** | **`46,57%`** | **`2.792.945.690`** |
| **`2D`** | **`110`** | `28.557` | **`788`** | **`2,76%`** | **`11.472`** | **`19,80%`** | **`1.195.333.496`** |
| **`2D`** | **`130`** | `38.150` | **`773`** | **`2,03%`** | **`10.228`** | **`17,65%`** | **`1.079.237.852`** |
| `2D` | `150` | `23.828` | `320` | `1,34%` | `3.998` | `6,90%` | `420.210.969` |
| `2D` | `180` | `28.525` | `228` | `0,80%` | `2.645` | `4,57%` | `279.666.344` |
| `3D` | `150` | `9.526` | `85` | `0,89%` | `1.067` | `1,84%` | `143.882.425` |
| `3D` | `180` | `14.280` | `90` | `0,63%` | `1.028` | `1,77%` | `138.177.611` |
| **`Màn hình lớn`** | **`260`** | `14.257` | **`26`** | **`0,18%`** | **`257`** | **`0,44%`** | **`32.729.175`** |
| **`Màn hình lớn`** | **`300`** | `28.592` | **`29`** | **`0,10%`** | **`256`** | **`0,44%`** | **`31.071.754`** |
| **TỔNG HỆ THỐNG** | — | **`219.017`** | **`4.081`** | **`1,86%`** | **`57.933`** | **`100,00%`** | **`6.113.255.316`** |

#### Bảng 3.2b. Phân bổ Vé & Doanh thu Bị Mất Theo 9 Cụm Rạp & Top 6 Phim Bị Cắt Cầu Mạnh Nhất

| Mã rạp | Cụm rạp | Suất hết vé (`%`) | Vé bị mất | Tổng thu mất (`VNĐ`) | \| | Top phim bị mất vé nhiều nhất | Nguồn gốc (`Đối tác`) | Suất hết vé | Vé bị mất | Tổng thu mất (`VNĐ`) |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|
| **`C01`** | **Galaxy Trung Tâm** | `1.225` (`4,29%`) | **`18.663`** | **`1.933.362.667`** | \| | **`MV0021` – Ngôi Hoa Gạo** | Việt Nam (`0`) | `616` | **`11.988`** | **`1.296.851.007`** |
| **`C05`** | **Galaxy Thủ Đức** | `548` (`1,92%`) | **`7.597`** | **`814.049.675`** | \| | **`MV0125` – Last Kingdom 2** | Hàn Quốc (`0`) | `363` | **`5.363`** | **`561.885.902`** |
| **`C02`** | **Galaxy Tân Bình** | `517` (`2,17%`) | **`7.315`** | **`761.525.692`** | \| | **`MV0025` – Hidden Rift** | Hàn Quốc (`0`) | `220` | **`3.450`** | **`377.551.104`** |
| **`C09`** | **Galaxy Long Biên** | `395` (`1,66%`) | **`5.471`** | **`592.185.370`** | \| | **`MV0062` – Iron Harbor** | Hàn Quốc (`1`) | `221` | **`3.204`** | **`334.675.216`** |
| **`C03`** | **Galaxy Gò Vấp** | `373` (`1,57%`) | **`5.297`** | **`560.632.036`** | \| | **`MV0053` – Silent Echo** | Hàn Quốc (`0`) | `189` | **`2.775`** | **`289.369.028`** |
| **`C07`** | **Galaxy Đà Nẵng** | `351` (`1,47%`) | **`4.811`** | **`506.815.850`** | \| | **`MV0066` – Wild Pact 2** | Mỹ (`0`) | `172` | **`2.447`** | **`250.530.650`** |
| `C04` | Galaxy Bình Tân | `297` (`1,25%`) | `4.121` | `432.421.121` | \| | *231 phim còn lại* | — | `2.300` | `28.706` | `3.002.392.409` |
| `C08` | Galaxy Cần Thơ | `190` (`0,80%`) | `2.436` | `264.691.638` | \| | — | — | — | — | — |
| `C06` | Galaxy Biên Hòa | `185` (`0,97%`) | `2.222` | `247.571.267` | \| | — | — | — | — | — |

---

## 4. Tối ưu hóa Lịch Chiếu 1 Tuần Mẫu bằng Quy hoạch Nguyên (`SciPy HiGHS MILP`)

### 4.1. Cụm rạp & Tuần mẫu được chọn: `C01 – Galaxy Trung Tâm` (`22/12/2025 – 28/12/2025`)
- **Cấu trúc công suất thực tế của `C01` (`6` phòng, `790` ghế):** `C01-S1` (`Màn hình lớn`, `260` ghế), `C01-S2` (`2D`, `90` ghế), `C01-S3` (`2D`, `90` ghế), `C01-S4` (`2D`, `110` ghế), `C01-S5` (`2D`, `150` ghế), `C01-S6` (`2D`, `90` ghế).
- **3 Bất cập nổi bật trong Lịch Thực Tế tuần lễ Giáng sinh `22/12 – 28/12/2025` (`272` suất):**
  1. **Lãng phí phòng `Màn hình lớn` (`C01-S1`, `260` ghế):** Tới `28 / 49` suất (`57,1%`) của phòng 260 ghế bị gán cho phim đối tác yếu, khiến tỷ lệ lấp đầy thực tế của phòng `S1` chỉ đạt **`3,98%`**, trong khi các phòng `2D` nhỏ đạt **`14,48%`** và phát sinh `4` suất cháy vé 100% (`50` vé bị cắt trần).
  2. **Vi phạm kỹ thuật chồng giờ nghiêm trọng:** Có tới **`26` cặp suất chiếu bị chồng giờ** (`show_end > next_show_start`) và **`35` cặp có thời gian nghỉ `< 20` phút** không kịp dọn vệ sinh phòng chiếu.
  3. **Dư thừa một số suất khuya ngày thường (`>= 22:15` Thứ Hai–Thứ Năm)** có cầu dự báo `< 8` vé.

### 4.2. Thiết lập Ràng buộc Thực tế trong Mô hình `HiGHS MILP` (`src/05_schedule_optimizer.py`)
- **Ràng buộc phòng & thời gian dọn phòng:** Giữ nguyên đúng 6 phòng của `C01`; mọi suất chiếu chiếm phòng trong suốt `[start, start + runtime_min + 25 phút]` $\rightarrow$ **Đảm bảo `0` cặp chồng giờ** và thời gian dọn phòng giữa 2 suất liên tiếp tối thiểu **`25 phút`** (nằm đúng chuẩn `20–30 phút`).
- **Ràng buộc đa dạng & chống nhân bản ảo:** Mọi tựa phim đang chiếu tại rạp trong ngày đều có ít nhất `1` suất; kiểm soát mật độ chiếu đồng thời theo từng khung `2 giờ` (tối đa 1 suất chính + 1 suất phụ ở khung Chiều/Tối với cầu biên giảm dần `0,70×`).
- **Ràng buộc phim đối tác (`partner_title = 1`) – Đối sánh 2 kịch bản:**
  - **Kịch bản Đề xuất Chuẩn (`Scenario A`):** Giữ cam kết sàn tỷ trọng suất `partner_title = 1 >= 30%` tổng số suất mỗi ngày (thực tế đạt **`39,92%`** – tương đương mức `41,54%` hiện hữu), nhưng **cho phép chuyển phim đối tác yếu sang phòng `2D 90 ghế` và đưa phim cầu cao vào phòng `Màn hình lớn 260 ghế` giờ chiều/tối**.
  - **Kịch bản Nới lỏng NPH & Cắt khuya vắng (`Scenario B`):** Nới lỏng sàn `partner_title = 1` xuống `>= 15%` và loại bỏ các suất khuya `>= 22:15` ngày thường (Thứ Hai–Thứ Năm) có dự báo `< 8` khách.

![Đối sánh Lịch thực tế vs Lịch đề xuất MILP](charts/bg4_04_schedule_optimization_comparison.png)

### 4.3. Bảng Đối sánh Trực tiếp: Lịch Thực Tế vs. Lịch Đề Xuất (`Scenario A` & `Scenario B`)

*(Lịch chi tiết từng suất của cả tuần được xuất đầy đủ tại `data/processed/proposed_schedule_sample.csv`)*

| Chỉ tiêu So sánh (`C01`: `22/12 – 28/12/2025`) | **Lịch Thực Tế** *(Đang vận hành)* | **Lịch Đề Xuất A** *(Chuẩn – Giữ cam kết NPH `>=30%`)* | **Lịch Đề Xuất B** *(Nới lỏng NPH `>=15%` + Cắt khuya vắng)* | Thay đổi Kịch bản A so với Thực tế |
|---|---:|---:|---:|---|
| **Tổng số suất chiếu trong tuần** | `272` suất | **`263` suất** | **`259` suất** | `-9` suất (nhường chỗ cho `25p` dọn phòng) |
| **Số cặp suất bị chồng giờ chiếu** | **`26` cặp lỗi** | **`0` cặp** | **`0` cặp** | **Xóa bỏ 100% lỗi chồng giờ** |
| **Khoảng nghỉ dọn phòng ngắn nhất** | `-20` phút *(âm)* | **`25` phút** | **`25` phút** | **Đạt chuẩn `20–30 phút` 100%** |
| **Tỷ trọng suất `partner_title = 1`** | `41,54%` (`113` suất) | **`39,92%` (`105` suất)** | **`38,22%` (`99` suất)** | Vẫn đáp ứng dư cam kết số suất NPH |
| **A. Đánh giá trên Cầu Dự báo Trước 7 Ngày *(Ex-ante Forecast Basis)*** | | | | |
| — Tổng số vé dự kiến | `4.180` vé | **`5.087` vé** | `5.057` vé | **`+907` vé (`+21,70%`)** |
| — Lấp đầy phòng `Màn hình lớn` (`260` ghế) | `5,14%` | **`13,27%`** | `13,15%` | **`+8,13` điểm `%` (tăng `2,58×`)** |
| — Lấp đầy các phòng `2D` nhỏ (`90–150` ghế) | `14,84%` | **`15,36%`** | `15,54%` | **`+0,52` điểm `%` (hết nghẽn trần 90 ghế)** |
| — Tổng doanh thu dự kiến (Vé + F&B) | `421.453.525` đ | **`518.665.258` đ** | `515.846.408` đ | **`+97.211.733 VNĐ` (`+23,07%`)** |
| **B. Đánh giá Đối chứng Thực tế Khử Cắt Trần *(Ex-post Realized Basis)*** | | | | |
| — Tổng số vé bán kỳ vọng thực tế | `3.958` vé | **`4.708` vé** | `4.665` vé | **`+750` vé (`+18,95%`)** |
| — Lấp đầy phòng `Màn hình lớn` (`260` ghế) | `3,98%` | **`11,59%`** | `11,43%` | **`+7,61` điểm `%` (tăng `2,91×`)** |
| — Lấp đầy các phòng `2D` nhỏ (`90–150` ghế) | `14,48%` | **`14,56%`** | `14,68%` | Giữ ổn định, thu hồi vé tràn sang S1 |
| — Doanh thu Vé kỳ vọng thực tế | `311.969.000` đ | **`374.019.507` đ** | `370.739.356` đ | **`+62.050.507 VNĐ` (`+19,89%`)** |
| — Doanh thu Bắp nước (F&B) kỳ vọng | `72.176.000` đ | **`95.618.515` đ** | `94.764.128` đ | **`+23.442.515 VNĐ` (`+32,48%`)** |
| — **TỔNG DOANH THU TUẦN (VÉ + F&B)** | **`384.145.000` đ** | **`469.638.033` đ** | **`465.503.499` đ** | **`+85.493.033 VNĐ` (`+22,26%`)** |

> [!TIP]
> **Hàm ý Điều hành Sắc bén từ So sánh `Scenario A` vs `Scenario B`:**
> 1. **Nút thắt không nằm ở tổng số suất cam kết với Nhà phát hành, mà nằm ở điều khoản "khóa cứng phòng lớn `S1` cho phim đối tác":** Ngay ở `Scenario A` (vẫn giữ tỷ trọng suất phim đối tác `39,92%`), chỉ cần hoán đổi phim có cầu dự báo cao vào phòng `C01-S1` (`260` ghế, giá vé PLF cao hơn) và chuyển phim đối tác yếu về phòng `90` ghế, doanh thu tuần của riêng rạp `C01` đã tăng **`+85,49 triệu VNĐ` (`+22,26%` Ex-post)** và **`+97,21 triệu VNĐ` (`+23,07%` Ex-ante)** đồng thời xóa sạch `26` cặp chồng giờ!
> 2. **Bằng chứng định lượng cho các suất khuya ngày thường (`>= 22:15` Thứ Hai–Thứ Năm):** Việc cắt giảm `4` suất khuya ngày thường vắng khách ở `Scenario B` (`263` $\rightarrow$ `259` suất) chỉ làm giảm doanh thu gộp `4,13 triệu VNĐ` (tức trung bình chỉ ~`1,03 triệu VNĐ/suất` cả vé lẫn bắp nước — sau khi chia ~50% bản quyền phim cho NPH chỉ còn ~`500.000đ/suất`, không đủ bù tiền điện máy chiếu laser, điều hòa trung tâm và phụ cấp ca đêm!). Điều này cung cấp cơ sở trực tiếp để kiểm định Nhận định 2 ở Giai đoạn 4.
