# BG5 – Báo cáo Phân tích Sâu & Chẩn đoán Kinh doanh (Q1–Q8 & 7 Nhận định Nội bộ)

**Dự án:** DA301 – Đề 08: Tối ưu Lấp đầy, Lập lịch Phòng/Giờ, Doanh thu Bắp nước & Trải nghiệm Khán giả Galaxy Cinema (`GLX-OPS-DA-08`)  
**Vai trò thực hiện:** Senior Data Engineer & Analytics Lead  
**Cơ sở dữ liệu & Mã nguồn kiểm chứng:** `data/processed/galaxy_clean.duckdb` (`4.966.515` bản ghi sạch từ `4.971.880` bản ghi gốc; `219.017` suất chiếu; `3.879.198` vé sạch; `675.756` giao dịch F&B; `32.617` đánh giá trực tuyến), `src/06_nlp_reviews.py`, `src/07_diagnostic_analysis.py`, `data/processed/diagnostic_bg5_results.json`.

> [!IMPORTANT]
> **Tuyên bố bối cảnh học tập & Bảo mật:** Galaxy Cinema là doanh nghiệp có thật, nhưng toàn bộ hồ sơ tình huống và bộ dữ liệu `GLX-OPS-DA-08` giai đoạn `01/01/2024 – 31/12/2025` tại 9 cụm rạp thí điểm là **dữ liệu mô phỏng phục vụ mục đích học tập**. Mọi kết quả dưới đây không được trình bày như số liệu hay nhận định chính thức về doanh nghiệp thực tế. Toàn bộ mã định danh (`member_id`, `review_id`) được giữ ẩn danh tuyệt đối (`0` thông tin định danh cá nhân PII bị lộ khi trích dẫn đánh giá).

---

## Tóm tắt Điều hành các Chỉ số Gốc Toàn Hệ thống (Baseline 2024–2025)

| Nhóm chỉ số | Năm 2024 | Năm 2025 | Toàn kỳ (2024–2025) | Biến động YoY (2025 vs 2024) |
|---|---:|---:|---:|---:|
| **Tổng số suất chiếu (`shows`)** | `109.673` | `109.344` | **`219.017`** | `-0,30%` |
| **Tổng ghế cung ứng (`seats_available`)** | `18.074.070` | `18.016.300` | **`36.090.370`** | `-0,32%` |
| **Tổng vé bán sạch (`tickets_sold`)** | `2.142.428` | `1.736.770` | **`3.879.198`** | **`-18,93%`** |
| **Lấp đầy gia quyền ghế (`weighted_occupancy`)** | `11,85%` | `9,64%` | **`10,75%`** (`10,7486%`) | **`-2,21 điểm %`** (`-18,67%`) |
| **Lấp đầy trung bình suất (`show_mean_occ`)** | `14,36%` | `11,67%` | **`13,02%`** | `-2,69 điểm %` |
| **Số suất bán hết 100% ghế (`is_sold_out = 1`)** | `2.708` (`2,47%`) | `1.373` (`1,26%`) | **`4.081`** (`1,86%`) | `-49,30%` |
| **Số suất rỗng `0` vé (`tickets_sold = 0`)** | `9.920` (`9,05%`) | `10.312` (`9,43%`) | **`20.232`** (`9,24%`) | `+3,95%` |
| **Vé mua tại Quầy vs Đặt Online** | `1,081M` vs `1,061M` (`49,52%` Online) | `0,690M` vs `1,047M` (`60,29%` Online) | `1,771M` vs `2,108M` (**`54,35%` Online**) | Quầy **`-36,23%`** \| Online `-1,31%` |
| **Doanh thu vé sạch (`ticket_revenue`)** | `178,804 tỷ đ` | `141,813 tỷ đ` | **`320,617 tỷ đ`** (`320.616.983.000 đ`) | `-20,69%` |
| **Doanh thu F&B toàn phần (`fb_rev_allocated`)** | `48,389 tỷ đ` | `33,977 tỷ đ` | **`82,366 tỷ đ`** (`73,00%` nối trực tiếp) | **`-29,78%`** |
| **Tổng doanh thu (`total_rev_total`)** | `227,193 tỷ đ` | `175,790 tỷ đ` | **`402,983 tỷ đ`** (`402.983.127.000 đ`) | **`-22,63%`** |
| **Giá vé bình quân (`ATP`) & `F&B / vé`** | `83.459 đ` \| `22.586 đ` | `81.653 đ` \| `19.564 đ` | **`82.650 đ`** \| **`21.233 đ`** | ATP `-2,16%` \| F&B/vé **`-13,38%`** |

---

## Q1. Tỷ lệ lấp đầy thay đổi thế nào theo rạp, phòng, giờ, ngày trong tuần, tuổi phim, thể loại, mùa vụ? Xu hướng hai năm ra sao?

### 1. Kết luận (BLUF)
Tỷ lệ lấp đầy gia quyền toàn chuỗi 2 năm đạt **`10,75%`** (`3.879.198` vé / `36.090.370` ghế; đối chiếu chuẩn ngành quốc tế `[CẦN NGƯỜI DÙNG XÁC MINH NGUỒN CÔNG KHAI – thường quanh 12%–22%]`), nhưng bị **phân cực cực đoan** trên mọi chiều vận hành ($p < 10^{-300}$):
- **Khung giờ & Loại phòng là 2 yếu tố quyết định lớn nhất** ($\eta^2 \approx 13,74\%$ và $13,01\%$): khung **Tối Prime `18h–21h` đạt `17,74%`** (`2.912/4.081 = 71,36%` tổng số suất cháy vé toàn hệ thống), gấp **3,7 lần** buổi Sáng `<12h` (`4,74%`) và **3,4 lần** ca Khuya `>=22h` (`5,24%`, nơi `21,06%` suất không bán nổi 1 vé). Phòng `2D` đạt **`15,06%`**, gấp **3,7 lần** phòng `Màn hình lớn` (**`4,06%`**).
- **Theo rạp, ngày, mùa vụ, tuổi phim & thể loại:** `C01 – Galaxy Trung Tâm` dẫn đầu (**`16,38%`**) gấp đôi `C08 – Cần Thơ` (`8,04%`); Cuối tuần (`15,24%–15,90%`) và Thứ Ba 45k (`10,68%`) bỏ xa Thứ Tư–Năm (`6,34%–6,77%`); dịp **Tết Nguyên Đán đạt đỉnh `24,90%`** (`4,45 triệu đ/suất`); lấp đầy rơi hơn **55% sau 2 tuần tuổi phim đầu tiên** (`Tuần 0: 19,5%` $\rightarrow$ `Tuần 2: 9,4%` $\rightarrow$ `Tuần 6+: 3,1%`); phim **Kinh dị (`13,04%`)**, **Tâm lý – gia đình (`12,01%`)**, **Hoạt hình (`11,29%`)** và nguồn gốc **Hàn Quốc (`14,64%`)**, **Việt Nam (`11,20%`)** dẫn đầu.
- **Xu hướng 2 năm (2024 $\rightarrow$ 2025):** Lấp đầy suy giảm đáng báo động từ **`11,85%` xuống `9,64%`** (`-18,93%` lượng vé, Mann-Whitney $p = 1,94 \times 10^{-120}$) trong khi số ghế cung ứng giữ nguyên (`-0,32%`). Nguyên nhân cốt lõi là **khách vãng lai mua vé tại Quầy sụt `-36,23%`** (`1,081M` $\rightarrow$ `0,690M` vé), cộng thêm chính sách vé Thứ Ba 45k kéo giảm `ATP` và sự cố kỹ thuật 4 tháng tại Đà Nẵng (`C07`).

### 2. Bằng chứng định lượng (Số liệu, Biểu đồ & Kiểm định)
- **Biểu đồ kiểm chứng:** Xem [bg5_01_heatmap_occupancy_dow_hour.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_01_heatmap_occupancy_dow_hour.png) và [bg5_02_film_age_decay_curve.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_02_film_age_decay_curve.png).
- **Kiểm định phi tham số Kruskal-Wallis ($H_0$: phân phối lấp đầy đồng nhất giữa các nhóm):** Bác bỏ $H_0$ trên cả 6 chiều với $p < 10^{-300}$:
  * `time_slot`: $H = 30.088,45$, $\eta^2 = 0,1374$ | `screen_type`: $H = 28.494,63$, $\eta^2 = 0,1301$
  * `day_of_week`: $H = 13.021,25$, $\eta^2 = 0,0594$ | `cinema_id`: $H = 4.700,41$, $\eta^2 = 0,0214$
  * `genre`: $H = 2.673,01$, $\eta^2 = 0,0122$ | `holiday_type`: $H = 2.091,02$, $\eta^2 = 0,0095$.

| Chiều phân tích | Nhóm dẫn đầu (Lấp đầy gia quyền \| Doanh thu/suất) | Nhóm thấp nhất (Lấp đầy gia quyền \| Doanh thu/suất) | Chênh lệch / Quy luật vận hành |
|---|---|---|---|
| **Cụm rạp (`cinema_id`)** | `C01` Trung Tâm (`16,38%` \| `2,16 tr`), `C02` Tân Bình (`11,72%` \| `1,96 tr`), `C05` Thủ Đức (`11,68%` \| `1,83 tr`) | `C08` Cần Thơ (`8,04%` \| `1,63 tr`), `C06` Biên Hòa (`8,50%` \| `1,76 tr`), `C04` Bình Tân (`9,58%` \| `1,74 tr`) | `C01` gấp `2,04×` `C08` và chiếm `30,0%` số suất cháy vé toàn chuỗi (`1.225/4.081` suất). |
| **Loại phòng (`screen_type`)** | `2D` (`15,06%` \| `1,94 tr/suất` \| `3.851` suất cháy vé) | `Màn hình lớn` (`4,06%` \| `1,33 tr/suất` \| `55` suất cháy vé) | `3D` ở mức giữa (`9,96%` \| `2,14 tr/suất` nhờ giá vé cao). `Màn hình lớn` bị khóa `66,27%` suất cho phim đối tác. |
| **Khung giờ (`time_slot`)** | `Tối Prime 18h–21h` (`17,74%` \| `3,15 tr/suất`; đỉnh `17h` Thứ Bảy đạt `56,3%`, `19h` Thứ Bảy `37,8%`) | `Sáng <12h` (`4,74%` \| `0,87 tr/suất`, `15,0%` 0 vé) & `Khuya >=22h` (`5,24%` \| `0,92 tr/suất`, `21,06%` 0 vé) | Khung Tối tạo doanh thu/suất gấp `3,6×` khung Sáng. |
| **Mùa vụ (`season`)** | `Tết Nguyên Đán` (`24,90%` \| `4,45 tr/suất`), `Cuối tuần Hè T6–T8` (`16,32%` \| `3,05 tr`), `Lễ lớn` (`14,95%` \| `2,66 tr`) | `Ngày thường ngoài Hè` (`7,91%` \| `1,26 tr/suất`), `Ngày thường Hè` (`9,32%` \| `1,42 tr/suất`) | Tết gấp `3,15×` lấp đầy và `3,54×` doanh thu/suất so với ngày thường. |
| **Tuổi phim (`film_age_weeks`)** | `Tuần 0` mở màn: Phim thường `21,5%`, Phim đối tác `15,2%` | `Tuần 6+`: Phim thường `3,7%`, Phim đối tác `1,7%` | Suy giảm hàm mũ; giữ phim quá Tuần 3 ở phòng lớn gây lãng phí ghế nghiêm trọng. |
| **Thể loại & Nguồn gốc** | `Kinh dị` (`13,04%`), `Tâm lý–GĐ` (`12,01%`), `Hoạt hình` (`11,29%`, F&B cao nhất `24.751 đ/vé`); Phim `Hàn Quốc` (`14,64%`), `Việt Nam` (`11,20%`) | `Hài` (`6,69%`), `KHVT` (`9,06%`); Phim `Nhật Bản` (`5,83%`), `Thái Lan` (`7,69%`) | Phim Hàn & Việt đóng góp `52,5%` tổng vé toàn hệ thống dù chỉ chiếm `38,8%` đầu phim. |

- **Xử lý cỡ mẫu nhỏ bằng Empirical Bayes Shrinkage ($k = 40$ suất) & Wilson 95% CI:**
  * Không xếp hạng bằng trung bình thô cho các phim/phòng ít suất. Với công thức co rút $\hat{p}_i^{\text{EB}} = \frac{n_i}{n_i + 40} p_i + \frac{40}{n_i + 40} \mu_0$ ($\mu_0 = 10,75\%$), các phim chiếu ít suất như `MV0147 – Frozen Signal 2` (`89` suất, `raw_occ = 1,63%`, Wilson CI `[1,43%; 1,87%]`) dịch chuyển **58 bậc** (từ hạng thô `227` lên hạng EB `169`), hay `MV0079 – Midnight Tide` (`93` suất) dịch chuyển **50 bậc** (`233` $\rightarrow$ `183`).
  * Xếp hạng **10 tổ hợp `Phòng × Khung giờ` kém hiệu quả nhất một cách chắc chắn thống kê** (sắp theo **cận trên Wilson 95% CI thấp nhất** thay vì trung bình thô): toàn bộ 10 vị trí đáy đều thuộc phòng **`Màn hình lớn` (`S1`) vào khung `Sáng (<12h)` hoặc `Khuya (>=22h)`** tại `C07-S1` (`1,59%`, CI `[1,54%; 1,63%]`), `C08-S1` (`1,66%`), `C04-S1` (`1,74%`), `C05-S1` (`1,75%`).

### 3. Mức độ chắc chắn
**Rất cao (99%).** Tính toán trên toàn bộ tổng thể `219.017` suất chiếu đã đối soát sạch 100%, kiểm chứng chéo cả lấp đầy gia quyền ghế lẫn trung bình cấp suất, có khoảng tin cậy Wilson 95% và co rút Empirical Bayes bảo vệ khỏi nhiễu mẫu nhỏ.

### 4. Giới hạn & Kiểm soát biến gây nhiễu
- **Lệch lịch Âm – Dương giữa hai năm:** Tết Giáp Thìn 2024 rơi vào `02/2024` trong khi Tết Ất Tỵ 2025 rơi vào cuối `01/2025`; đã kiểm soát bằng cờ `holiday_type` từ `calendar_vn_2024_2025.csv` và đối sánh nguyên năm `12` tháng đủ.
- **Nhiễu quy mô ghế:** Tránh bẫy cộng trung bình cộng giản đơn `occupancy_rate` (`13,02%` bị thổi phồng bởi phòng 2D 90 ghế); báo cáo chính thức dùng `weighted_occupancy` (`10,75%`).
- **Nhiễu cắt trần (`4.081` suất cháy vé):** Lấp đầy quan sát ở phòng 2D khung Tối đang bị chặn ở `100%`, nghĩa là độ phân cực nhu cầu thật giữa Tối và Sáng còn lớn hơn số quan sát.

---

## Q2. Có thể dự báo số vé hoặc tỷ lệ lấp đầy của từng suất chiếu trước một tuần không? Chính xác đến đâu, với phim mới thì sao?

### 1. Kết luận (BLUF)
**HOÀN TOÀN CÓ THỂ dự báo chính xác trước 7 ngày.** Trên tập kiểm tra độc lập **Holdout Quý 4/2025 (`27.495` suất chiếu, chỉ đánh giá đúng 1 lần duy nhất, khóa chặt mọi biến lịch sử trễ $\ge 7$ ngày)**, mô hình **ML Ensemble** (`LightGBM + XGBoost + HistGradientBoosting`) đạt **`MAE = 0,03716`** (sai số tuyệt đối trung bình chỉ **`5,08` vé/suất**), **giảm `57,68%` sai số so với Baseline tuần trước (`MAE = 0,08779` hay `14,09` vé/suất)** — vượt gấp **3,8 lần** ngưỡng yêu cầu tối thiểu `15%`. Riêng với **phim mới tuần đầu (`film_age_days < 7`, `6.997` suất không có lịch sử chiếu tuần trước)**, mô hình vẫn đạt `MAE = 0,06589` (`9,02` vé/suất), **cải thiện `+33,17%`** so với Baseline (`0,09859`).

### 2. Bằng chứng định lượng (Số liệu, Biểu đồ & Kiểm định)
- **Biểu đồ & Tệp kiểm chứng:** Xem [BG4_Du_bao_va_Toi_uu_lich_chieu.md](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/BG4_Du_bao_va_Toi_uu_lich_chieu.md), [bg4_01_model_comparison_q4_2025.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg4_01_model_comparison_q4_2025.png) và `data/processed/forecasting_evaluation_q4_2025.json`.

| Phân khúc trên Holdout Q4/2025 (`01/10 – 31/12/2025`) | Số suất (`N`) | Baseline MAE (`occupancy`) | ML Ensemble MAE (`occupancy`) | Cải thiện MAE (`%`) | MAE Số vé (Baseline $\rightarrow$ ML) | RMSE / $R^2$ (ML) |
|---|---:|---:|---:|---:|---:|---:|
| **Toàn bộ tập Holdout Q4/2025** | **`27.495`** | `0,08779` | **`0,03716`** | **`+57,68%`** *(Đạt $\ge 15\%$)* | `14,09` $\rightarrow$ **`5,08` vé** | `0,0710` / **`+0,6378`** |
| **Phim mới tuần đầu (`film_age_days < 7`)** | **`6.997`** | `0,09859` | **`0,06589`** | **`+33,17%`** | `14,54` $\rightarrow$ **`9,02` vé** | `0,1065` / **`+0,5890`** |
| **Phim trụ rạp từ tuần 2+ (`film_age_days >= 7`)** | **`20.498`** | `0,08410` | **`0,02735`** | **`+67,48%`** | `13,94` $\rightarrow$ **`3,73` vé** | `0,0538` / **`+0,6336`** |
| **Suất bán hết vé (`is_sold_out = 1`)** | **`74`** | `0,70061` | **`0,42971`** | **`+38,67%`** | `74,26` $\rightarrow$ **`47,16` vé** | `0,4677` / *(chặn trần 1,0)* |
| **Suất chưa hết vé (`is_sold_out = 0`)** | **`27.421`** | `0,08614` | **`0,03610`** | **`+58,10%`** | `13,93` $\rightarrow$ **`4,96` vé** | `0,0668` / **`+0,6162`** |

- **Cơ chế giải bài toán Cold-Start cho Phim mới tuần đầu:** Khi chưa có lag 7 ngày của chính bộ phim đó, mô hình khai thác rất hiệu quả **tín hiệu cung ứng dự kiến** (`planned_chain_mv_non_plf_shows` – mật độ suất phòng 2D mà bộ phận lập lịch phân bổ cho phim mở màn, đặc trưng quan trọng #2 của LightGBM) kết hợp lịch sử `90` ngày của tổ hợp `(origin × genre × partner_title)` và sức hút khung giờ/cụm rạp (`screen_id`, `time_slot`).

### 3. Mức độ chắc chắn
**Cao (`95%`) cho phim tuần 2+ (`MAE = 3,73` vé) và Trung bình – Khá (`85%`) cho phim mới tuần đầu (`MAE = 9,02` vé).** Tính ổn định đã được chứng minh xuyên suốt 3 lát cắt Rolling-Origin CV trước Q4/2025 (`Fold 1 Q1/2025: +48,51%`; `Fold 2 Q2/2025: +49,70%`; `Fold 3 Q3/2025: +50,45%`) trước khi chạy Holdout Q4/2025.

### 4. Giới hạn & Kiểm soát biến gây nhiễu
- **Chống rò rỉ dữ liệu tuyệt đối (`Zero Data Leakage`):** Cấm 100% việc dùng vé đặt trước (`pre-booking`) sát giờ chiếu; kiểm định tự động `assert min_observed_lag >= 7` trên cả 10 nhánh đặc trưng lịch sử đều PASS.
- **Giới hạn với hiện tượng lan truyền mạng xã hội đột biến (`Viral Word-of-Mouth`):** Ở các suất cháy vé `100%` (`n = 74`), hàm mục tiêu L1 dự báo trung vị có điều kiện nên vẫn đánh giá thấp hơn trần `100%` (`MAE = 0,430`) nếu thiếu dữ liệu buzz truyền thông ngoài rạp (trailer views, tìm kiếm Google Trends) và cần kết hợp mô hình hiệu chỉnh `Censored Demand` ở `Q4` khi đưa vào xếp phòng.

---

## Q3. Bảy nhận định trong Mục 3 đúng hay sai, đúng đến mức nào?

### 1. Kết luận (BLUF)
Sau khi kiểm chứng độc lập từng mệnh đề bằng dữ liệu sạch và kiểm định thống kê có kiểm soát biến nhiễu, **6 trên 7 nhận định nội bộ (`Nhận định 1, 2, 3, 4, 5, 6`) `BỊ BÁC BỎ`** vì chứa sai lầm nhận thức nghiêm trọng làm thất thoát hàng chục tỷ đồng mỗi năm; riêng **`Nhận định 7` (của Giám đốc Khối) `ĐƯỢC ỦNG HỘ`** về tính khả thi tăng doanh thu nhờ tối ưu hóa lịch chiếu tuần tới (`+22,26%` trên tuần thực nghiệm), nhưng kèm điều kiện bắt buộc phải làm sạch dữ liệu, hiệu chỉnh nhu cầu bị cắt và xử lý đồng thời điểm nghẽn F&B App cùng SLA bảo trì kỹ thuật.

### 2. Bằng chứng định lượng – Bảng Tổng hợp Phán quyết 7 Nhận định Nội bộ (Mục 3)

| STT | Người nêu & Nhận định nguyên văn | Nhãn Kết luận | Mức độ đúng / sai & Bằng chứng Thống kê Cốt lõi | Biến gây nhiễu đã kiểm soát & Giới hạn |
|---:|---|:-:|---|---|
| **1** | **Trưởng nhóm Lập lịch:** *“Phòng lớn phải ưu tiên phim của nhà phát hành đối tác; điều đó không ảnh hưởng doanh thu vì khách sẽ chọn suất khác.”* | **`BỊ BÁC BỎ`** | **Sai cả 2 vế:** (1) `66,27%` suất `Màn hình lớn` (`28.394/42.849` suất) bị khóa cho `partner_title = 1` với lấp đầy chỉ **`2,97%`** (riêng `8.766` suất phim đối tác yếu chỉ bán **`2,95` vé / `286` ghế = `1,03%`**). Hồi quy FE (`N = 219.017`) chứng minh bản thân phòng lớn làm **tăng doanh thu `+295.339 đ/suất`** ($p = 2,9 \times 10^{-5}$), nhưng tương tác `big_screen × partner_title` kéo tụt **`-265.517 đ/suất`** ($p = 3,5 \times 10^{-6}$). (2) Khách **không** tự chuyển hết sang suất khác: trong `3.851` suất `2D` cháy vé, có **`2.441` suất (`63,39%`)** trùng ngay khung giờ phòng lớn cùng rạp đang chiếu phim đối tác `<15%` lấp đầy, gây mất ròng **`57.933` vé (`6,113 tỷ VNĐ`)**. | Đã kiểm soát độ mạnh nội tại của phim (`open_2d_tks` tính riêng trên phòng 2D), rạp, khung giờ, loại ngày, tháng chiếu. Giới hạn: hợp đồng thực tế với NPH có thể có điều khoản phạt nếu cắt dưới mức sàn cam kết. |
| **2** | **Quản lý rạp Galaxy Trung Tâm (`C01`):** *“Suất 22h trở đi ngày thường vẫn nên giữ, vì đó là dấu hiệu rạp phục vụ cả ngày.”* | **`BỊ BÁC BỎ`** | **Sai khi áp dụng đại trà cho ngày thường:** Tại `C01`, **`2.388` suất `>= 22h` ngày thường (`Thứ 2–5` không lễ)** chỉ bán trung bình **`3,45` vé/suất** (lấp đầy **`2,62%`**), trong đó **`588` suất (`24,62%`) bán `0` vé** và **`73,95%` bán `< 5` vé**; tổng doanh thu chỉ đạt `304.700 đ/suất`, để lại **biên gộp `164.657 đ/suất`** sau khi chia 50% NPH & trừ COGS F&B — không đủ bù tiền điện máy chiếu, điều hòa trung tâm và ca trực đêm (`~350k–500k đ/suất`). Toàn chuỗi (`18.308` suất khuya ngày thường) còn tệ hơn với **`30,10%` suất bán `0` vé**! *Ngoại lệ duy nhất nên giữ:* `240` suất (`10,05%`) chiếu **Bom tấn tuần mở màn** tại `C01` (`9,01` vé/suất, biên gộp `415.696 đ`, chỉ `0,42%` suất 0 vé) và các suất `>= 22h` **Thứ Sáu–Chủ Nhật / Lễ Tết** (`18,41–24,99` vé/suất, doanh thu `1,98–2,57 triệu đ/suất`). | Xem biểu đồ [bg5_07_late_night_c01_breakeven.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_07_late_night_c01_breakeven.png). Giới hạn: DB không có sổ chi phí điện/nhân sự ca đêm theo từng phòng và khảo sát nhận diện thương hiệu, nên đã kiểm định bằng vùng độ nhạy hòa vốn OPEX `350k–500k đ/suất` + đối chiếu `32.617` review (`0` review phàn nàn thiếu suất 22h ngày thường). |
| **3** | **Trưởng nhóm Marketing:** *“Vé 45k thứ Ba là chương trình thành công nhất: số vé tăng, doanh thu tăng.”* | **`BỊ BÁC BỎ`** | **Đúng vế "số vé tăng", nhưng BỊ BÁC BỎ ở vế "doanh thu tăng & thành công nhất" trên chính các suất giảm giá 45k:** Theo mô hình nhân quả **Within-ISO-Week FE DiD** trên định dạng `2D` (`N = 78.669` suất), số vé tăng vọt **`+8,28` vé/suất** ($t = +18,67, p < 10^{-16}$), **NHƯNG** giá vé giảm `-40%` cộng cú sập **`-52,58%` chi tiêu F&B/vé** (`24.810` $\rightarrow$ `11.738 đ/vé`) khiến `F&B/suất` 2D **giảm `-33.832 đ/suất`** ($p = 1,28 \times 10^{-5}$) và **tổng doanh thu/suất 2D đứng yên / âm nhẹ (`-4.782 đ/suất`, $p = 0,864$**; gộp cả `2D + PLF` giảm giá là `-24.877 đ/suất`, $p = 0,346$). Sau khi trừ `50%` chia NPH + COGS F&B + OPEX biến đổi `5.000 đ/khách`, **lợi nhuận ròng suất 2D GIẢM `-51.216 đ/suất`** ($p = 0,00031$) và **lỗ nặng `-185.074 đ/suất`** nếu NPH áp sàn `MG 30.000 đ/vé`! Tổng doanh thu gộp Thứ Ba toàn rạp (`+80.717 đ/suất`, $p = 0,0025$) chỉ dương nhẹ nhờ hiệu ứng khách lan tỏa sang suất `3D` nguyên giá, và lợi nhuận ròng toàn rạp sau OPEX vẫn bằng 0 (`-3.085 đ/suất`, $p = 0,817$). | Đã khử hoàn toàn xu hướng suy giảm năm 2025 và nhiễu Tết T2/2024 bằng `ISO-Week FE` (so sánh Thứ Ba với Thứ 2, 4, 5 trong cùng tuần lịch), kiểm tra `Parallel Pre-Trend` ($p = 0,960$) và ăn mòn ngày lân cận ($p = 0,155$). Giới hạn: cần xác nhận điều khoản chia sẻ giá sàn `MG` thực tế trong hợp đồng từng NPH. |
| **4** | **Trưởng nhóm Ứng dụng:** *“Khách đặt vé online vẫn mua bắp nước như khách mua tại quầy.”* | **`BỊ BÁC BỎ`** | **Sai nghiêm trọng trên mọi phép đo:** Trên `2.113.414` booking nối trực tiếp, tỷ lệ mua kèm F&B (`Attach Rate`) của khách **Quầy đạt `34,90%` (`23.189 đ/vé`)**, cao gấp **`2,56 lần`** khách **Online `13,63%` (`9.041 đ/vé`**; đồng nhất ở cả `Ứng dụng 13,61%`, `Website 13,67%`, `Ví điện tử 13,62%`; Two-proportion $Z = -364,2$, Welch $t = -96,61$, Mann-Whitney $p < 10^{-300}$, Cohen's $d = -0,384$). Khi cộng đủ `100%` đơn quầy không quét vé lên cấp suất chiếu (`N = 138.532` suất), hệ số hồi quy FE của `online_ticket_share` lên tổng `F&B/vé` là **`-15.631 đ/vé`** ($t = -76,54, p < 10^{-300}$). Ngay cả ở kịch bản cực đoan gán `100%` toàn bộ `22,24 tỷ đ` F&B không quét vé cho riêng khách Online (`19.589 đ/vé`), mức này vẫn thấp hơn sàn trực tiếp của khách Quầy (`23.189 đ/vé`). Nguyên nhân gốc từ NLP: **`2.040` đánh giá** phàn nàn *"Không đặt trước bắp nước được trên app, phải xếp hàng"*. | Đã kiểm soát quy mô nhóm đi xem (`party_size` hai kênh y hệt nhau: `1,835` vs `1,836` vé/booking), rạp, khung giờ, loại ngày, thể loại phim và Thứ Ba 45k, đồng thời đóng khung độ nhạy `27,00%` đơn F&B không có `booking_id`. |
| **5** | **Quản lý rạp Galaxy Đà Nẵng (`C07`):** *“Đánh giá xấu năm 2025 là do vài khách khó tính, không phản ánh chất lượng rạp.”* | **`BỊ BÁC BỎ`** | **Sai hoàn toàn:** Phân loại NLP toàn bộ `32.617` đánh giá (`Macro F1 = 0,9566`) phát hiện đợt sự cố kỹ thuật có hệ thống kéo dài **4 tháng liên tiếp (`03/2025 – 06/2025`)** tại `C07`: tổng số review tăng gấp đôi lên `1.116` lượt, trong đó có **`439` khiếu nại lỗi Kỹ thuật (`39,34%` so với mức nền `6,21%`**, `Robust Z = 13,22 – 18,58`, $p < 10^{-30}$: *3D tối như sương* `116`, *màn hình mờ nhòe* `113`, *máy chiếu có vệt sáng* `109`, *âm thanh rè* `101`). Tỷ số lấp đầy `C07 / 8 rạp đối chứng` sụt **`-22,92%`** (`0,9681` $\rightarrow$ `0,7462`; Pearson $r = -0,8935, p = 4,16 \times 10^{-9}$; Welch $t = -5,78, p = 0,0067$), gây thiệt hại ước tính **`15.564` vé và `1,513 tỷ VNĐ`** chỉ trong 4 tháng trước khi phục hồi hoàn toàn vào `07/2025` sau khi khắc phục thiết bị. | Đã khử `365` bản ghi review trùng lặp (`DQ-12`) và dùng 8 rạp còn lại làm nhóm đối chứng Panel DiD để tách khỏi đà giảm chung của thị trường năm 2025. |
| **6** | **Trưởng nhóm Dữ liệu:** *“Số vé bán ra là nhu cầu thật; dự báo chỉ cần dựa vào số vé các tuần trước.”* | **`BỊ BÁC BỎ`** | **Sai cả 2 nguyên lý khoa học dữ liệu:** (1) Tại `4.081` suất bán hết `100%` ghế, `tickets_sold` bị chặn phải bởi sức chứa phòng, che giấu **`57.933` vé nhu cầu bị cắt (`6,113 tỷ VNĐ`**; kiểm chứng trực tiếp trên `1.330` cặp phim–rạp–giờ chiếu song song ở phòng lớn hơn chưa hết ghế cho thấy nhu cầu thực đạt `97,55 – 111,46` vé so với trần `90` ghế, kèm `763` review phàn nàn *"phim hot hết vé"*). (2) Quy tắc Baseline chỉ dựa vào tuần trước có sai số rất cao (`MAE = 14,09` vé/suất, $R^2 = -0,265$) và mù hoàn toàn trước `6.997` suất phim mới mở màn; mô hình ML đa biến giảm **`57,68%` MAE** toàn cục và **`33,17%` MAE** cho phim mới. | Đã hiệu chuẩn phương sai bằng phép biến đổi Anscombe $\sqrt{Y + 0,375}$ (tránh lỗi phồng phương sai của Log-Tobit) và khóa chặt chống rò rỉ dữ liệu $\ge 7$ ngày. |
| **7** | **Giám đốc Khối:** *“Tôi chỉ muốn biết tuần sau nên xếp lịch thế nào để bán được nhiều hơn.”* | **`ĐƯỢC ỦNG HỘ`** *(kèm điều kiện)* | **Ủng hộ tính khả thi & tác động kinh doanh trực tiếp:** Bằng bộ công cụ `Dự báo ML trước 7 ngày + Khử cắt trần Tobit + Bộ tối ưu hóa MILP HiGHS`, ta hoàn toàn xuất được lịch chiếu chi tiết tuần tới giúp **tăng `+22,26%` tổng doanh thu thực nghiệm (`+85,49 triệu đ/tuần` tại `C01`, `0` chồng giờ, dọn phòng $\ge 25$ phút, vẫn giữ `39,92%` suất đối tác)**. Tuy nhiên, nếu hiểu theo nghĩa *"chỉ xếp lại lịch thôi là đủ và không cần nền tảng dữ liệu/vận hành khác"* thì chưa trọn vẹn: lịch tối ưu chỉ phát huy khi dữ liệu đầu vào đã làm sạch (`DQ-01..13`), khử cắt trần và đi kèm sửa lỗi đặt trước F&B trên App (`+7,31 tỷ/năm`) cùng bảo trì phòng chiếu (`+1,51 tỷ/năm`). | Đã kiểm chứng cả Ex-ante (dựa trên dự báo ML) lẫn Ex-post (đối chiếu hiệu suất thực tế đạt được trong tuần `22–28/12/2025`) để tránh thiên lệch lạc quan của bộ tối ưu hóa. |

### 3. Mức độ chắc chắn
**Rất cao (`95%–99%`)** cho các Nhận định `1, 3, 4, 5, 6, 7` (có kiểm định giả thuyết nhân quả/đối chứng với $p < 0,01$ và khoảng tin cậy 95%); **Cao (`85%–90%`)** cho Nhận định `2` (dữ liệu doanh thu/lấp đầy suất `>= 22h` quá rõ ràng với `24,6%–30,1%` suất rỗng 0 vé, chỉ tham số hóa ngưỡng OPEX điện/nhân sự ca đêm).

### 4. Giới hạn & Kiểm soát biến gây nhiễu
Mỗi nhận định đều được tách riêng từng vế mệnh đề và kiểm soát biến nhiễu bằng Fixed Effects / DiD / Phân tầng độ mạnh phim thay vì so sánh trung bình thô (chi tiết tại Bảng trên và Phụ lục Phương pháp).

---

## Q4. Việc xếp phim vào phòng và giờ hiện nay có hợp lý không? Bao nhiêu nhu cầu bị mất ở các suất bán hết vé? Phòng lớn đang được dùng ra sao?

### 1. Kết luận (BLUF)
Việc xếp phim vào phòng và giờ hiện nay **BẤT HỢP LÝ NGHIÊM TRỌNG trên 3 khía cạnh**:
1. **Lệch pha ghép cặp Phòng lớn – Phim yếu:** Phòng `Màn hình lớn` (`260–300` ghế, chiếm `34,04%` tổng ghế cung ứng toàn chuỗi) chỉ đạt lấp đầy **`4,06%`** (`1,33 triệu đ/suất`) KHÔNG phải vì khán giả chê phòng lớn, mà vì **`66,27%` số suất (`28.394/42.849` suất) bị khóa cứng cho `partner_title = 1`** (trong đó `19.852` suất là phim đối tác Yếu/Trung bình chỉ bán `2,95 – 6,74` vé trong khán phòng gần 290 ghế!).
2. **Mất `57.933` vé nhu cầu bị cắt (`6,113 tỷ VNĐ`) ở phòng nhỏ:** Có **`4.081` suất bán hết `100%` ghế**, làm tràn và mất **`57.933` vé** (`4,862 tỷ đ` tiền vé + `1,251 tỷ đ` F&B), trong đó **`84,03%` (`48.682` vé) xảy ra tại các phòng `2D` nhỏ (`90–130` ghế)** và **`63,39%` (`2.441/3.851` suất `2D` cháy vé)** diễn ra ngay trong khung giờ mà phòng `Màn hình lớn` cùng rạp đang chiếu phim đối tác rỗng `> 85%` ghế!
3. **Lỗi kỹ thuật lập lịch cứng nhắc:** Tồn tại **`26.172` cặp suất chiếu bị chồng giờ vật lý** (`45.872` suất có thời gian dọn phòng `< 0` phút do áp khung lưới cố định `135` phút cho phim dài `140–155` phút) cùng **`20.232` suất chiếu rỗng `0` vé** (`9,24%` toàn hệ thống).

### 2. Bằng chứng định lượng (Số liệu, Biểu đồ & Kiểm định)
- **Biểu đồ kiểm chứng:** Xem [bg5_04_big_screen_vs_partner_and_spill.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_04_big_screen_vs_partner_and_spill.png) và [bg5_07_late_night_c01_breakeven.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_07_late_night_c01_breakeven.png).
- **Kiểm định 2 – Hồi quy Đa biến Hiệu ứng Cố định (`N = 219.017` suất, hấp thụ `cinema_id + time_slot + day_category + year_month`, sai số chuẩn gộp cụm theo `237` bộ phim):**
  * $H_0$: Sau khi kiểm soát độ mạnh nội tại của phim (`movie_strength_z`, đo độc lập trên phòng 2D 14 ngày đầu) và tuổi phim (`age_wk_capped`), loại phòng `Màn hình lớn` và sự ưu tiên `partner_title = 1` vào phòng lớn không ảnh hưởng đến số vé và doanh thu mỗi suất.
  * **Kết quả bác bỏ $H_0$ đanh thép:**
    - Trên `tickets_sold`: Hệ số bản thân `is_big_screen` bằng **`+0,12` vé** ($p = 0,818$, không hề làm mất khách!), độ mạnh phim `movie_strength_z` quyết định **`+12,15` vé / 1 SD** ($t = +50,91, p < 10^{-16}$), trong khi tương tác **`is_big_screen × partner_title` làm mất `-1,93` vé/suất** ($t = -4,39, p = 1,69 \times 10^{-5}$, 95% CI `[-2,80; -1,07]`).
    - Trên `total_rev_total`: Bản thân `is_big_screen` (khi chiếu phim thường cùng độ mạnh) tạo ra **`+295.339 VNĐ/suất` cao hơn phòng `2D`** ($t = +4,26, p = 2,90 \times 10^{-5}$, 95% CI `[+158.905; +431.774]` nhờ phụ thu định dạng phòng lớn và không bị chặn trần!), nhưng tương tác **`is_big_screen × partner_title` kéo tụt `-265.517 VNĐ/suất`** ($t = -4,75, p = 3,53 \times 10^{-6}$, 95% CI `[-375.637; -155.396]`), xóa sạch lợi thế phòng lớn!
  * **Thí nghiệm tự nhiên cặp ghép (`Matched-Pair Quasi-Experiment`):** Trong `11.705` cặp cùng `(rạp, phim, ngày, khung giờ)` chiếu đồng thời ở cả `2D` (chưa hết ghế) và `Màn hình lớn`, phòng `Màn hình lớn` bán **`16,73` vé (`1,891 triệu đ/suất`) cao hơn phòng `2D` (`16,31` vé, `1,608 triệu đ/suất`, `+17,6%` doanh thu)**. Khi suất `2D` cùng giờ bị cháy vé (`498` cặp), suất `Màn hình lớn` song song hấp thụ trung bình **`113,36` vé (`13,477 triệu đ/suất` vs `9,821 triệu đ` ở `2D`, `+37,2%` doanh thu)**!
- **Thống kê Nhu cầu bị cắt (`Anscombe Square-Root Right-Censored Tobit`) theo Loại phòng & Rạp:**
  * Phòng `2D (90 ghế)`: `26.982` vé mất (`46,57%` tổng vé mất, `2,79 tỷ đ`); `2D (110 ghế)`: `11.472` vé (`1,20 tỷ đ`); `2D (130 ghế)`: `10.228` vé (`1,08 tỷ đ`) $\rightarrow$ Cộng 3 cỡ phòng `2D` nhỏ chiếm **`84,03%` (`48.682/57.933` vé mất)**. Ngược lại, toàn bộ phòng `Màn hình lớn` (`260–300` ghế) chỉ mất `513` vé (`0,89%`).
  * Theo cụm rạp: `C01 – Galaxy Trung Tâm` mất nhiều nhất với **`18.663` vé (`1,933 tỷ VNĐ`, `1.225` suất cháy vé)**, kế đến là `C05 – Thủ Đức` (`7.597` vé, `0,814 tỷ đ`) và `C02 – Tân Bình` (`7.315` vé, `0,762 tỷ đ`).

### 3. Mức độ chắc chắn
**Rất cao (`95%`)** về chẩn đoán sai lệch phân bổ phòng/giờ và **Khá – Cao (`85%–90%`)** về quy mô tuyệt đối `57.933` vé mất (đã được kiểm định chéo bằng `1.330` cặp đối chứng phòng lớn thực tế bán `97,55` vé so với ước lượng Tobit `111,46` vé).

### 4. Giới hạn & Kiểm soát biến gây nhiễu
- **Tránh bẫy nội sinh khi đo "Độ mạnh phim":** Nếu đo độ mạnh phim bằng tổng vé trên mọi phòng, phim chiếu phòng lớn sẽ bị nhiễu sức chứa; ta đã tính `open_2d_tks` **chỉ trên phòng `2D` trong 14 ngày đầu** nên hoàn toàn ngoại sinh với quyết định xếp phòng `Màn hình lớn`.
- **Giới hạn co giãn chuyển suất:** Một phần nhỏ khách gặp suất `2D` hết ghế có thể đổi sang xem phim khác hoặc quay lại ngày hôm sau (chưa đo được nếu khách không đăng nhập `member_id`), nên khi quy đổi sang hành động `Q8` ta dùng biên độ thận trọng.

---

## Q5. Doanh thu bắp nước trên mỗi vé khác nhau thế nào theo kênh đặt vé, ngày, giờ, thể loại phim? Vì sao?

### 1. Kết luận (BLUF)
Doanh thu bắp nước bình quân toàn hệ thống đạt **`21.233 VNĐ/vé`** (`82,366 tỷ đ` F&B sạch / `3.879.198` vé, bằng `25,69%` doanh thu vé), nhưng bị kéo tụt nghiêm trọng bởi **2 lỗ hổng vận hành lớn**:
1. **Khoảng cách lớn nhất nằm ở Kênh đặt vé (`Quầy` gấp `2,56 lần` `Online`):** Trên dữ liệu nối trực tiếp (`73,00%` tổng F&B), khách mua vé tại **Quầy đạt tỷ lệ mua kèm `34,90%` (`23.189 đ/vé`)**, trong khi cả 3 kênh **Online** đồng loạt rơi xuống **`13,61%–13,67%` (`9.034 – 9.055 đ/vé`)** dù quy mô giỏ hàng khi đã mua hoàn toàn ngang nhau (`~121.850 đ/đơn`) và số vé/booking y hệt nhau (`1,835` vs `1,836`). Ngay cả sau khi cộng đủ `27,00%` đơn F&B tại quầy không quét vé và kiểm soát mọi biến nhiễu cấp suất chiếu, suất có `100%` vé Online vẫn thu kém suất `100%` vé Quầy **`-15.631 VNĐ/vé`** ($t = -76,54, p < 10^{-300}$). **Nguyên nhân gốc:** Ứng dụng/Web bị lỗi hoặc thiếu luồng đặt trước F&B mượt mà (chỉ `10,01%` đơn F&B đến từ `Đặt trước online`, tạo ra **`2.040` đánh giá phàn nàn** *"Không đặt trước bắp nước được trên app, phải xếp hàng"*), khiến khách đã mua vé online đi thẳng vào rạp thay vì xếp hàng lại ở quầy bắp nước.
2. **Theo Ngày, Giờ & Thể loại:** Phim **Hoạt hình** có `F&B/vé` cao nhất (**`24.751 đ/vé`**, cao hơn phim Hành động `19.676 đ/vé` tới **`+25,8%`**) nhờ tệp khách gia đình/trẻ em; ca **Khuya `>=22h` giảm xuống `15.791 – 18.624 đ/vé`** (khách hạn chế ăn khuya); đặc biệt vào **ngày Thứ Ba vé 45k, `F&B/vé` sụt giảm `-52,58%`** (từ `~23.600–24.900 đ/vé` ngày thường xuống chỉ còn **`11.694 – 12.274 đ/vé`**) do tệp khách săn vé rẻ 45k nhạy cảm giá không mua combo bắp nước `149k–219k` đắt gấp 3–5 lần giá vé!

### 2. Bằng chứng định lượng (Số liệu, Biểu đồ & Kiểm định)
- **Biểu đồ kiểm chứng:** Xem [bg5_05_fb_per_ticket_channel_hour_genre.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_05_fb_per_ticket_channel_hour_genre.png) và [bg5_02_film_age_decay_curve.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_02_film_age_decay_curve.png) (Hình B).

| Kênh mua vé (`fact_tickets`) | Số lượng Booking | Tổng số Vé | Số vé TB / Booking | Tỷ lệ Booking có F&B (`Attach Rate`) | F&B Đặt trước Online (`tỷ đ`) | F&B Quầy có quét vé (`tỷ đ`) | `F&B / vé` trực tiếp (`VNĐ`) | Giá trị đơn F&B khi mua (`VNĐ`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Quầy`** | `965.011` | `1.771.002` | `1,835` | **`34,90%`** | `0,000` | `41,068` | **`23.189`** | `121.940` |
| **`Ứng dụng` (App)** | `630.355` | `1.157.652` | `1,837` | **`13,61%`** | `4,516` | `5,942` | **`9.034`** | `121.914` |
| **`Website`** | `286.850` | `526.857` | `1,837` | **`13,67%`** | `2,082` | `2,688` | **`9.055`** | `121.661` |
| **`Ví điện tử đối tác`** | `231.198` | `423.687` | `1,833` | **`13,62%`** | `1,642` | `2,192` | **`9.048`** | `121.764` |
| *Cộng 3 kênh `Online`* | *`1.148.403`* | *`2.108.196`* | *`1,836`* | ***`13,63%`*** | *`8,240`* | *`10,822`* | ***`9.041`*** | *`121.816`* |

- **Kiểm định 3 – Bộ kiểm định giả thuyết & Phân tích độ nhạy 3 tầng (`H_0`: Hành vi mua F&B của khách Online bằng khách Quầy):**
  1. **Kiểm định cấp Booking trực tiếp:** Kiểm định hai tỷ lệ $Z = -364,20$ ($p < 10^{-300}$, chênh lệch `-21,27 điểm %`); trên mẫu phân tầng nguyên vẹn `263.879` booking: Welch $t = -96,61$ ($p < 10^{-300}$), Mann-Whitney $U = 6,81 \times 10^9$ ($p < 10^{-300}$), Effect size **Cohen's $d = -0,3836$**. Hồi quy FE kiểm soát `(cinema_id, time_slot, day_category, genre, is_tuesday_45k, party_size)` xác nhận khách Online có tỷ lệ đính kèm thấp hơn **`-21,10 điểm %`** (95% CI `[-21,47%; -20,72%]`, $t = -109,94$) và chi tiêu trực tiếp thấp hơn **`-17.750 đ/booking-vé`** ($t = -82,26$).
  2. **Kiểm định độ nhạy cấp Suất chiếu có gộp `182.492` đơn Quầy không quét vé (`N = 138.532` suất có $\ge 5$ vé, gia quyền theo số vé):** Khi `online_ticket_share` tăng từ Tứ phân vị 1 (`31%` Online) lên Tứ phân vị 4 (`78%` Online), không chỉ `F&B trực tiếp/vé` giảm (`17.606` $\rightarrow$ `12.647 đ/vé`) mà **phần `F&B không quét vé/vé` cũng GIẢM theo (`6.689` $\rightarrow$ `4.613 đ/vé`, hệ số FE `-4.408 đ/vé`, $t = -50,10$)**! Điều này chứng minh phần lớn `182.492` đơn bắp nước không quét vé cũng thuộc về khách mua vé tại Quầy! Hệ số hồi quy FE tổng cộng trên `fb_per_ticket_total` là **`-15.631 VNĐ/vé`** (95% CI `[-16.032; -15.230]`, $t = -76,54, p < 10^{-300}$).
  3. **Kiểm định cận trên cực đoan (`Extreme Upper-Bound Test`):** Ngay cả khi giả định phi thực tế rằng **100% toàn bộ `22.236.207.000 VNĐ` F&B không quét vé** thuộc về khách Online (`0%` thuộc khách Quầy), chi tiêu tối đa của khách Online chỉ đạt `9.041 + 22,236 tỷ / 2,108 triệu vé =` **`19.589 VNĐ/vé`** — vẫn thấp hơn đáng kể so với mức sàn tối thiểu đã xác thực của khách Quầy (**`23.189 VNĐ/vé`**)!

### 3. Mức độ chắc chắn
**Tuyệt đối chắc chắn (`99,9%`).** Kết luận bất biến qua cả kiểm định tham số, phi tham số, hồi quy hiệu ứng cố định đa chiều, phân bổ theo cửa sổ `[0, 30]` phút lẫn kiểm định cận trên cực đoan 100%, đồng thời khớp hoàn hảo với bằng chứng định tính từ đánh giá khách hàng và xu hướng vĩ mô năm 2025 (tỷ trọng vé Online tăng từ `49,52%` lên `60,29%` chính là nguyên nhân trực tiếp kéo `F&B/vé` toàn chuỗi giảm từ `22.586` xuống `19.564 đ/vé`!).

### 4. Giới hạn & Kiểm soát biến gây nhiễu
- Đã kiểm soát hoàn toàn bẫy dữ liệu khuyết `booking_id IS NULL` (`27,00%` giao dịch F&B tại quầy) và loại trừ giả thuyết "khách Quầy đi theo nhóm đông hơn khách Online" (`party_size` thực tế bằng nhau tuyệt đối `1,835` vs `1,836`).
- Giới hạn duy nhất: dữ liệu log ứng dụng chưa tách riêng tỷ lệ khách Online *"không thấy giao diện mua combo"* so với *"thấy nhưng lỗi cổng thanh toán App"* (`1.964` review báo lỗi thanh toán App), cần gắn tracking phễu chuyển đổi trên App khi triển khai sửa lỗi.

---

## Q6. Chương trình vé giá rẻ thứ Ba tác động thế nào đến số vé, doanh thu vé, bắp nước và tổng doanh thu mỗi suất?

### 1. Kết luận (BLUF)
Chương trình đồng giá vé 2D Thứ Ba `45.000đ` (áp dụng từ **`04/06/2024`**) là một **con dao hai lưỡi điển hình về quản trị doanh thu**:
- **Thành công mạnh về kích cầu lượng khách:** Theo mô hình nhân quả **Within-ISO-Week Fixed-Effects DiD** (so sánh Thứ Ba với Thứ Hai, Tư, Năm không lễ trong cùng tuần lịch, `N = 113.094` suất), chương trình giúp tăng **`+7,55` vé/suất trên toàn hệ thống** ($p < 10^{-16}$) và **`+8,28` vé/suất trên riêng định dạng `2D`** (`+85%` lượng khách so với xu hướng đối chứng!).
- **Thất bại trong việc kéo bắp nước & Không làm tăng doanh thu trên chính các suất giảm giá 45k:** Trên định dạng `2D` (`N = 78.669` suất), do `ATP` giảm `-40,2%` (`76.180` $\rightarrow$ `45.516 đ`) và `F&B/vé` sập một nửa (`24.810` $\rightarrow$ `11.738 đ/vé`, `-52,6%`), **doanh thu F&B mỗi suất 2D giảm `-33.832 VNĐ/suất`** ($p = 1,28 \times 10^{-5}$), doanh thu vé chỉ nhích nhẹ không có ý nghĩa thống kê (`+29.049 đ/suất`, $p = 0,180$), khiến **tổng doanh thu mỗi suất 2D gần như bằng 0 (`-4.782 VNĐ/suất`, $p = 0,864$)**!
- **Hiệu ứng lan tỏa bất ngờ & Cảnh báo bào mòn lợi nhuận ròng:** Xét gộp toàn rạp (bao gồm cả `3D`), tổng doanh thu gộp Thứ Ba tăng nhẹ **`+80.717 VNĐ/suất`** ($p = 0,0025$) hoàn toàn nhờ lượng khách đổ đến rạp ngày "Happy Tuesday" mua lan sang các suất **`3D` giữ nguyên giá** (`ATP = 108.470 đ`, tăng `+7,82` vé và `+937.280 đ/suất`). Tuy nhiên, sau khi trừ `50%` chia sẻ doanh thu vé cho NPH, `28%` giá vốn F&B và `5.000 đ/khách` chi phí vận hành biến đổi, **lợi nhuận đóng góp ròng của suất 2D ÂM `-51.216 VNĐ/suất`** ($p = 0,00031$) và lợi nhuận ròng toàn rạp đi ngang (`-3.085 đ/suất`, $p = 0,817$). Nếu NPH áp điều khoản giá sàn thanh toán **`MG = 30.000 đ/vé`**, mỗi suất Thứ Ba lỗ ròng **`-185.074 đ/suất` ở 2D** (`-109.946 đ/suất` toàn rạp, $p = 3,3 \times 10^{-14}$)!

### 2. Bằng chứng định lượng (Số liệu, Biểu đồ & Kiểm định)
- **Biểu đồ kiểm chứng:** Xem [bg5_03_did_tuesday_45k.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_03_did_tuesday_45k.png).
- **Kiểm định giả định nền tảng của DiD:**
  * **Xu hướng song song trước can thiệp (`Parallel Pre-Trends`, `01/2024 – 05/2024`, `N = 23.206` suất):** Hệ số tương tác `is_tuesday × month_trend` bằng `-0,0064` vé/tháng ($t = -0,05, p = 0,9604$) và `+2.892 đ/tháng` trên tổng doanh thu ($t = +0,20, p = 0,8415$) $\rightarrow$ **Chấp nhận hoàn toàn giả định Parallel Trends**.
  * **Kiểm định ăn mòn ngày lân cận (`Cannibalization Test`: Thứ Hai & Thứ Tư so với Thứ Năm sau `04/06/2024`, `N = 84.640` suất):** Hệ số `-0,41` vé/suất ($t = -1,43, p = 0,1549$, 95% CI `[-0,97; +0,16]`) $\rightarrow$ Có dấu hiệu dịch chuyển nhẹ nhưng chưa có ý nghĩa thống kê ở mức $\alpha = 5\%$; phần lớn khách tăng thêm Thứ Ba là nhu cầu mới của tệp học sinh/sinh viên/khách nhạy cảm giá.
  * **Phát hiện bẫy phân tích ngây thơ (`Naive Before-After` vs `DiD`):** Nếu chỉ nhìn Thứ Ba Trước vs Sau `04/06/2024`, tổng doanh thu/suất Thứ Ba giảm `-266.226 đ/suất` (`1,384 tr` $\rightarrow$ `1,118 tr`, `-19,2%`), dễ dẫn đến kết luận sai rằng chương trình làm sập doanh thu gộp; thực chất nhóm đối chứng Thứ 2–4–5 giảm `-451.044 đ/suất` (`1,481 tr` $\rightarrow$ `1,030 tr`) do chu kỳ thị trường chung năm 2025. Ngược lại, dùng `Raw 2×2 DiD` chưa khử nhiễu tuần sau Tết `02/2024` sẽ phóng đại lợi ích doanh thu (`+184.818 đ`); mô hình **Within-ISO-Week FE DiD** (gộp cụm sai số theo `390` ngày chiếu) cho ước lượng sạch nhất:

| Chỉ số đầu ra mỗi suất chiếu | **Định dạng 2D – Đối tượng giảm giá 45k** (`N = 78.669` suất) | `95% Cluster CI` & $p$-value (2D) | **Toàn bộ định dạng 2D + PLF + 3D** (`N = 113.094` suất) | `95% Cluster CI` & $p$-value (Toàn rạp) |
|---|---|---|---|---|
| **1. Số vé bán / suất (`tickets_sold`)** | **`+8,28` vé** | `[+7,41; +9,15]` ($p < 10^{-16}$) | **`+7,55` vé** | `[+6,78; +8,31]` ($p < 10^{-16}$) |
| **2. Doanh thu vé / suất (`ticket_revenue`)** | `+29.049 đ` *(không YNTK)* | `[-13.481; +71.579]` ($p = 0,1801$) | **`+106.679 đ`** | `[+65.506; +147.852]` ($p = 5,47 \times 10^{-7}$) |
| **3. Doanh thu F&B / suất (`fb_rev_allocated`)** | **`-33.832 đ`** *(giảm YNTK)* | `[-48.877; -18.787]` ($p = 1,28 \times 10^{-5}$) | **`-25.962 đ`** | `[-39.275; -12.649]` ($p = 1,47 \times 10^{-4}$) |
| **4. Tổng doanh thu gộp / suất (`total_rev_total`)** | **`-4.782 đ`** *(đi ngang)* | `[-59.543; +49.978]` ($p = 0,8638$) | **`+80.717 đ`** | `[+28.484; +132.950]` ($p = 0,0025$) |
| *Độ nhạy A: Biên gộp (`50%` Vé + `72%` F&B)* | `-9.834 đ` | `[-40.107; +20.439]` ($p = 0,5234$) | **`+34.647 đ`** | `[+5.945; +63.348]` ($p = 0,0181$) |
| *Độ nhạy B: LN ròng sau OPEX biến đổi `5k/khách`* | **`-51.216 đ`** *(lỗ ròng)* | `[-78.894; -23.538]` ($p = 0,00031$) | `-3.085 đ` *(bằng 0)* | `[-29.210; +23.040]` ($p = 0,8165$) |
| *Độ nhạy C: LN ròng nếu NPH áp sàn `MG 30k/vé`* | **`-185.074 đ`** *(lỗ nặng)* | `[-215.907; -154.242]` ($p < 10^{-16}$) | **`-109.946 đ`** | `[-137.376; -82.515]` ($p = 3,31 \times 10^{-14}$) |

### 3. Mức độ chắc chắn
**Rất cao (`95%`)** đối với 4 chỉ số doanh thu & sản lượng quan sát (hệ số nhất quán giữa `ISO-Week FE` và `Year-Month FE`, `390` cụm ngày); **Trung bình – Cao (`85%`)** đối với lợi nhuận ròng (đã đóng khung bằng 3 kịch bản chi phí tham số hóa rõ ràng).

### 4. Giới hạn & Kiểm soát biến gây nhiễu
- Thời điểm `04/06/2024` trùng đúng đầu mùa nghỉ hè học sinh (tháng 6–8): việc sử dụng **`ISO-Week Fixed Effects`** đã loại bỏ triệt để nhiễu mùa hè vì các ngày đối chứng Thứ Hai, Tư, Năm nằm trong **cùng tuần hè** với ngày Thứ Ba đó! Ngoài ra đã loại trừ toàn bộ ngày Thứ Ba trùng nghỉ lễ Quốc khánh (`03/09/2024`, `02/09/2025`).

---

## Q7. Đánh giá trực tuyến nói gì về từng rạp (phân loại bằng AI)? Có rạp nào có vấn đề bất thường trong một giai đoạn không, và ảnh hưởng đến doanh thu ra sao?

### 1. Kết luận (BLUF)
Hệ thống phân loại chủ đề AI/NLP trên toàn bộ **`32.617` đánh giá trực tuyến** (`32.252` bản ghi duy nhất sau khi khử `365` bản ghi gửi đúp) đạt độ chính xác **Out-of-Fold `Macro F1 = 0,9566` và `Weighted F1 = 0,9566`** trên bộ nhãn chuẩn 300 mẫu phân tầng (vượt xa ngưỡng bắt buộc `0,80`), chỉ ra bức tranh hai tầng rất rõ:
1. **Toàn hệ thống 8 rạp bình thường (`C01–C06, C08, C09`):** Cơ cấu chủ đề phân bố đồng đều tuyệt đối quanh **Bắp nước & Giá cả (`28,3%–31,0%`**, phàn nàn giá bắp nước đắt & khen vé Thứ Ba rẻ), **Cơ sở vật chất & Vệ sinh (`18,3%–20,4%`**, nhà vệ sinh/ghế cũ/máy lạnh), **Ứng dụng & Đặt vé (`17,0%–17,9%`**, nổi bật **`2.040` phàn nàn không đặt trước được F&B trên App** và **`1.964` lỗi thanh toán App**), **Nhân viên (`12,9%–14,5%`**, chủ đề tích cực nhất với điểm TB `3,72/5`), **Lịch chiếu/Phim (`10,1%–11,4%`)** và **Kỹ thuật nghe nhìn ở mức nền thấp (`7,8%–9,1%`)**.
2. **Sự cố bất thường nghiêm trọng duy nhất tại `C07 – Galaxy Đà Nẵng` giai đoạn `03/2025 – 06/2025` (4 tháng liên tiếp):** Khiếu nại chủ đề **Kỹ thuật / Máy chiếu / 3D / Âm thanh** tại `C07` vọt từ mức nền **`6,21%`** lên **`39,34%`** (`439/1.116` đánh giá; đỉnh tháng `03/2025` đạt **`43,82%`**, `Robust Z-score = 18,58`!). Sự cố kéo tỷ số lấp đầy của `C07` so với 8 rạp đối chứng sụt giảm **`-22,92%`** (`0,9681` $\rightarrow$ `0,7462`; tương quan cùng tháng Pearson $r = -0,8935, p = 4,16 \times 10^{-9}$, hiệu ứng truyền miệng xấu còn kéo trễ 1 tháng với Lag-1 $r = -0,6408, p = 0,00099$), gây **mất ước tính `15.564` vé và `1.513.234.266 VNĐ` (`-23,50%` doanh thu kỳ vọng)** trước khi phục hồi trở lại mức bình thường (`0,923 – 1,103`) từ tháng **`07/2025`** sau khi khắc phục kỹ thuật.

### 2. Bằng chứng định lượng (Số liệu, Biểu đồ & Kiểm định)
- **Biểu đồ & Bộ nhãn chuẩn:** Xem [bg5_06_danang_c07_reviews_vs_occupancy.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_06_danang_c07_reviews_vs_occupancy.png), [reviews_golden_set.csv](file:///d:/bài%20tập%20cuối%20môn%20da301/data/processed/reviews_golden_set.csv) (`N = 300` đánh giá phân tầng, `36,0%` câu ghép đa mệnh đề khó) và `data/processed/nlp_reviews_summary.json`.

| Mã chủ đề NLP | Tên chủ đề tiếng Việt | Precision (5-Fold OOF) | Recall (5-Fold OOF) | **F1-Score** (`N=300` Golden) | Số đánh giá toàn tập (`32.617`) | Tỷ trọng (`%`) | Điểm sao TB (`1–5`) | `%` Đánh giá 1–2 sao |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Ky_thuat_Nghe_nhin` | Kỹ thuật / Máy chiếu / Âm thanh / 3D | `0,9608` | `0,9800` | **`0,9703`** | `3.338` *(đa nhãn: 3.595)* | `10,23%` | **`2,62`** | **`57,22%`** |
| `Ung_dung_Dat_ve` | Ứng dụng (App) & Đặt vé / F&B Online | `0,9423` | `0,9800` | **`0,9608`** | `5.616` *(đa nhãn: 6.131)* | `17,22%` | **`2,71`** | **`55,16%`** |
| `Bap_nuoc_Gia_ca` | Bắp nước (F&B) & Giá cả | `0,9600` | `0,9600` | **`0,9600`** | `9.419` *(đa nhãn: 11.920)* | `28,88%` | `3,27` | `36,81%` |
| `Co_so_vat_chat_Ve_sinh` | Cơ sở vật chất / Ghế ngồi / Vệ sinh | `1,0000` | `0,9200` | **`0,9583`** | `6.232` *(đa nhãn: 7.521)* | `19,11%` | `2,91` | `47,87%` |
| `Lich_chieu_Phim` | Lịch chiếu & Nội dung phim | `0,9245` | `0,9800` | **`0,9515`** | `3.527` *(đa nhãn: 4.491)* | `10,81%` | `2,75` | `52,51%` |
| `Nhan_vien_Dich_vu` | Nhân viên & Thái độ phục vụ | `0,9583` | `0,9200` | **`0,9388`** | `4.485` *(đa nhãn: 5.475)* | `13,75%` | **`3,72`** | `21,16%` |
| **Tổng thể / Trung bình** | **6 chủ đề vận hành rạp** | **`0,9577`** | **`0,9567`** | **`Macro F1 = 0,9566`** | **`32.617`** | **`100,0%`** | **`3,05`** | **`43,4%`** |

- **Giải phẫu 4 lỗi thiết bị cụ thể trong đợt bùng phát `03–06/2025` tại `C07 – Galaxy Đà Nẵng` (`439` đánh giá lỗi kỹ thuật, đã ẩn danh 100%):**
  * *"Hình bị tối, xem 3D như xem trong sương"*: **`116` lượt**
  * *"Màn hình bị mờ, hình nhòe cả buổi"*: **`113` lượt**
  * *"Máy chiếu có vệt sáng giữa màn hình"*: **`109` lượt**
  * *"Âm thanh rè, lúc to lúc nhỏ"*: **`101` lượt**
  * Diễn biến theo tháng tại `C07`: `02/2025` (`5,77%` lỗi kỹ thuật, tỷ số lấp đầy `0,909`) $\rightarrow$ **`03/2025` (`43,82%`, `Z = 18,58`, tỷ số lấp đầy rơi xuống `0,715`)** $\rightarrow$ **`04/2025` (`41,32%`, `Z = 17,35`, tỷ số `0,712`)** $\rightarrow$ **`05/2025` (`38,73%`, `Z = 16,07`, tỷ số `0,701`)** $\rightarrow$ **`06/2025` (`32,95%`, `Z = 13,22`, tỷ số `0,857`)** $\rightarrow$ **`07/2025` (`8,97%`, phục hồi về `0,923`)** $\rightarrow$ `08/2025` (`8,15%`, tỷ số `0,985`).

### 3. Mức độ chắc chắn
**Rất cao (`95%`).** Mô hình ML phân loại văn bản (`TF-IDF Word 1-3g + Char 3-5g + LogisticRegression`) được đánh giá hoàn toàn Out-of-Fold không dùng từ khóa cứng trong bộ phân loại ML, và tổn thất kinh doanh tại `C07` không chỉ thể hiện ở cú rơi vào tháng `03/2025` mà còn được xác nhận đối xứng qua **cú hồi phục ngay khi lỗi kỹ thuật chấm dứt vào tháng `07/2025`** (thiết kế tự nhiên *On-Off Reversal* mạnh hơn hẳn tương quan thông thường).

### 4. Giới hạn & Kiểm soát biến gây nhiễu
- Văn bản đánh giá không gắn `screen_id` cụ thể của phòng chiếu bị lỗi máy chiếu/3D tại `C07`; ở `BG8` ta thiết kế quy trình Swimlane để Quản lý rạp khoanh vùng ngay phòng chiếu `3D / Màn hình lớn` liên quan trong vòng `< 24h` khi hệ thống NLP phát cảnh báo tuần.
- Đã chuẩn hóa theo tỷ số `C07 / Trung bình 8 rạp khác` để loại trừ hoàn toàn ảnh hưởng của mùa phim chung toàn quốc trong các tháng `03–06/2025`.

---

## Q8. Đề xuất lịch chiếu mẫu cho một tuần của một rạp và 4 hành động ưu tiên, kèm ước tính doanh thu tăng thêm

### 1. Kết luận (BLUF)
1. **Lịch chiếu mẫu 1 tuần tối ưu (`C01 – Galaxy Trung Tâm`, tuần `22/12 – 28/12/2025`):** Sử dụng bộ giải quy hoạch nguyên nhị phân **SciPy HiGHS MILP** trên đầu vào dự báo 7 ngày đã khử cắt trần (`proposed_schedule_sample.csv`), **Kịch bản Đề xuất Chuẩn A** giảm nhẹ từ `272` xuống **`263` suất** nhưng **xóa sạch `100%` (`26` $\rightarrow$ `0`) cặp suất chồng giờ** (đảm bảo $\ge 25$ phút dọn phòng), giữ nguyên cam kết **`39,92%` suất cho phim đối tác** (`>= 30%` sàn hợp đồng) bằng cách chuyển phim đối tác yếu về khung/phòng phù hợp và mở khóa phòng `Màn hình lớn (C01-S1, 280 ghế)` cho phim ăn khách khung Prime-Time. Kết quả nâng lấp đầy phòng lớn từ **`3,98%` lên `11,59%` (gấp `2,9 lần`)**, thu thêm **`+750` đến `+907` vé** và tăng tổng doanh thu tuần thêm **`+85.493.033 VNĐ` (`+22,26%` theo kiểm chứng hậu nghiệm Ex-post)** đến **`+97.211.733 VNĐ` (`+23,07%` theo dự báo Ex-ante)**. Nếu nới sàn đối tác và cắt 4 suất khuya ngày thường `< 8` khách (**Kịch bản B**, `259` suất), doanh thu vẫn tăng **`+81,36 triệu đ/tuần` (`+21,18%`)** đồng thời tiết kiệm thêm 14 suất vận hành phòng chiếu.
2. **Bốn (04) Hành động Ưu tiên Toàn Hệ thống (9 cụm rạp):** Mang lại tổng tiềm năng doanh thu & hiệu quả ròng tăng thêm ước tính **`+25,33 tỷ VNĐ/năm` ở kịch bản Cơ sở** (dải bất định từ **`+13,74 tỷ VNĐ/năm` Thận trọng** đến **`+37,29 tỷ VNĐ/năm` Lạc quan**, tương đương **`+7,8%` đến `+21,2%`** trên nền doanh thu năm 2025 là `175,79 tỷ VNĐ`).

### 2. Bằng chứng định lượng – Lịch Chiếu Mẫu 1 Tuần tại `C01` & Lộ trình 4 Hành động Ưu tiên

#### A. Đối chiếu Lịch Thực tế vs. Lịch Đề xuất Tối ưu (`C01 – Galaxy Trung Tâm`, `22/12 – 28/12/2025`)
*(Chi tiết từng suất chiếu lưu tại [proposed_schedule_sample.csv](file:///d:/bài%20tập%20cuối%20môn%20da301/data/processed/proposed_schedule_sample.csv) và biểu đồ [bg4_04_schedule_optimization_comparison.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg4_04_schedule_optimization_comparison.png))*

| Chỉ tiêu vận hành & Tài chính tuần (`22/12 – 28/12/2025`) | Lịch Thực tế (`Actual`) | **Lịch Đề xuất A (Tuân thủ `>=30%` Phim đối tác)** | **Lịch Đề xuất B (Nới sàn ĐT + Cắt khuya rỗng)** | Thay đổi Kịch bản Chuẩn A vs Thực tế |
|---|---:|---:|---:|---:|
| **Tổng số suất chiếu trong tuần** | `272` suất | **`263` suất** | `259` suất | `-9` suất lãng phí (`-3,3%`) |
| **Số cặp suất chồng giờ vật lý (`< 0` phút nghỉ)** | `26` cặp (`35` cặp `<20p`) | **`0` cặp** *(min `25` phút dọn phòng)* | **`0` cặp** *(min `25` phút)* | **Xóa bỏ `100%` lỗi chồng giờ** |
| **Tỷ trọng suất `partner_title = 1` toàn rạp** | `41,54%` (`113` suất) | **`39,92%`** (`105` suất) | `38,22%` (`99` suất) | Giữ vững cam kết NPH (`>= 30%`) |
| **Lấp đầy phòng `Màn hình lớn (C01-S1, 280 ghế)`** | `3,98%` *(Ex-ante: 5,14%)* | **`11,59%`** *(Ex-ante: 13,27%)* | `11,43%` *(Ex-ante: 13,15%)* | **`+7,61 điểm %` (`2,91×`)** |
| **Lấp đầy tổng thể toàn rạp `C01`** | `11,05%` | **`13,58%`** *(Ex-ante: 14,67%)* | **`13,60%`** *(Ex-ante: 14,74%)* | **`+2,53 điểm %`** |
| **Tổng số vé bán (Ex-post thực chứng / Ex-ante)** | `3.958` / `4.180` vé | **`4.708` / `5.087` vé** | `4.665` / `5.057` vé | **`+750` đến `+907` vé/tuần** |
| **Doanh thu Vé + Bắp nước (Ex-post thực chứng)** | `384.145.000 đ` | **`469.638.033 đ`** | `465.503.499 đ` | **`+85.493.033 đ` (`+22,26%`)** |
| **Doanh thu Vé + Bắp nước (Ex-ante dự báo ML)** | `421.453.525 đ` | **`518.665.258 đ`** | `515.846.408 đ` | **`+97.211.733 đ` (`+23,07%`)** |

#### B. Bảng 4 Hành động Ưu tiên Toàn Hệ thống & Ước tính Doanh thu / Hiệu quả Tăng thêm Hàng năm

| Ưu tiên | Hành động Đề xuất Cụ thể & Chủ sở hữu | Vấn đề gốc giải quyết (Dẫn chứng `Q1–Q7`) | Ước tính Tăng thêm / Năm (Thận trọng – **Cơ sở** – Lạc quan) | Cơ sở tính toán & Kế hoạch Thí điểm |
|---:|---|---|---:|---|
| **1** | **Triển khai Bộ Tối ưu Lập lịch Tuần bằng Dự báo ML Không cắt trần & Chuyển cam kết Phim đối tác từ "Khóa Phòng lớn" sang "Cam kết Tỷ trọng Suất toàn rạp"** *(Trưởng nhóm Lập lịch & Dữ liệu)* | `66,27%` suất Phòng lớn bị khóa cho `partner_title=1` (`2,97%` lấp đầy), mất `57.933` vé cháy ghế ở phòng 2D nhỏ & `26.172` cặp chồng giờ (`Q2, Q4, NĐ1, NĐ6`). | `+7,03 tỷ` – **`+14,06 tỷ`** – `+21,09 tỷ đ/năm` | Thí điểm tuần tại `C01` đạt `+22,26%`; ngoại suy thận trọng mức tăng **`+4%` – `+8%` – `+12%`** trên nền doanh thu 2025 (`175,79 tỷ đ`). Thí điểm 4 tuần tại `C01, C02, C05` trước khi nhân rộng 9 rạp. |
| **2** | **Tích hợp Đặt trước Combo Bắp nước 1-Chạm ngay trong Luồng Thanh toán Vé trên App/Web/Ví & Mở làn nhận nhanh `Fast-Track QR` tại quầy** *(Trưởng nhóm Ứng dụng & Vận hành F&B)* | `Attach Rate` kênh Online chỉ đạt `13,63%` vs Quầy `34,90%` (hệ số FE `-15.631 đ/vé`; `2.040` review phàn nàn không đặt trước được F&B trên App & `1.964` lỗi TT App – `Q5, NĐ4`). | `+4,06 tỷ` – **`+7,31 tỷ`** – `+10,55 tỷ đ/năm` *(biên gộp ~72%!)* | Năm 2025 có `1.047.163` vé Online × khoảng hụt `15.631 đ/vé` = **`16,37 tỷ đ/năm` dư địa trực tiếp**; thu hẹp **`25%` – `45%` – `65%`** khoảng cách nhờ UX gợi ý combo tự động theo `party_size` & khắc phục lỗi cổng thanh toán. |
| **3** | **Tái cấu trúc Thứ Ba 45k thành Gói bán chéo *"Happy Tuesday Vé + Mini Combo Bắp nước 79k–99k"* & Cắt `90%` Suất `>= 22h` Ngày thường chiếu phim cũ** *(Trưởng nhóm Marketing & Quản lý Cụm rạp)* | `F&B/vé` Thứ Ba sụt `-52,6%` (`24,8k -> 11,7k`) làm LN ròng suất 2D âm `-51,2k/suất`; `18.308` suất `>= 22h` ngày thường toàn chuỗi có `30,10%` suất bán `0` vé (`Q6, NĐ2, NĐ3`). | `+1,55 tỷ` – **`+2,45 tỷ`** – `+3,40 tỷ đ/năm` | Khôi phục `+4.000..+6.500..+9.000 đ F&B/vé` trên `~200.000` vé Thứ Ba/năm (`+0,8..1,3..1,8 tỷ đ`) + dịch chuyển khách về suất `20h30` & tiết kiệm điện lạnh/nhân sự từ cắt `~8.200` suất khuya rỗng/năm (`+0,75..1,15..1,60 tỷ đ` hiệu quả ròng). |
| **4** | **Kích hoạt Cảnh báo Sớm AI/NLP Đánh giá Trực tuyến hàng tuần (`Robust Z > 3,0`) kết hợp SLA Bảo trì Máy chiếu / 3D / Âm thanh `< 72 giờ`** *(Giám đốc Vận hành Kỹ thuật & Quản lý Rạp)* | Sự cố máy chiếu vệt sáng/3D tối/âm thanh rè tại `C07 – Đà Nẵng` âm ỉ suốt **4 tháng (`03–06/2025`)** không được xử lý sớm, kéo lấp đầy sụt `-22,92%` (`Q7, NĐ5`). | `+1,10 tỷ` – **`+1,51 tỷ`** – `+2,25 tỷ đ/năm` | Bảo vệ doanh thu khỏi lặp lại 1–1,5 đợt sự cố kéo dài tương đương đợt `C07` (`1,513 tỷ đ` doanh thu mất đã kiểm chứng bằng Panel DiD, $p = 0,0067$) nhờ phát hiện ngay từ tuần đầu tiên. |
| **Tổng** | **Cộng 4 Hành động Ưu tiên (Toàn chuỗi 9 cụm rạp thí điểm)** | **Giải quyết đồng bộ Cung lịch chiếu – F&B Số – Định giá Thứ Ba – Chất lượng Kỹ thuật** | **`+13,74 tỷ`** – **`+25,33 tỷ`** – **`+37,29 tỷ đ/năm`** | **Tương đương tăng `+7,8%` – `+14,4%` – `+21,2%` quy mô tổng doanh thu năm 2025 (`175,79 tỷ đ`).** |

### 3. Mức độ chắc chắn
**Cao (`85%–90%`)** cho Hành động 2, 3, 4 (dựa trực tiếp trên dòng tiền/sản lượng tổn thất thực tế đã đo lường bằng hồi quy hiệu ứng cố định) và **Khá – Cao (`80%–85%`)** cho Hành động 1 khi nhân rộng toàn năm (tuần mẫu `22–28/12/2025` là tuần cao điểm cuối năm có hiệu ứng đòn bẩy phòng lớn cao `+22,26%`, nên khi quy đổi ra cả năm bao gồm cả tuần thấp điểm, nhóm đã chủ động chiết khấu thận trọng về dải `+4% – +8% – +12%`).

### 4. Giới hạn & Kiểm soát biến gây nhiễu
- **Tương tác không cộng ngang tuyệt đối:** Khi Hành động 1 tăng thêm lượng vé bán (nhất là qua kênh Online), Hành động 2 (mở đặt trước F&B trên App) sẽ cộng hưởng nhân đôi hiệu quả; ngược lại ở tuần không có phim bom tấn nào ra mắt, việc mở khóa phòng lớn sẽ cho mức tăng thấp hơn tuần cao điểm. Do đó phải chạy **A/B Test / Thí điểm theo cụm rạp đối chứng (Matched-Cinema Pilot)** trong 4–6 tuần trước khi áp dụng đại trà.

---

## Phụ lục Phương pháp Thống kê & Kiểm chứng Giả định (Methodology Appendix)

1. **Hồi quy Hiệu ứng Cố định Đa chiều (`Multi-way Fixed-Effects OLS via Frisch-Waugh-Lovell`) & Sai số Chuẩn Gộp cụm (`Cluster-Robust SE`):**
   - Toàn bộ mô hình kiểm định `Test 1 (DiD Thứ Ba 45k)`, `Test 2 (Phòng lớn vs Phim đối tác)` và `Test 3 (F&B Online vs Quầy)` được ước lượng bằng phép chiếu lặp Frisch-Waugh-Lovell hấp thụ chính xác hiệu ứng cố định đa chiều (`iso_year_week` hoặc `year_month`, `cinema_id`, `screen_type`, `time_slot`, `genre`), hội tụ khớp `100%` tới `0,01 VNĐ` với ma trận nghịch đảo giả Moore-Penrose đầy đủ.
   - Phương sai sai số chuẩn sử dụng công thức **Liang-Zeger Cluster-Robust Sandwich Estimator** kèm hiệu chỉnh bậc tự do mẫu hữu hạn $\frac{G}{G-1}\frac{N-1}{N-K}$, gộp cụm theo `show_date` (`G = 390` hoặc `731` ngày) để xử lý tự tương quan chéo giữa các suất chiếu trong cùng một ngày, hoặc gộp cụm theo `movie_id` (`G = 237` phim) ở `Test 2` để xử lý tương quan nội bộ từng bộ phim.
2. **Xử lý Cỡ mẫu nhỏ (`Empirical Bayes & Wilson Score 95% CI`):**
   - Tỷ lệ nhị thức dùng công thức **Wilson Score** không bị suy biến ở biên `0%` hoặc `100%`; xếp hạng đa thực thể dùng co rút **Empirical Bayes** với trọng số tin cậy $B_i = \frac{n_i}{n_i + k}$ ($k = \max(\hat{\sigma}^2_{\text{within}}/\hat{\tau}^2_{\text{between}}, 40)$) để ngăn các phim/phòng chiếu ít suất chiếm đỉnh/đáy bảng xếp hạng do nhiễu ngẫu nhiên.
3. **Kiểm định Bộ phân loại NLP (`5-Fold Stratified Out-of-Fold Cross-Validation`):**
   - Bộ nhãn chuẩn `data/processed/reviews_golden_set.csv` (`300` đánh giá, `50` mẫu/chủ đề, cố định `36,0%` câu ghép đa mệnh đề) được kiểm định chéo 5-Fold phân tầng; mô hình học máy chỉ dùng biểu diễn `TF-IDF (Word 1–3 grams + Char_wb 3–5 grams)` + `rating` + `platform` đưa vào `LogisticRegression` đa lớp (không cài luật từ khóa vào mô hình dự báo để đánh giá trung thực khả năng khái quát hóa), đạt `Accuracy = 95,67%`, `Macro F1 = 0,9566`, `Weighted F1 = 0,9566`.
4. **Danh mục Tệp Đầu ra Giai đoạn 4 (`BG5`):**
   - Mã nguồn tái lập 100%: [06_nlp_reviews.py](file:///d:/bài%20tập%20cuối%20môn%20da301/src/06_nlp_reviews.py), [07_diagnostic_analysis.py](file:///d:/bài%20tập%20cuối%20môn%20da301/src/07_diagnostic_analysis.py), [07b_refresh_bg5_charts.py](file:///d:/bài%20tập%20cuối%20môn%20da301/src/07b_refresh_bg5_charts.py).
   - Dữ liệu & Log JSON kiểm chứng: [reviews_golden_set.csv](file:///d:/bài%20tập%20cuối%20môn%20da301/data/processed/reviews_golden_set.csv), [reviews_classified_full.parquet](file:///d:/bài%20tập%20cuối%20môn%20da301/data/processed/reviews_classified_full.parquet), [nlp_reviews_summary.json](file:///d:/bài%20tập%20cuối%20môn%20da301/data/processed/nlp_reviews_summary.json), [diagnostic_bg5_results.json](file:///d:/bài%20tập%20cuối%20môn%20da301/data/processed/diagnostic_bg5_results.json).
   - Bộ 7 biểu đồ PNG 300 DPI chuẩn BLUF tại `deliverables/charts/`:
     1. [bg5_01_heatmap_occupancy_dow_hour.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_01_heatmap_occupancy_dow_hour.png)
     2. [bg5_02_film_age_decay_curve.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_02_film_age_decay_curve.png)
     3. [bg5_03_did_tuesday_45k.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_03_did_tuesday_45k.png)
     4. [bg5_04_big_screen_vs_partner_and_spill.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_04_big_screen_vs_partner_and_spill.png)
     5. [bg5_05_fb_per_ticket_channel_hour_genre.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_05_fb_per_ticket_channel_hour_genre.png)
     6. [bg5_06_danang_c07_reviews_vs_occupancy.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_06_danang_c07_reviews_vs_occupancy.png)
     7. [bg5_07_late_night_c01_breakeven.png](file:///d:/bài%20tập%20cuối%20môn%20da301/deliverables/charts/bg5_07_late_night_c01_breakeven.png)
