# BG3 – Báo cáo Chất lượng Dữ liệu, Đối soát Làm sạch & Mô hình Hóa (`fact_showtimes`)
**Dự án:** DA301 – Đề 08: Galaxy Cinema (`GLX-OPS-DA-08`)  
**Mã nguồn thực thi:** `src/02_clean_and_model.py` (DuckDB 2.0.1 + Apache Parquet ZSTD)  
**Cơ sở dữ liệu đầu ra:** `data/processed/galaxy_clean.duckdb`  
**Bảng trung tâm phân tích:** `data/processed/fact_showtimes.parquet` (`219.017` dòng × `61` cột; dung lượng `8,62 MB`)  
**Tệp log đối soát máy:** `data/processed/cleaning_reconciliation.json`  
**Ngày thực hiện:** `2026-12-15`

---

## 1. Đánh giá Chất lượng Dữ liệu Trước và Sau Làm sạch theo 5 Chiều (5 Data Quality Dimensions)

| Chiều chất lượng | Tình trạng TRƯỚC làm sạch (`raw.*` – 4.971.880 dòng) | Tình trạng SAU làm sạch (`galaxy_clean.duckdb` – 4.966.515 dòng) | Cách đo & Bằng chứng kiểm chứng |
|---|---|---|---|
| **1. Tính Đầy đủ**<br>*(Completeness)* | - `showtimes.seats_available`: khuyết ngầm dưới dạng `= 0` ở **`472` suất** (`417` suất có bán `7.795` vé thật).<br>- `members.birth_year`: khuyết ngầm dưới dạng placeholder `0` (`498`), `1900` (`517`), `2030` (`530`) = **`1.545` hồ sơ**.<br>- `concessions.booking_id`: trống **`182.492` đơn** (`27,01%`) do khách mua tại Quầy không quét vé.<br>- `tickets.member_id`: trống **`2.331.252` dòng** (`60,02%` – khách vãng lai hợp lệ). | - `100%` (`219.017/219.017`) suất chiếu có `seats_available > 0` chuẩn xác từ `screens.seats_capacity`.<br>- `1.545` giá trị `birth_year` giả tạo được chuẩn hóa về `NULL` tường minh kèm cờ `is_birth_year_invalid = 1` (**không xóa khách hàng**).<br>- `100%` (`182.492/182.492`) đơn F&B thiếu `booking_id` được phân bổ vào suất chiếu thực tế (`fb_rev_unlinked_allocated`), giữ tách biệt với `fb_rev_direct`. | `COUNT(*) FILTER (WHERE seats_available <= 0) = 0`; tỷ lệ khớp phân bổ F&B không mã đạt `100,0000%` (`0` đơn mồ côi). |
| **2. Tính Không Trùng lặp**<br>*(Uniqueness / Deduplication)* | - `tickets.ticket_id`: vi phạm khóa chính với **`5.000` dòng nhân bản** (`10.000` dòng liên quan; phồng ảo `+410.748.000 VNĐ`; `23` cặp trùng bị ghi đè giá `0đ` ở 1 bản sao).<br>- `online_reviews`: **`365` dòng dư** lặp y hệt `(cinema_id, review_date, platform, rating, review_text)` do lỗi gửi đúp/retry. | - `100%` bảng đạt khóa chính duy nhất tuyệt đối (`fact_tickets`: **`3.879.198` `ticket_id` duy nhất**; `fact_online_reviews`: **`32.252` đánh giá duy nhất**).<br>- Toàn bộ `5.000` vé trùng và `365` review trùng được lưu riêng tại `audit_removed_tickets` và `audit_removed_reviews` để truy vết kiểm toán. | `COUNT(*) - COUNT(DISTINCT ticket_id) = 0` trên `fact_tickets`; bảo toàn đủ `23/23` vé có giá thực `> 0` trong các cặp trùng lệch giá. |
| **3. Tính Hợp lệ**<br>*(Validity)* | - `concessions.amount`: **`1.401` dòng** sai đơn vị tiền tệ (nhân thừa `1.000` lần: `39 triệu – 438 triệu VNĐ/đơn`), làm tổng F&B thô phồng gấp **`3,07 lần`** (`252,69 tỷ` thay vì `82,37 tỷ VNĐ`).<br>- `tickets.price_paid`: **`7.870` dòng thô** (`7.847` vé sạch) bị ghi `price_paid = 0`.<br>- `members.birth_year`: `1.545` dòng ngoài miền tuổi thật `[1965..2011]`. | - `100%` (`675.756`) giao dịch F&B có đơn giá `amount / quantity` khớp tuyệt đối 6 mức giá niêm yết (`39k, 55k, 69k, 89k, 149k, 219k`).<br>- `100%` (`3.879.198`) vé sạch có `price_paid` hợp lệ trong `[43.000 .. 138.000 VNĐ]` (giữ song song `price_paid_unimputed` cho phân tích độ nhạy).<br>- `100%` `birth_year` khác `NULL` nằm trong `[1965..2011]`. | Kiểm định `min(occupancy_rate) = 0.0000`, `max(occupancy_rate) = 1.0000`, `0` suất âm hoặc `> 1`. |
| **4. Tính Nhất quán**<br>*(Consistency)* | - `tickets.booking_ts`: trộn 2 định dạng chuỗi `YYYY-MM-DD HH:MM` (`88%`) và `DD/MM/YYYY HH:MM` (`12%` – **`466.064` dòng**).<br>- `tickets.channel`: tách thành 8 nhãn do **`11.758` dòng** viết thường (`quầy`, `ứng dụng`, `website`, `ví điện tử đối tác`).<br>- `973` suất có số vé thô `> seats_available` (`559` suất `> screens.seats`). | - Toàn bộ cột thời gian (`booking_ts`, `show_start`, `show_end`, `txn_ts`, `release_date`, `join_date`, `review_date`) chuẩn hóa `100%` kiểu `TIMESTAMP` / `DATE` ISO-8601.<br>- `tickets.channel` đồng nhất 100% về đúng 4 nhãn chuẩn (`Quầy`, `Ứng dụng`, `Website`, `Ví điện tử đối tác`).<br>- **`0` suất chiếu** có `tickets_sold > seats_available`. | `11/11` quan hệ khóa ngoại (gồm cả `dim_calendar`) khớp `100%` (`0` bản ghi mồ côi); tổng doanh thu trước và sau khi gộp lên `fact_showtimes` lệch **`0 VNĐ`**. |
| **5. Tính Kịp thời & Hợp lý Thời gian**<br>*(Timeliness & Temporal Logic)* | - `showtimes`: **`26.172` cặp suất** (`45.872` suất liên quan = `20,94%`) chồng giờ chiếu `5–20 phút` trong cùng `screen_id` do xếp phim `140–155 phút` vào lưới cứng `135 phút`.<br>- `members`: `1.890` TV `C06` (mở 2019) có `join_date` năm 2018; `23.354` TV có vé đặt trước `join_date`. | - `100%` vé có `booking_ts <= show_start` (`0` vé đặt sau giờ chiếu).<br>- Không xóa các suất chồng giờ (vì có vé bán thật), gắn cờ `has_schedule_overlap` & `overlap_minutes` để tối ưu lại ở Giai đoạn 3 (`05_schedule_optimizer.py`).<br>- Bổ sung `effective_active_date = LEAST(join_date, first_booking_date)` cho `dim_members`. | Kiểm tra `COUNT(*) FILTER (WHERE booking_ts > show_start) = 0`; đối chiếu đầy đủ cờ chồng giờ trên `fact_showtimes`. |

---

## 2. Bảng Đối soát Số dòng Chính xác Từng Bảng (Row-by-Row Accounting)

Mọi phép biến đổi trong `src/02_clean_and_model.py` đều thỏa mãn đồng thời 2 hằng đẳng thức kiểm toán đến từng dòng:
1. **Bảo toàn dòng:** $\text{Số dòng đầu vào } (N_{\text{in}}) - \text{Số dòng loại bỏ } (N_{\text{removed}}) = \text{Tổng số dòng bảng sạch } (N_{\text{clean}})$
2. **Phân rã sửa đổi:** $\text{Số dòng đầu vào } (N_{\text{in}}) - \text{Số dòng loại bỏ } (N_{\text{removed}}) - \text{Số dòng sửa đổi } (N_{\text{modified}}) = \text{Số dòng giữ nguyên gốc } (N_{\text{unchanged}})$, với $N_{\text{unchanged}} + N_{\text{modified}} = N_{\text{clean}}$.

| Bảng gốc | Bảng đích (`galaxy_clean.duckdb`) | Đầu vào ($N_{\text{in}}$) | Loại bỏ ($N_{\text{removed}}$) | Sửa đổi giá trị ($N_{\text{modified}}$) | Giữ nguyên gốc ($N_{\text{unchanged}}$) | Tổng dòng sạch ($N_{\text{clean}}$) | Kiểm tra khớp dòng | Ghi chú chi tiết |
|---|---|---:|---:|---:|---:|---:|:---:|---|
| `cinemas.csv` | `dim_cinemas` | `9` | `0` | `0` | `9` | **`9`** | PASS | Sạch 100% |
| `screens.csv` | `dim_screens` | `46` | `0` | `0` | `46` | **`46`** | PASS | Sạch 100% (`seats` $\rightarrow$ `seats_capacity`) |
| `movies.csv` | `dim_movies` | `237` | `0` | `0` | `237` | **`237`** | PASS | Sạch 100% |
| `members.csv` | `dim_members` | `160.000` | `0` | `1.545` | `158.455` | **`160.000`** | PASS | `1.545` dòng `birth_year` lỗi $\rightarrow$ `NULL` (+ cờ kiểm toán `join_date` & `outlier`) |
| `showtimes.csv` | `fact_showtimes` | `219.017` | `0` | `472` | `218.545` | **`219.017`** | PASS | `472` dòng `seats_available = 0` khôi phục từ `screens.seats_capacity` (+ cờ chồng giờ `45.872` suất) |
| `tickets.csv` | `fact_tickets` | `3.884.198` | `5.000` | `482.710` | `3.396.488` | **`3.879.198`** | PASS | Loại `5.000` dòng trùng `ticket_id`; sửa `482.710` dòng duy nhất *(xem chú thích giao thoa bên dưới)* |
| `concessions.csv` | `fact_concessions` | `675.756` | `0` | `1.401` | `674.355` | **`675.756`** | PASS | Chia `1.000` cho `1.401` dòng sai đơn vị `amount` (`× 1.000`) |
| `online_reviews.csv` | `fact_online_reviews` | `32.617` | `365` | `0` | `32.252` | **`32.252`** | PASS | Loại `365` dòng gửi đúp trùng y hệt 5 trường cùng ngày-rạp |
| **TỔNG 8 BẢNG** | — | **`4.971.880`** | **`5.365`** | **`486.128`** | **`4.480.387`** | **`4.966.515`** | **100% PASS** | `4.971.880 - 5.365 = 4.966.515` (`4.480.387 + 486.128`) |

> [!NOTE]
> **Giải thích đối soát giao thoa trên bảng `fact_tickets` (`482.710` dòng sửa đổi duy nhất):**  
> Sau khi loại `5.000` bản ghi trùng `ticket_id`, trên `3.879.198` vé sạch có: `465.471` vé được chuẩn hóa định dạng `booking_ts` (`DD/MM/YYYY` $\rightarrow$ ISO-8601) + `11.724` vé được chuẩn hóa chữ hoa/thường `channel` + `7.847` vé được khôi phục giá cước từ `price_paid = 0` = tổng `485.042` lượt sửa cấp ô (cell-level fixes), nằm trên chính xác **`482.710` dòng vé duy nhất** (do có `2.332` dòng vé bị đồng thời 2 lỗi trên cùng 1 dòng).

---

## 3. Thuyết minh Nguyên lý Xử lý Từng Nhóm Lỗi Trọng tâm & Bài toán Phân bổ Bắp nước

### 3.1. Chẩn đoán Pháp y Dữ liệu cho Vé Trùng (`DQ-01`) & Vé `price_paid = 0` (`DQ-02`)
1. **Quy tắc khử trùng thông minh `ticket_id` (`DQ-01` – `5.000` dòng loại bỏ):**
   - Trong `5.000` mã `ticket_id` xuất hiện 2 lần, có `23` cặp mà một dòng giữ giá thật (`60.000 – 115.000 VNĐ`) trong khi dòng nhân bản bị ghi đè `price_paid = 0`, và `34` cặp lệch hoa/thường `channel`.
   - **Quyết định kỹ thuật:** Sắp xếp `ROW_NUMBER() OVER (PARTITION BY ticket_id ORDER BY price_paid_raw DESC, is_canonical_channel DESC, is_iso_ts DESC)` rồi giữ `rn = 1`. Kết quả giữ lại được toàn bộ `23/23` mức giá thật và loại bỏ đúng `410.748.000 VNĐ` doanh thu nhân bản ảo.
2. **Bằng chứng khẳng định `7.847` vé `price_paid = 0` là LỖI GHI NHẬN GIÁ `0` (KHÔNG phải vé miễn phí/voucher) & Quyết định xử lý:**
   - **Bằng chứng 1 (Bằng chứng trực tiếp từ `23` cặp trùng `DQ-01`):** Cùng một mã `ticket_id` (ví dụ `VE02855086`), bản gốc có `price_paid = 81.000` còn bản lỗi bị ghi đè thành `0` $\rightarrow$ chứng minh cơ chế sinh lỗi là ghi đè `0` ngẫu nhiên lên giao dịch có thu tiền.
   - **Bằng chứng 2 (Phân phối nhị thức độc lập trong cùng `booking_id`):** Trong `7.837` đơn đặt vé chứa vé `0đ`, có tới `5.458` đơn nhiều vé mà chỉ đúng `1` vé bị `= 0` còn các vé đi cùng trả nguyên giá (chỉ có `2` đơn nhiều vé có 2 vé `= 0`, khớp xác suất độc lập $p^2 \approx (0,00202)^2$), và `60%` vé `0đ` rơi vào khách vãng lai (`member_id IS NULL`) tại mọi kênh kể cả `Quầy` và ghế `Đôi`/`VIP`.
   - **Bằng chứng 3 (Chiếm ghế vật lý thật):** Có tới **`885 / 4.081` suất bán hết 100% số ghế vật lý** (`tickets_sold == screens.seats_capacity`) chứa vé `price_paid = 0`. Nếu xóa các dòng này, `885` suất bán hết vé thật sẽ bị tụt xuống dưới 100% lấp đầy!
   - **Bằng chứng 4 (Bảng cước tất định 100% không sai số):** Kiểm tra toàn bộ `3.871.351` vé có `price_paid > 0` theo khóa 6 chiều `(base_price, format, is_tuesday_45k, ticket_type, seat_type, is_member)` cho ra đúng **`249` tổ hợp giá với độ lệch nội bộ `max_price - min_price = 0 VNĐ` trên mọi tổ hợp**!
   - **Quyết định xử lý minh bạch:** Khôi phục giá chuẩn từ bảng cước tất định 249 tổ hợp cho `7.847` vé lỗi (`+652.011.000 VNĐ`, chỉ bằng `0,203%` tổng doanh thu vé), đồng thời **lưu song song cột `price_paid_unimputed` (giữ `0`) và `ticket_revenue_unimputed` trên `fact_showtimes`** kèm cờ `is_zero_price_imputed = 1` để luôn kiểm tra được độ nhạy ở mọi phân tích sau.

### 3.2. Sửa lỗi Đơn vị Bắp nước (`DQ-08`) & Phương pháp Phân bổ Bắp nước Không Quét Vé (`DQ-09`)
1. **Hiệu chỉnh đơn vị `amount` (`1.401` dòng nhân thừa `1.000` lần):**
   - Kiểm tra `amount / quantity` cho thấy đúng `1.401` dòng có đơn giá `>= 39.000.000 VNĐ` (gấp chính xác `1.000` lần đơn giá chuẩn của cả 6 món: `39k, 55k, 69k, 89k, 149k, 219k`). Sau khi chia `1.000`, `100%` trong tổng số `675.756` giao dịch khớp tuyệt đối 6 mức đơn giá niêm yết, đưa tổng doanh thu F&B từ mức phồng ảo `252.690.649.000 VNĐ` về đúng giá trị thật **`82.366.144.000 VNĐ`**.
2. **Tỷ lệ F&B nối trực tiếp & Thuật toán phân bổ phần không quét vé tại Quầy:**
   - **Phần nối trực tiếp (`fb_rev_direct`):** Có **`493.264 / 675.756` giao dịch (`72,9944%`)** có `booking_id` hợp lệ (gồm `100%` kênh `Đặt trước online` = `67.618` đơn và `70,00%` kênh `Quầy` = `425.646` đơn), tương ứng tổng doanh thu nối trực tiếp **`60.129.937.000 VNĐ` (`73,0032%` tổng doanh thu F&B)**.
   - **Cơ sở thực nghiệm chọn cửa sổ phân bổ `[0, 30]` phút trước giờ chiếu:** Khảo sát phân phối khoảng cách thời gian `show_start - txn_ts` trên toàn bộ **`425.646` đơn tại Quầy CÓ quét vé** cho kết quả: `Min = 3 phút`, `P25 = 9 phút`, `Median = 16 phút`, `P75 = 23 phút`, `Max = 29 phút` (**100% khách mua tại quầy phát sinh trong khoảng `0–30 phút` trước khi suất chiếu bắt đầu**).
   - **Quy tắc phân bổ tường minh cho `182.492` đơn Quầy thiếu `booking_id` (`22.236.207.000 VNĐ` = `26,9968%` doanh thu F&B):**
     - Với mỗi giao dịch $c$ (`booking_id IS NULL`) tại rạp `cinema_id` lúc `txn_ts`, xác định tập các suất chiếu có khách (`tickets_sold > 0`) tại cùng `cinema_id` có `show_start` nằm trong cửa sổ **`[txn_ts, txn_ts + 30 phút]`**.
     - **Tỷ lệ khớp thực tế:** **`182.492 / 182.492` đơn (`100,0000%`)** tìm được suất chiếu hợp lệ ngay trong cửa sổ `[0, 30]` phút (`0` đơn bị rơi ra ngoài!).
     - Phân bổ `amount` của đơn $c$ cho các suất ứng viên theo tỷ trọng `tickets_sold` của từng suất trong cửa sổ: $w_{c, s} = \frac{\texttt{tickets\_sold}_s}{\sum_{k \in W_c}\texttt{tickets\_sold}_k}$, kết hợp quy tắc làm tròn nguyên **Largest-Remainder (`BIGINT`)** để tổng phân bổ của từng hóa đơn bảo toàn chính xác `100%` số tiền gốc (sai số làm tròn = **`0 VNĐ`**).
     - Lưu tách biệt trên `fact_showtimes.parquet`: `fb_rev_direct` (`60,13 tỷ`), `fb_rev_unlinked_allocated` (`22,24 tỷ`) và `fb_rev_allocated = fb_rev_direct + fb_rev_unlinked_allocated` (`82,37 tỷ`).

### 3.3. Bảng Tổng hợp Toàn bộ Quy tắc Làm sạch (`DQ-01` $\rightarrow$ `DQ-13`)

| Mã | Bảng áp dụng | Quy tắc xử lý trong `src/02_clean_and_model.py` | Số dòng loại bỏ | Số dòng sửa giá trị | Cột gốc / Cờ kiểm toán được bảo lưu |
|---|---|---|---:|---:|---|
| **DQ-01** | `fact_tickets` | Khử trùng `PARTITION BY ticket_id ORDER BY price_paid_raw DESC, canonical_channel DESC, iso_ts DESC` | `5.000` | — | Lưu 5.000 dòng bị loại vào bảng `audit_removed_tickets` |
| **DQ-02** | `fact_tickets` | Khôi phục giá vé cho `7.847` vé `price_paid = 0` từ bảng cước tất định 249 tổ hợp (sai số 0 VNĐ) | `0` | `7.847` | `price_paid_unimputed`, `is_zero_price_imputed`, `ticket_revenue_unimputed` |
| **DQ-03** | `fact_tickets` | Parse đa định dạng `%Y-%m-%d %H:%M` & `%d/%m/%Y %H:%M` về `TIMESTAMP` ISO-8601 | `0` | `465.471` *(trên bảng sạch)* | `is_ts_format_fixed` |
| **DQ-04** | `fact_tickets` | Chuẩn hóa `LOWER(TRIM(channel))` về 4 kênh chuẩn (`Quầy`, `Ứng dụng`, `Website`, `Ví điện tử đối tác`) | `0` | `11.724` *(trên bảng sạch)* | `is_channel_case_fixed` |
| **DQ-05** | `fact_showtimes` | Thay `seats_available = screens.seats_capacity` cho `472` suất có `seats_available <= 0` | `0` | `472` | `seats_available_raw`, `is_seats_imputed` |
| **DQ-06** | `fact_showtimes` | Tự động hết `100%` suất vượt sức chứa sau khi áp dụng `DQ-01` & `DQ-05` | `0` | `0` | Kiểm định `MAX(occupancy_rate) = 1.0000` |
| **DQ-07** | `fact_showtimes` | Giữ nguyên suất chiếu có vé bán thật; tính `show_end` và gắn cờ chồng giờ cùng phòng | `0` | `0` *(thêm cờ cho 45.872 suất)* | `has_schedule_overlap`, `overlap_minutes` |
| **DQ-08** | `fact_concessions` | Chia `1.000` cho các dòng có `amount / quantity >= 1.000.000` | `0` | `1.401` | `amount_raw`, `is_amount_rescaled` |
| **DQ-09** | `fact_showtimes` | Phân bổ `182.492` đơn Quầy thiếu `booking_id` theo cửa sổ `[0, 30]` phút trước `show_start` theo tỷ trọng `tickets_sold` | `0` | `0` *(phân bổ sang fact)* | `fb_rev_direct`, `fb_rev_unlinked_allocated`, `fb_rev_allocated` |
| **DQ-10** | `dim_members` | Gán `birth_year = NULL` khi ngoài khoảng `[1945..2012]` (`0`, `1900`, `2030`); giữ nguyên khách hàng | `0` | `1.545` | `birth_year_raw`, `is_birth_year_invalid` |
| **DQ-11** | `dim_members` | Tính `effective_active_date = LEAST(join_date, first_booking_date)` và gắn cờ kiểm toán | `0` | `0` *(thêm cột)* | `is_pre_open_home_cinema` (`1.890`), `has_pre_join_ticket` (`23.354`) |
| **DQ-12** | `fact_online_reviews` | Khử trùng bản ghi lặp y hệt `(cinema_id, review_date, platform, rating, review_text)` | `365` | `0` | Lưu 365 dòng bị loại vào bảng `audit_removed_reviews` |
| **DQ-13** | `dim_members` | Gắn cờ tài khoản đại lý/thẻ gom vé phi vật lý (`> 500` vé sạch trong 2 năm, gồm `M146142`) | `0` | `0` *(thêm cờ)* | `lifetime_tickets_2024_2025`, `is_aggregator_outlier` (`132` TV) |

---

## 4. Kiến trúc Mô hình Dữ liệu Sạch (`galaxy_clean.duckdb` & `fact_showtimes.parquet`)

- **Các bảng trong `data/processed/galaxy_clean.duckdb` (đồng bộ xuất ra `data/processed/clean/*.parquet`):**
  - Bảng chiều (Dimensions): `dim_cinemas` (`9` dòng), `dim_screens` (`46` dòng), `dim_movies` (`237` dòng), `dim_calendar` (`731` dòng), `dim_members` (`160.000` dòng).
  - Bảng sự kiện (Facts): `fact_showtimes` (`219.017` dòng – xuất ra `data/processed/fact_showtimes.parquet`), `fact_tickets` (`3.879.198` dòng), `fact_concessions` (`675.756` dòng), `fact_online_reviews` (`32.252` dòng).
  - Bảng kiểm toán (Audit): `audit_removed_tickets` (`5.000` dòng), `audit_removed_reviews` (`365` dòng), `audit_cleaning_summary`.
- **Đầy đủ các nhóm cột chuẩn trên `data/processed/fact_showtimes.parquet` (`1 dòng = 1 show_id`, `219.017` dòng × `61` cột):**
  - *Định danh & Thuộc tính:* `show_id`, `cinema_id`, `cinema_name`, `city`, `district`, `cinema_open_year`, `screen_id`, `screen_no`, `screen_type`, `format`, `base_price`, `seats_capacity`, `seats_available`, `seats_available_raw`, `is_seats_imputed`, `movie_id`, `title`, `genre`, `origin`, `age_rating`, `distributor`, `partner_title`, `runtime_min`, `release_date`.
  - *Thời gian & Lịch ngoài:* `show_start`, `show_end`, `show_date`, `show_hour`, `time_slot`, `day_of_week`, `day_of_week_vn`, `is_weekend`, `is_tuesday`, `is_tuesday_45k_period`, `holiday_type`, `holiday_break_name`, `day_category`, `is_summer`, `film_age_days`, `film_age_weeks`, `has_schedule_overlap`, `overlap_minutes`.
  - *Hiệu suất Vé, Lấp đầy & Doanh thu:* `tickets_sold`, `counter_tickets_sold`, `online_tickets_sold`, `member_tickets_sold`, `zero_price_tickets_imputed`, `occupancy_rate`, `is_sold_out`, `is_near_sold_out_95`, `ticket_revenue`, `ticket_revenue_unimputed`, `avg_ticket_price`, `online_ticket_share`, `fb_rev_direct`, `fb_rev_unlinked_allocated`, `fb_rev_allocated`, `fb_per_ticket_direct`, `fb_per_ticket_total`, `total_rev_direct`, `total_rev_total`.

---

## 5. Kết quả Bộ Kiểm định Hậu kiểm (Post-Cleaning Sanity Checks)

| Hạng mục Kiểm định Hậu kiểm | Tiêu chí Bắt buộc | Kết quả Thực tế từ `galaxy_clean.duckdb` | Trạng thái |
|---|---|---|---|
| **1. Toàn vẹn Khóa ngoại (11 quan hệ FK)** | `0` bản ghi mồ côi trên mọi bảng `dim_*` và `fact_*` (kể cả `dim_calendar`) | Tất cả `11/11` kiểm định FK đều trả về **`0` dòng mồ côi** (`100,0000%` nối khớp) | **PASS** |
| **2. Miền giá trị `occupancy_rate` & `seats_available`** | Không còn suất nào `seats_available <= 0`, `occupancy_rate < 0` hoặc `> 1` | `invalid_seats = 0`, `invalid_occ = 0`, `Min = 0,0000`, `Max = 1,0000` (`20.232` suất `0` vé; `4.081` suất đầy `100%`; `4.497` suất `>= 95%`; Lấp đầy gia quyền ghế toàn chuỗi = **`10,7486%`**) | **PASS** |
| **3. Bảo toàn Tổng Doanh thu Vé (`fact_tickets` vs `fact_showtimes`)** | `SUM(fact_tickets.price_paid) == SUM(fact_showtimes.ticket_revenue)` | Cùng bằng **`320.616.983.000 VNĐ`** (`Chênh lệch = 0 VNĐ`). *(Cột không nội suy `ticket_revenue_unimputed` cùng khớp `319.964.972.000 VNĐ`, chênh lệch `0 VNĐ`)* | **PASS** |
| **4. Bảo toàn Tổng Doanh thu Bắp nước (`fact_concessions` vs `fact_showtimes`)** | `SUM(fact_concessions.amount) == SUM(fact_showtimes.fb_rev_allocated)` | Cùng bằng **`82.366.144.000 VNĐ`** (`Chênh lệch = 0 VNĐ`), gồm `fb_rev_direct = 60.129.937.000 VNĐ` (`73,0032%`) + `fb_rev_unlinked_allocated = 22.236.207.000 VNĐ` (`26,9968%`) | **PASS** |
| **5. Bảo toàn Tổng Doanh thu Toàn hệ thống (`Vé + F&B`)** | `SUM(total_rev_total) == SUM(ticket_revenue) + SUM(fb_rev_allocated)` | **`402.983.127.000 VNĐ`** (`320.616.983.000 + 82.366.144.000`, `Chênh lệch = 0 VNĐ`) | **PASS** |
