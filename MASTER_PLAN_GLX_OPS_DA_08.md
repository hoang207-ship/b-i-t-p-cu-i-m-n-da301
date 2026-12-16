# MASTER PLAN – DỰ ÁN DA301 ĐỀ 08: GALAXY CINEMA (GLX-OPS-DA-08)

## PHẦN I. ĐỀ BÀI GỐC & NGỮ CẢNH BẮT BUỘC

### 1. Bối cảnh & Lưu ý tình huống
- **Tình huống giả định học tập:** Galaxy Cinema là doanh nghiệp có thật nhưng hồ sơ và toàn bộ bộ dữ liệu đi kèm là mô phỏng, không phản ánh số liệu thực tế của doanh nghiệp. Không trình bày kết quả như nhận định chính thức về Galaxy Cinema, không chia sẻ dữ liệu thô ra ngoài.
- **Bài toán:** Tối ưu tỷ lệ lấp đầy suất chiếu, xếp lịch phòng/giờ, doanh thu bắp nước (F&B), đánh giá chương trình vé thứ Ba 45.000đ và trải nghiệm khán giả tại **9 cụm rạp thí điểm giai đoạn 01/01/2024 – 31/12/2025**, kèm **Dashboard vận hành** và **AI Agent "Trợ lý Vận hành Rạp"**.

### 2. Bảy nhận định nội bộ cần kiểm chứng bằng dữ liệu (Mục 3)
Mỗi nhận định phải kết luận rõ: **ĐƯỢC ỦNG HỘ**, **BỊ BÁC BỎ**, hoặc **CHƯA ĐỦ DỮ LIỆU**:
1. **Trưởng nhóm Lập lịch:** “Phòng lớn phải ưu tiên phim của nhà phát hành đối tác; điều đó không ảnh hưởng doanh thu vì khách sẽ chọn suất khác.”
2. **Quản lý rạp Galaxy Trung Tâm:** “Suất 22h trở đi ngày thường vẫn nên giữ, vì đó là dấu hiệu rạp phục vụ cả ngày.”
3. **Trưởng nhóm Marketing:** “Vé 45k thứ Ba là chương trình thành công nhất: số vé tăng, doanh thu tăng.”
4. **Trưởng nhóm Ứng dụng:** “Khách đặt vé online vẫn mua bắp nước như khách mua tại quầy.”
5. **Quản lý rạp Galaxy Đà Nẵng:** “Đánh giá xấu năm 2025 là do vài khách khó tính, không phản ánh chất lượng rạp.”
6. **Trưởng nhóm Dữ liệu:** “Số vé bán ra là nhu cầu thật; dự báo chỉ cần dựa vào số vé các tuần trước.”
7. **Giám đốc Khối:** “Tôi chỉ muốn biết tuần sau nên xếp lịch thế nào để bán được nhiều hơn.”

### 3. Tám câu hỏi kinh doanh cần trả lời trực tiếp (Mục 4)
Mỗi câu trả lời bắt buộc có 4 phần: **Kết luận – Bằng chứng (số liệu, biểu đồ, kiểm định) – Mức độ chắc chắn – Giới hạn**.
- **Q1:** Tỷ lệ lấp đầy thay đổi thế nào theo rạp, phòng, giờ, ngày trong tuần, tuổi phim, thể loại, mùa vụ? Xu hướng hai năm ra sao?
- **Q2:** Có thể dự báo số vé hoặc tỷ lệ lấp đầy của từng suất chiếu trước một tuần không? Chính xác đến đâu, với phim mới thì sao?
- **Q3:** Bảy nhận định trong Mục 3 đúng hay sai, đúng đến mức nào?
- **Q4:** Việc xếp phim vào phòng và giờ hiện nay có hợp lý không? Bao nhiêu nhu cầu bị mất ở các suất bán hết vé? Phòng lớn đang được dùng ra sao?
- **Q5:** Doanh thu bắp nước trên mỗi vé khác nhau thế nào theo kênh đặt vé, ngày, giờ, thể loại phim? Vì sao?
- **Q6:** Chương trình vé giá rẻ thứ Ba tác động thế nào đến số vé, doanh thu vé, bắp nước và tổng doanh thu mỗi suất?
- **Q7:** Đánh giá trực tuyến nói gì về từng rạp (phân loại bằng AI)? Có rạp nào có vấn đề bất thường trong một giai đoạn không, và ảnh hưởng đến doanh thu ra sao?
- **Q8:** Đề xuất lịch chiếu mẫu cho một tuần của một rạp và 4 hành động ưu tiên, kèm ước tính doanh thu tăng thêm.

### 4. Dữ liệu dự án (`datasets/`, tổng 4.971.880 dòng không tính tiêu đề)
- `cinemas.csv` (9): `cinema_id`, `cinema_name`, `city`, `district`, `open_year`
- `screens.csv` (46): `screen_id`, `cinema_id`, `screen_no`, `screen_type` (Màn hình lớn/3D/2D), `seats`
- `movies.csv` (237): `movie_id`, `title`, `genre`, `origin`, `release_date`, `runtime_min`, `age_rating`, `distributor`, `partner_title` (1=ưu tiên)
- `showtimes.csv` (219.017): `show_id`, `cinema_id`, `screen_id`, `movie_id`, `show_start`, `format`, `base_price`, `seats_available`
- `tickets.csv` (3.884.198): `ticket_id`, `booking_id`, `show_id`, `booking_ts`, `channel`, `ticket_type`, `seat_type`, `price_paid`, `member_id`
- `concessions.csv` (675.756): `concession_id`, `cinema_id`, `txn_ts`, `booking_id`, `purchase_channel`, `item`, `quantity`, `amount`
- `members.csv` (160.000): `member_id`, `join_date`, `tier`, `gender`, `birth_year`, `home_cinema`
- `online_reviews.csv` (32.617): `review_id`, `cinema_id`, `review_date`, `platform`, `rating`, `review_text`

### 5. Ghi chú quan trọng của Bộ phận IT (Mục 6.2)
- Suất bán hết vé thì số vé = số ghế; nhu cầu thật có thể lớn hơn (**nhu cầu bị cắt / censored demand**).
- Bắp nước tại quầy chỉ có `booking_id` nếu khách quét vé khi mua; giao dịch không quét vé không nối trực tiếp được với suất chiếu.
- **Từ 04/06/2024**, vé 2D thứ Ba có giá **45.000 đồng** cho mọi loại khách.
- `partner_title = 1` là phim đối tác ưu tiên theo thỏa thuận nhà phát hành.
- Mã định danh đã ẩn danh; tuyệt đối không cố khôi phục danh tính và phải xóa chi tiết nhận diện cá nhân khi trích review.

---

## PHẦN II. QUY TẮC KỸ THUẬT XUYÊN SUỐT
1. **Xử lý dữ liệu lớn:** Bắt buộc dùng **DuckDB** (hoặc Polars/PyArrow) + `.parquet` cho `tickets.csv` (~360 MB) và `concessions.csv` (~56 MB), KHÔNG load toàn bộ bằng pandas thuần gây tràn RAM.
2. **Không bịa số & Chống data leakage:** Mọi số liệu báo cáo phải tính từ code thật và tái lập được. Tập Holdout **Q4/2025 (`01/10/2025 – 31/12/2025`)** chỉ được đánh giá đúng 1 lần sau khi chốt mô hình; mọi feature dự báo phải trễ **≥ 7 ngày** trước `show_date`.
3. **Nhật ký AI (`deliverables/BG10_AI_Usage_Log.md`):** Tự động ghi thêm log sau mỗi giai đoạn (`Ngày | Thành viên/Agent | Công cụ | Mục đích | Tóm tắt bước | Kết quả | Kiểm chứng`).
4. **Cơ chế Gate Check:** Hoàn thành xong từng giai đoạn phải in bảng đối soát Gate Check và **DỪNG LẠI** chờ người dùng duyệt mới được sang giai đoạn tiếp theo.

---

## PHẦN III. LỘ TRÌNH 5 GIAI ĐOẠN THỰC THI (BG1 – BG10)
- **Giai đoạn 1 (`BG1`, `BG2`):** Khởi tạo, Kế hoạch phân tích & Khám phá dữ liệu (`src/00_build_external_calendar.py`, `src/01_profile_data.py`) $\rightarrow$ **GATE CHECK 1**.
- **Giai đoạn 2 (`BG3`):** Làm sạch, Kiểm định chất lượng & Bảng Master (`src/02_clean_and_model.py`, `galaxy_clean.duckdb`, `fact_showtimes.parquet`) $\rightarrow$ **GATE CHECK 2**.
- **Giai đoạn 3 (`BG4`):** Dự báo Lấp đầy trước 7 ngày (MAE cải thiện $\ge 15\%$ so với Baseline trên Holdout Q4/2025), Nhu cầu bị cắt & Tối ưu Lịch chiếu (`src/03_forecasting_models.py`, `src/04_censored_demand.py`, `src/05_schedule_optimizer.py`) $\rightarrow$ **GATE CHECK 3**.
- **Giai đoạn 4 (`BG5`):** Phân tích Chẩn đoán Q1–Q8, Kiểm định Thống kê (DiD, Hồi quy phân tầng, Online vs Quầy, Empirical Bayes) & NLP `F1 >= 0,80` (`src/06_nlp_reviews.py`, `src/07_diagnostic_analysis.py`) $\rightarrow$ **GATE CHECK 4**.
- **Giai đoạn 5 (`BG6`–`BG10`):** Dashboard Streamlit (`app/dashboard.py`), AI Agent "Trợ lý Vận hành Rạp" + 30 câu test 2 vòng (`app/agent.py`, `tests/`), 4 Sơ đồ luồng Mermaid (`BG8`), Báo cáo Ban Giám đốc Minto BLUF + Slide + 8 câu chất vấn (`BG9`), Hoàn thiện `BG10` $\rightarrow$ **GATE CHECK 5**.
