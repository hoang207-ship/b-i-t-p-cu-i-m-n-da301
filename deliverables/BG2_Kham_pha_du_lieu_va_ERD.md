# BG2 – Báo cáo Khám phá Dữ liệu (Data Profiling), Kiểm toán Chất lượng, ERD & Từ điển Dữ liệu
**Dự án:** DA301 – Đề 08: Galaxy Cinema (`GLX-OPS-DA-08`)  
**Mã nguồn thực thi:** `src/01_profile_data.py` & `src/00_build_external_calendar.py`  
**Cơ sở dữ liệu lưu trữ:** `data/processed/galaxy.duckdb` (`DuckDB 2.0.1`) & bản chụp Parquet nén ZSTD tại `data/processed/raw/*.parquet`  
**Tệp log kiểm chứng máy:** `data/processed/profiling_summary.json` & `data/processed/sample_100_online_reviews.csv`  
**Ngày kiểm toán:** `2026-12-15`

---

## 1. Tổng quan Quy mô 8 Tệp Dữ liệu Gốc & Hiệu năng Chuyển đổi Parquet

Toàn bộ quá trình đọc và profiling 8 tệp CSV được thực thi trực tiếp qua engine **DuckDB** (`all_varchar=true` ở tầng raw để không làm rơi bất kỳ lỗi định dạng gốc nào), tuyệt đối không nạp toàn bộ bằng `pandas` thuần.

| STT | Tệp dữ liệu (`datasets/`) | Số dòng chính xác | Số cột | Dung lượng CSV gốc | Dung lượng Parquet (ZSTD) | Tỷ lệ nén | Khóa chính (PK) | Trạng thái PK |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | `cinemas.csv` | **9** | 5 | 474 B (0,00 MB) | 1.206 B | — | `cinema_id` | Hợp lệ (100% duy nhất) |
| 2 | `screens.csv` | **46** | 5 | 1.090 B (0,00 MB) | 1.423 B | — | `screen_id` | Hợp lệ (100% duy nhất) |
| 3 | `movies.csv` | **237** | 9 | 20.163 B (0,02 MB) | 4.653 B | 4,3× | `movie_id` | Hợp lệ (100% duy nhất) |
| 4 | `members.csv` | **160.000** | 6 | 6.973.090 B (6,97 MB) | 557.937 B (0,56 MB) | **12,5×** | `member_id` | Hợp lệ (100% duy nhất) |
| 5 | `showtimes.csv` | **219.017** | 8 | 13.317.937 B (13,32 MB) | 647.593 B (0,65 MB) | **20,6×** | `show_id` | Hợp lệ (100% duy nhất) |
| 6 | `tickets.csv` | **3.884.198** | 9 | 359.543.653 B (359,54 MB) | 26.334.183 B (26,33 MB) | **13,7×** | `ticket_id` | **VI PHẠM (`5.000` dòng trùng)** |
| 7 | `concessions.csv` | **675.756** | 8 | 55.985.891 B (55,99 MB) | 4.298.076 B (4,30 MB) | **13,0×** | `concession_id` | Hợp lệ (100% duy nhất) |
| 8 | `online_reviews.csv` | **32.617** | 6 | 2.902.854 B (2,90 MB) | 78.439 B (0,08 MB) | **37,0×** | `review_id` | Hợp lệ (100% duy nhất) |
| **Tổng** | **8 tệp nội bộ** | **4.971.880** | **56** | **438.745.152 B (438,75 MB)** | **31.923.510 B (31,92 MB)** | **13,7×** | — | **Khớp 100% mốc `4.971.880` dòng** |
| *Ngoài* | `calendar_vn_2024_2025.csv` | **731** | 24 | *(Dữ liệu lịch VN tự tạo)* | Lưu tại `external.calendar_vn` | — | `date` | Hợp lệ (`01/01/2024–31/12/2025`) |

---

## 2. Sơ đồ Quan hệ Thực thể (ERD) Toàn Hệ thống (Bao gồm Bảng Dữ liệu Ngoài)

*(Tệp mã nguồn Mermaid độc lập được lưu song song tại `deliverables/ERD_Galaxy_Cinema.mmd`)*

```mermaid
erDiagram
    CINEMAS ||--|{ SCREENS : "has (1:N)"
    CINEMAS ||--|{ SHOWTIMES : "hosts (1:N)"
    CINEMAS ||--|{ MEMBERS : "home_cinema (1:N)"
    CINEMAS ||--|{ CONCESSIONS : "sells_at (1:N)"
    CINEMAS ||--|{ ONLINE_REVIEWS : "reviewed_at (1:N)"
    SCREENS ||--|{ SHOWTIMES : "scheduled_in (1:N)"
    MOVIES ||--|{ SHOWTIMES : "screened_as (1:N)"
    CALENDAR_VN_2024_2025 ||--o{ SHOWTIMES : "show_date (1:N)"
    SHOWTIMES ||--o{ TICKETS : "sells (1:N)"
    MEMBERS ||--o{ TICKETS : "loyalty_scan (0..1:N)"
    TICKETS }|--o{ CONCESSIONS : "linked_via_booking_id (0..1:N)"

    CINEMAS {
        varchar cinema_id PK "C01..C09 (9 rap)"
        varchar cinema_name "Ten cum rap"
        varchar city "5 tinh thanh"
        varchar district "9 quan huyen"
        int open_year "2009..2019"
    }

    SCREENS {
        varchar screen_id PK "C01-S1..C09-S5 (46 phong)"
        varchar cinema_id FK "Tham chieu CINEMAS"
        int screen_no "1..6"
        varchar screen_type "2D | 3D | Man hinh lon"
        int seats "90..300 ghe"
    }

    MOVIES {
        varchar movie_id PK "MV0001..MV0237 (237 phim)"
        varchar title "Ten phim"
        varchar genre "7 the loai"
        varchar origin "7 quoc gia/nhom"
        date release_date "2023-12-01..2025-12-26"
        int runtime_min "95..155 phut"
        varchar age_rating "P | T13 | T16 | T18"
        varchar distributor "Nha phat hanh A..E"
        int partner_title "0 = Thuong, 1 = Doi tac"
    }

    MEMBERS {
        varchar member_id PK "M000001..M160000"
        date join_date "2018-01-01..2025-12-31"
        varchar tier "Thanh vien | VIP | VVIP"
        varchar gender "Nam | Nu"
        int birth_year "1965..2011 (co 1545 dong loi 0/1900/2030)"
        varchar home_cinema FK "Tham chieu CINEMAS"
    }

    SHOWTIMES {
        varchar show_id PK "SH0000001..SH0219017"
        varchar cinema_id FK "Tham chieu CINEMAS"
        varchar screen_id FK "Tham chieu SCREENS"
        varchar movie_id FK "Tham chieu MOVIES"
        timestamp show_start "2024-01-01 09:00..2025-12-31 23:45"
        varchar format "2D | 3D | Man hinh lon"
        bigint base_price "45000..125000 VND"
        int seats_available "90..300 (co 472 suat loi = 0)"
    }

    TICKETS {
        varchar ticket_id PK "3.879.198 ma duy nhat (+5.000 dong trung)"
        varchar booking_id "2.113.414 ma dat ve"
        varchar show_id FK "Tham chieu SHOWTIMES"
        timestamp booking_ts "Tron YYYY-MM-DD va DD/MM/YYYY"
        varchar channel "Quay | Ung dung | Website | Vi dien tu (lech hoa thuong)"
        varchar ticket_type "Nguoi lon | HSSV | Tre em"
        varchar seat_type "Thuong | VIP | Doi"
        bigint price_paid "43000..138000 VND (co 7870 dong = 0)"
        varchar member_id FK "NULL 60.02% (khach vang lai)"
    }

    CONCESSIONS {
        varchar concession_id PK "BN0000001..BN0675756"
        varchar cinema_id FK "Tham chieu CINEMAS"
        timestamp txn_ts "2023-12-30 11:25..2025-12-31 23:16"
        varchar booking_id FK "NULL 27.01% (mua quay khong quet ve)"
        varchar purchase_channel "Quay | Dat truoc online"
        varchar item "6 danh muc combo/mon le"
        int quantity "1..2"
        bigint amount "39000..438000 VND (co 1401 dong nhan thua 1000)"
    }

    ONLINE_REVIEWS {
        varchar review_id PK "RV000001..RV032617"
        varchar cinema_id FK "Tham chieu CINEMAS"
        date review_date "2024-01-01..2025-12-31"
        varchar platform "Google Maps | Ung dung | Fanpage"
        int rating "1..5 sao"
        varchar review_text "Noi dung danh gia (co 365 dong trung cung ngay-rap)"
    }

    CALENDAR_VN_2024_2025 {
        date date PK "2024-01-01..2025-12-31 (731 ngay)"
        int year "2024 | 2025"
        int day_of_week_num "1=Mon..7=Sun"
        varchar day_of_week_vn "Thu Hai..Chu Nhat"
        int is_weekend "0 | 1 (T7-CN)"
        int is_tuesday "0 | 1 (105 ngay)"
        int is_tuesday_45k "0 | 1 (83 ngay tu 04/06/2024)"
        int is_tet_holiday "0 | 1 (16 ngay nghi Tet chinh thuc)"
        int is_public_holiday "0 | 1 (22 ngay le luat dinh)"
        int is_holiday_break "0 | 1 (40 ngay ky nghi le lien tuc)"
        int is_summer_break "0 | 1 (184 ngay thang 6-8)"
        varchar day_category "Phan nhom ngay uu tien"
    }
```

---

## 3. Kết quả Profiling Chi tiết Từng Bảng (Kiểu dữ liệu, Null, Distinct, Min/Phân vị/Max)

### 3.1. Bảng `cinemas.csv` (`9` dòng)
| Cột | Kiểu phát hiện | Null (`%`) | Số giá trị duy nhất | Thống kê phân vị (Min / P25 / P50 / P75 / Max) hoặc Phân phối giá trị |
|---|---|---:|---:|---|
| `cinema_id` | `VARCHAR` | 0 (`0%`) | 9 | `C01` .. `C09` (mỗi mã 1 dòng) |
| `cinema_name` | `VARCHAR` | 0 (`0%`) | 9 | `Galaxy Trung Tâm`, `Tân Bình`, `Gò Vấp`, `Bình Tân`, `Thủ Đức`, `Biên Hòa`, `Đà Nẵng`, `Cần Thơ`, `Long Biên` |
| `city` | `VARCHAR` | 0 (`0%`) | 5 | `TP.HCM` (`5` rạp: C01–C05), `Đồng Nai` (`1` – C06), `Đà Nẵng` (`1` – C07), `Cần Thơ` (`1` – C08), `Hà Nội` (`1` – C09) |
| `district` | `VARCHAR` | 0 (`0%`) | 9 | `Quận 1`, `Tân Bình`, `Gò Vấp`, `Bình Tân`, `Thủ Đức`, `Biên Hòa`, `Hải Châu`, `Ninh Kiều`, `Long Biên` |
| `open_year` | `BIGINT` | 0 (`0%`) | 6 | Min: `2009` (C05) \| P25: `2014` \| P50: `2015` \| P75: `2016` \| Max: `2019` (C06) \| Mean: `2014,33` |

### 3.2. Bảng `screens.csv` (`46` dòng — tổng công suất tĩnh `7.580` ghế)
| Cột | Kiểu phát hiện | Null (`%`) | Số giá trị duy nhất | Thống kê phân vị (Min / P25 / P50 / P75 / Max) hoặc Phân phối giá trị |
|---|---|---:|---:|---|
| `screen_id` | `VARCHAR` | 0 (`0%`) | 46 | Mã ghép `<cinema_id>-S<screen_no>` (`C01-S1` .. `C09-S5`) |
| `cinema_id` | `VARCHAR` | 0 (`0%`) | 9 | `C01`: 6 phòng, `C05`: 6 phòng, `C06`: 4 phòng; 6 rạp còn lại (`C02, C03, C04, C07, C08, C09`): mỗi rạp 5 phòng |
| `screen_no` | `BIGINT` | 0 (`0%`) | 6 | Min: `1` \| P25: `2` \| P50: `3` \| P75: `4` \| Max: `6` (Phòng `S1` ở mọi rạp đều là `Màn hình lớn`) |
| `screen_type` | `VARCHAR` | 0 (`0%`) | 3 | `2D`: `32` phòng (`69,57%`), `Màn hình lớn`: `9` phòng (`19,57%`), `3D`: `5` phòng (`10,87%` – tại C03, C05, C06, C08, C09) |
| `seats` | `BIGINT` | 0 (`0%`) | 7 | Min: `90` \| P25: `110` \| P50: `150` \| P75: `180` \| Max: `300` \| Mean: `164,78` ghế (`90, 110, 130, 150, 180, 260, 300`) |

### 3.3. Bảng `movies.csv` (`237` dòng)
| Cột | Kiểu phát hiện | Null (`%`) | Số giá trị duy nhất | Thống kê phân vị (Min / P25 / P50 / P75 / Max) hoặc Phân phối giá trị |
|---|---|---:|---:|---|
| `movie_id` | `VARCHAR` | 0 (`0%`) | 237 | `MV0001` .. `MV0237` |
| `title` | `VARCHAR` | 0 (`0%`) | 237 | 237 tựa phim duy nhất (không trùng tên) |
| `genre` | `VARCHAR` | 0 (`0%`) | 7 | `Hành động` (57), `Hoạt hình` (40), `Kinh dị` (39), `Tâm lý – gia đình` (27), `Tình cảm` (26), `Hài` (25), `Khoa học viễn tưởng` (23) |
| `origin` | `VARCHAR` | 0 (`0%`) | 7 | `Mỹ` (78), `Việt Nam` (55), `Hàn Quốc` (37), `Thái Lan` (21), `Nhật Bản` (20), `Trung Quốc` (14), `Khác` (12) |
| `release_date` | `DATE` | 0 (`0%`) | 109 | Min: `2023-12-01` \| P25: `2024-06-14` \| P50: `2024-12-13` \| P75: `2025-06-06` \| Max: `2025-12-26` |
| `runtime_min` | `BIGINT` | 0 (`0%`) | 6 | Min: `95` \| P25: `105` \| P50: `115` \| P75: `125` \| Max: `155` \| Mean: `115,86` phút |
| `age_rating` | `VARCHAR` | 0 (`0%`) | 4 | `P` (80), `T13` (72), `T16` (70), `T18` (15) |
| `distributor` | `VARCHAR` | 0 (`0%`) | 5 | `Nhà phát hành D` (58), `A` (50), `E` (46), `B` (42), `C` (41) |
| `partner_title` | `BIGINT` | 0 (`0%`) | 2 | `0` (Phim thương mại thường: `179` phim – `75,53%`), `1` (Phim hợp tác đối tác: `58` phim – `24,47%`) |

### 3.4. Bảng `members.csv` (`160.000` dòng)
| Cột | Kiểu phát hiện | Null (`%`) | Số giá trị duy nhất | Thống kê phân vị (Min / P25 / P50 / P75 / Max) hoặc Phân phối giá trị |
|---|---|---:|---:|---|
| `member_id` | `VARCHAR` | 0 (`0%`) | 160.000 | `M000001` .. `M160000` |
| `join_date` | `DATE` | 0 (`0%`) | 2.922 | Min: `2018-01-01` \| P25: `2020-01-01` \| P50: `2022-01-03` \| P75: `2024-01-02` \| Max: `2025-12-31` *(~20.000 TV/năm; phát hiện bất nhất chéo `DQ-11`)* |
| `tier` | `VARCHAR` | 0 (`0%`) | 3 | `Thành viên`: `124.584` (`77,87%`), `VIP`: `28.874` (`18,05%`), `VVIP`: `6.542` (`4,09%`) |
| `gender` | `VARCHAR` | 0 (`0%`) | 2 | `Nữ`: `86.728` (`54,21%`), `Nam`: `73.272` (`45,79%`) |
| `birth_year` | `BIGINT` | 0 (`0%`) | 50 | **Thô:** Min `0` \| P25 `1976` \| P50 `1988` \| P75 `2000` \| Max `2030` *(Dính `1.545` dòng lỗi `0`, `1900`, `2030` – dải hợp lệ `1965..2011`)* |
| `home_cinema` | `VARCHAR` | 0 (`0%`) | 9 | `C01` (23.859), `C02` (19.280), `C05` (18.450), `C09` (17.654), `C03` (17.428), `C07` (16.740), `C04` (16.721), `C06` (14.965), `C08` (14.903) |

### 3.5. Bảng `showtimes.csv` (`219.017` dòng)
| Cột | Kiểu phát hiện | Null (`%`) | Số giá trị duy nhất | Thống kê phân vị (Min / P25 / P50 / P75 / Max) hoặc Phân phối giá trị |
|---|---|---:|---:|---|
| `show_id` | `VARCHAR` | 0 (`0%`) | 219.017 | `SH0000001` .. `SH0219017` |
| `cinema_id` | `VARCHAR` | 0 (`0%`) | 9 | `C05` (28.582), `C01` (28.536), `C07` (23.849), `C09` (23.826), `C02` (23.809), `C08` (23.802), `C03` (23.786), `C04` (23.777), `C06` (19.050) |
| `screen_id` | `VARCHAR` | 0 (`0%`) | 46 | Trung bình `~4.761` suất/phòng trong 2 năm (`~6,5` suất/phòng/ngày) |
| `movie_id` | `VARCHAR` | 0 (`0%`) | 237 | Cả 237 phim đều có lịch chiếu (cao nhất `MV0062`: 3.510 suất) |
| `show_start` | `TIMESTAMP` | 0 (`0%`) | 30.341 | Min: `2024-01-01 09:00:00` \| P25: `2024-07-01 18:15:00` \| P50: `2024-12-31 16:15:00` \| P75: `2025-07-02 09:00:00` \| Max: `2025-12-31 23:45:00` |
| `format` | `VARCHAR` | 0 (`0%`) | 3 | `2D`: `152.362` (`69,57%`), `Màn hình lớn`: `42.849` (`19,56%`), `3D`: `23.806` (`10,87%`) — khớp 100% với `screens.screen_type` |
| `base_price` | `BIGINT` | 0 (`0%`) | 9 | Min: `45.000` \| P25: `70.000` \| P50: `90.000` \| P75: `95.000` \| Max: `125.000` \| Mean: `86.510,07` VNĐ |
| `seats_available` | `BIGINT` | 0 (`0%`) | 8 | **Thô:** Min `0` \| P25 `110` \| P50 `150` \| P75 `180` \| Max `300` \| Mean `164,42` *(Dính `472` suất lỗi `seats_available = 0` – `DQ-05`)* |

### 3.6. Bảng `tickets.csv` (`3.884.198` dòng thô — `3.879.198` vé duy nhất)
| Cột | Kiểu phát hiện | Null (`%`) | Số giá trị duy nhất | Thống kê phân vị (Min / P25 / P50 / P75 / Max) hoặc Phân phối giá trị |
|---|---|---:|---:|---|
| `ticket_id` | `VARCHAR` | 0 (`0%`) | **3.879.198** | **Dư `5.000` dòng trùng lặp `ticket_id` (`DQ-01`)** |
| `booking_id` | `VARCHAR` | 0 (`0%`) | 2.113.414 | Trung bình `1,84` vé / mã đặt vé (`booking_id`), tối đa `18` vé/booking |
| `show_id` | `VARCHAR` | 0 (`0%`) | 198.785 | Có `20.232 / 219.017` suất chiếu (`9,24%`) không phát sinh vé nào (`0` vé bán) |
| `booking_ts` | `VARCHAR` *(do trộn format)* | 0 (`0%`) | 1.029.371 | Sau chuẩn hóa đa định dạng (`0` dòng lỗi): Min `2023-12-30 01:01:00` \| P25 `2024-05-27 01:11:00` \| P50 `2024-11-30 18:39:00` \| P75 `2025-05-17 09:09:00` \| Max `2025-12-31 23:24:00` *(100% đặt trước `show_start`)* |
| `channel` | `VARCHAR` | 0 (`0%`) | **8** *(4 kênh thực)* | Chuẩn: `Quầy` (1.768.011), `Ứng dụng` (1.155.567), `Website` (525.925), `Ví điện tử đối tác` (422.937); Viết thường lỗi (`DQ-04`): `quầy` (5.323), `ứng dụng` (3.535), `website` (1.637), `ví điện tử đối tác` (1.263) |
| `ticket_type` | `VARCHAR` | 0 (`0%`) | 3 | `Người lớn`: `3.132.858` (`80,66%`), `HSSV`: `711.007` (`18,31%`), `Trẻ em`: `40.333` (`1,04%`) |
| `seat_type` | `VARCHAR` | 0 (`0%`) | 3 | `Thường`: `3.281.601` (`84,49%`), `VIP`: `465.243` (`11,98%`), `Đôi`: `137.354` (`3,54%`) |
| `price_paid` | `BIGINT` | 0 (`0%`) | 42 | **Thô:** Min `0` \| P25 `63.000` \| P50 `85.000` \| P75 `95.000` \| Max `138.000` \| Mean `82.481,82` VNĐ *(Dính `7.870` dòng `price_paid = 0` – `DQ-02`; giá dương nhỏ nhất `43.000` VNĐ)* |
| `member_id` | `VARCHAR` | **2.331.252 (`60,0189%`)** | 126.674 | `60,02%` vé không gắn thành viên (khách vãng lai); `39,98%` vé thuộc `126.674 / 160.000` thành viên có hoạt động *(phát hiện cá biệt `M146142` gom `51.656` vé thô – `DQ-13`)* |

### 3.7. Bảng `concessions.csv` (`675.756` dòng)
| Cột | Kiểu phát hiện | Null (`%`) | Số giá trị duy nhất | Thống kê phân vị (Min / P25 / P50 / P75 / Max) hoặc Phân phối giá trị |
|---|---|---:|---:|---|
| `concession_id` | `VARCHAR` | 0 (`0%`) | 675.756 | `BN0000001` .. `BN0675756` |
| `cinema_id` | `VARCHAR` | 0 (`0%`) | 9 | `C01` (106.325) cao nhất, `C06` (53.796) thấp nhất |
| `txn_ts` | `TIMESTAMP` | 0 (`0%`) | 305.271 | Min: `2023-12-30 11:25:00` *(10 đơn đặt trước cuối tháng 12/2023 cho suất đầu 01/2024)* \| P25: `2024-05-17 16:48:00` \| P50: `2024-10-27 18:43:00` \| P75: `2025-04-28 17:47:00` \| Max: `2025-12-31 23:16:00` |
| `booking_id` | `VARCHAR` | **182.492 (`27,0056%`)** | 493.264 | `493.264` dòng có mã đặt vé (`1` dòng/booking); `182.492` dòng `NULL` (100% ở kênh `Quầy` – khách mua bắp nước không quét vé `DQ-09`) |
| `purchase_channel` | `VARCHAR` | 0 (`0%`) | 2 | `Quầy`: `608.138` (`89,99%`), `Đặt trước online`: `67.618` (`10,01%`) |
| `item` | `VARCHAR` | 0 (`0%`) | 6 | `Bắp + nước (combo 1)` (200.838 – đơn giá chuẩn 89k), `Combo đôi 2 bắp 2 nước` (164.083 – 149k), `Bắp ngọt nhỏ` (92.701 – 55k), `Nước ngọt lớn` (82.370 – 39k), `Combo gia đình` (77.461 – 219k), `Snack + nước` (58.303 – 69k) |
| `quantity` | `BIGINT` | 0 (`0%`) | 2 | `1` phần: `574.390` (`85,00%`), `2` phần: `101.366` (`15,00%`) \| Mean: `1,15` |
| `amount` | `BIGINT` | 0 (`0%`) | 24 | **Thô:** Min `39.000` \| P25 `69.000` \| P50 `89.000` \| P75 `149.000` \| **Max `438.000.000`** \| **Mean bị thổi phồng lên `373.937,71` VNĐ** do `1.401` dòng bị nhân thừa `1.000` lần (`DQ-08`)! |

### 3.8. Bảng `online_reviews.csv` (`32.617` dòng)
| Cột | Kiểu phát hiện | Null (`%`) | Số giá trị duy nhất | Thống kê phân vị (Min / P25 / P50 / P75 / Max) hoặc Phân phối giá trị |
|---|---|---:|---:|---|
| `review_id` | `VARCHAR` | 0 (`0%`) | 32.617 | `RV000001` .. `RV032617` |
| `cinema_id` | `VARCHAR` | 0 (`0%`) | 9 | `C01` (4.891), `C02` (3.848), `C07` (3.838), `C05` (3.686), `C09` (3.532), `C03` (3.513), `C04` (3.346), `C06` (3.077), `C08` (2.886) |
| `review_date` | `DATE` | 0 (`0%`) | 731 | Đủ 731/731 ngày: Min `2024-01-01` \| P25 `2024-07-05` \| P50 `2025-01-11` \| P75 `2025-06-30` \| Max `2025-12-31` |
| `platform` | `VARCHAR` | 0 (`0%`) | 3 | `Google Maps`: `16.270` (`49,88%`), `Ứng dụng`: `8.244` (`25,28%`), `Fanpage`: `8.103` (`24,84%`) |
| `rating` | `BIGINT` | 0 (`0%`) | 5 | Min: `1` \| P25: `2` \| P50: `3` \| P75: `4` \| Max: `5` \| Mean: `3,04` sao (`1*`: 4.499; `2*`: 9.760; `3*`: 5.190; `4*`: 6.196; `5*`: 6.972 — **0 dòng ngoài khoảng 1–5**) |
| `review_text` | `VARCHAR` | 0 (`0%`) | 686 | **0 dòng rỗng/thiếu nội dung**, **0 dòng chứa PII** (SĐT/email); phát hiện `365` dòng dư trùng lặp nội dung cùng ngày-rạp-nền tảng (`DQ-12`) |

---

## 4. Kiểm tra Toàn vẹn Khóa chính (PK) & Khóa ngoại (FK)

### 4.1. Tổng hợp Toàn vẹn Tham chiếu Khóa ngoại (Referential Integrity)

| Quan hệ (`Bảng con.Cột` $\rightarrow$ `Bảng cha.Cột`) | Tổng dòng bảng con | Số dòng `NULL` (`%`) | Số dòng có giá trị khớp bảng cha | Số dòng mồ côi không nối được *(Orphan)* | Giải thích nguyên nhân nghiệp vụ / kỹ thuật |
|---|---:|---:|---:|---:|---|
| `screens.cinema_id` $\rightarrow$ `cinemas.cinema_id` | 46 | 0 (`0%`) | 46 | **0** | Toàn vẹn 100%. |
| `members.home_cinema` $\rightarrow$ `cinemas.cinema_id` | 160.000 | 0 (`0%`) | 160.000 | **0** | Toàn vẹn 100% mã rạp (nhưng có `1.890` TV `C06` có `join_date` năm 2018 trước khi rạp mở năm 2019 – xem `DQ-11`). |
| `showtimes.cinema_id` $\rightarrow$ `cinemas.cinema_id` | 219.017 | 0 (`0%`) | 219.017 | **0** | Toàn vẹn 100% (và khớp 100% với `screens.cinema_id`). |
| `showtimes.screen_id` $\rightarrow$ `screens.screen_id` | 219.017 | 0 (`0%`) | 219.017 | **0** | Toàn vẹn 100%. |
| `showtimes.movie_id` $\rightarrow$ `movies.movie_id` | 219.017 | 0 (`0%`) | 219.017 | **0** | Toàn vẹn 100%. |
| `tickets.show_id` $\rightarrow$ `showtimes.show_id` | 3.884.198 | 0 (`0%`) | 3.884.198 | **0** | Toàn vẹn 100% (chiều ngược lại: có `20.232` suất chiếu không bán được vé nào). |
| `tickets.member_id` $\rightarrow$ `members.member_id` | 3.884.198 | **2.331.252 (`60,02%`)** | 1.552.946 | **0** | **Không có mã mồ côi (`0` orphan).** `2.331.252` dòng `NULL` là khách vãng lai mua vé không đăng nhập/không tích điểm thành viên. |
| `concessions.cinema_id` $\rightarrow$ `cinemas.cinema_id` | 675.756 | 0 (`0%`) | 675.756 | **0** | Toàn vẹn 100% (với các đơn có `booking_id`, `concessions.cinema_id` khớp 100% rạp chiếu của vé). |
| `concessions.booking_id` $\rightarrow$ `tickets.booking_id` | 675.756 | **182.492 (`27,01%`)** | 493.264 | **0** | **Không có mã mồ côi (`0` orphan).** `182.492` dòng `NULL` (chiếm `30,01%` kênh `Quầy`, `0%` kênh `Đặt trước online`) là giao dịch mua bắp nước lẻ tại quầy không quét mã vé. |
| `online_reviews.cinema_id` $\rightarrow$ `cinemas.cinema_id` | 32.617 | 0 (`0%`) | 32.617 | **0** | Toàn vẹn 100%. |
| `DATE(showtimes.show_start)` $\rightarrow$ `calendar_vn.date` | 219.017 | 0 (`0%`) | 219.017 | **0** | 100% suất chiếu (`01/01/2024 – 31/12/2025`) nối khớp bảng lịch Việt Nam. |

---

## 5. Hồ sơ Kiểm toán Chi tiết 13 Lỗi & Bất thường Chất lượng Dữ liệu Ẩn (`DQ-01` $\rightarrow$ `DQ-13`)

### `DQ-01` [CRITICAL] – Nhân bản khóa chính `ticket_id` (kèm bẫy biến đổi giá `= 0` và hoa/thường trên bản sao)
- **Bảng / Cột:** `tickets.csv` (`ticket_id`)
- **Quy mô ảnh hưởng:** **`5.000` mã `ticket_id`** bị xuất hiện 2 lần (tổng **`10.000` dòng liên quan**, dư **`5.000` dòng thừa** = `0,1287%` bảng `tickets`). Nếu không khử trùng sẽ làm phồng doanh thu vé thêm **`410.748.000 VNĐ`** và đẩy `559` suất chiếu bán hết vượt quá số ghế vật lý của phòng!
- **Phát hiện kỹ thuật cực kỳ quan trọng khi làm sạch:** Trong `5.000` cặp trùng `ticket_id`, có `4.943` cặp trùng y hệt 100% mọi cột, nhưng có **`57` cặp bị biến đổi dữ liệu trên 1 trong 2 bản sao**:
  - **`23` cặp lệch `price_paid`**: một dòng giữ giá thật (`60.000 – 115.000 VNĐ`), dòng bản sao bị ghi đè `price_paid = 0`! *(Nếu khử trùng ngẫu nhiên không sắp xếp `ORDER BY price_paid DESC` sẽ làm mất giá vé thật!)*
  - **`34` cặp lệch chữ hoa/thường cột `channel`**: một dòng ghi `'Quầy'` / `'Ứng dụng'`, dòng kia ghi `'quầy'` / `'ứng dụng'`.
- **Ví dụ bản ghi thật từ dữ liệu:**
  - Trùng hoàn toàn: `ticket_id='VE00089212', booking_id='BK00049422', show_id='SH0007178', booking_ts='2024-01-24 07:12', channel='Ứng dụng', price_paid=100000` (xuất hiện 2 dòng giống hệt).
  - Trùng nhưng lệch `price_paid`: `ticket_id='VE02855086', booking_id='BK01548783', show_id='SH0147174', member_id='M101278'` $\rightarrow$ Dòng 1: `price_paid='81000'`, Dòng 2: `price_paid='0'`.
  - Trùng nhưng lệch `channel`: `ticket_id='VE01424070', booking_id='BK00767125', show_id='SH0062020'` $\rightarrow$ Dòng 1: `channel='Quầy'`, Dòng 2: `channel='quầy'`.

### `DQ-02` [HIGH] – Giá vé thực trả `price_paid = 0` bất thường
- **Bảng / Cột:** `tickets.csv` (`price_paid`)
- **Quy mô ảnh hưởng:** **`7.870` dòng thô** (`0,2026%` bảng `tickets`; không có dòng nào `< 0`; các dòng dương đều nằm chuẩn trong khoảng `43.000 – 138.000 VNĐ`). Sau khi khử trùng `DQ-01` theo nguyên tắc ưu tiên giữ bản ghi `price_paid > 0`, còn lại **`7.847` vé duy nhất** có `price_paid = 0`.
- **Đặc điểm chẩn đoán:** Trải đều ngẫu nhiên (~0,20%) trên mọi kênh (`Quầy`: 3.012, `Ứng dụng`: 2.404, `Website`: 1.077, `Ví điện tử`: 854), mọi loại vé (`Người lớn`, `HSSV`, `Trẻ em`), kể cả khách không phải thành viên (`Non-member`) lẫn ghế `Đôi`/`VIP` $\rightarrow$ Đây là lỗi ghi nhận giao dịch `0đ` (hoặc vé mời/voucher không tách cờ khuyến mãi), cần gắn cờ `is_zero_price_ticket = 1` (loại khỏi mẫu số khi tính đơn giá bình quân vé trả tiền `Paid ATP`, hoặc nội suy/đối chiếu độ nhạy tùy quy tắc duyệt).
- **Ví dụ bản ghi thật:**
  - `VE00000261 | BK00000157 | SH0000026 | 2024-01-01 17:16 | Quầy | Người lớn | Thường | price_paid=0 | member_id=NULL`
  - `VE00000432 | BK00000258 | SH0000040 | 2024-01-01 18:56 | Quầy | Người lớn | Đôi | price_paid=0 | member_id=NULL`

### `DQ-03` [HIGH] – Trộn hai định dạng thời gian đặt vé trong `tickets.booking_ts`
- **Bảng / Cột:** `tickets.csv` (`booking_ts`) — *Lưu ý: `showtimes.show_start` và `concessions.txn_ts` chuẩn 100% ISO, không bị trộn.*
- **Quy mô ảnh hưởng:** **`466.064` dòng** (`11,9990%` ~ đúng 12% bảng `tickets`) bị ghi theo định dạng Việt Nam `DD/MM/YYYY HH:MM`, trong khi `3.418.134` dòng còn lại (`88,0010%`) ghi theo `YYYY-MM-DD HH:MM`. Khiến bộ đọc tự động ép kiểu cột `booking_ts` thành chuỗi `VARCHAR` (hoặc tệ hơn là đảo nhầm Ngày $\leftrightarrow$ Tháng cho các ngày $\le 12$ nếu parse sai kiểu Mỹ `MM/DD/YYYY`!).
- **Kiểm chứng sau parse đúng `%d/%m/%Y %H:%M`:** `0` dòng lỗi không đọc được, và **100% (`3.884.198 / 3.884.198`) vé đều có `booking_ts <= show_start`** (`0` vé đặt sau giờ chiếu!).
- **Ví dụ bản ghi thật:**
  - `VE00000016 | BK00000011 | SH0000003 | booking_ts='01/01/2024 05:11' | Ứng dụng | price_paid=66000`
  - `VE00000028 | BK00000018 | SH0000004 | booking_ts='01/01/2024 11:24' | Website | price_paid=115000`

### `DQ-04` [MEDIUM] – Không thống nhất chữ hoa / chữ thường ở cột kênh bán `tickets.channel`
- **Bảng / Cột:** `tickets.csv` (`channel`) — *Lưu ý: `concessions.purchase_channel` sạch 100%, không bị lỗi hoa/thường hay khoảng trắng thừa.*
- **Quy mô ảnh hưởng:** **`11.758` dòng** (`0,3027%` bảng `tickets`) bị viết toàn chữ thường thay vì viết hoa chữ cái đầu, làm tách 4 kênh thực tế thành 8 nhóm nếu `GROUP BY channel` trực tiếp:
  - `'quầy'`: `5.323` dòng (chuẩn: `'Quầy'`)
  - `'ứng dụng'`: `3.535` dòng (chuẩn: `'Ứng dụng'`)
  - `'website'`: `1.637` dòng (chuẩn: `'Website'`)
  - `'ví điện tử đối tác'`: `1.263` dòng (chuẩn: `'Ví điện tử đối tác'`)
- **Ví dụ bản ghi thật:**
  - `VE00001095 | BK00000650 | channel='quầy' | 2024-01-01 22:36 | price_paid=95000`
  - `VE00002383 | BK00001408 | channel='ứng dụng' | 2024-01-02 16:59 | price_paid=100000`

### `DQ-05` [CRITICAL] – Suất chiếu có `seats_available = 0` trong `showtimes.csv` nhưng vẫn mở bán vé bình thường
- **Bảng / Cột:** `showtimes.csv` (`seats_available`)
- **Quy mô ảnh hưởng:** **`472` suất chiếu** (`0,2155%` bảng `showtimes`) bị ghi `seats_available = 0`, dù sức chứa chuẩn của phòng trong `screens.seats` là `90 – 300` ghế (toàn bộ `218.545` suất còn lại đều có `seats_available == screens.seats`). Đặc biệt, **`417 / 472` suất này thực tế có bán tổng cộng `7.795` vé hợp lệ** (thậm chí nhiều suất bán đầy 130/130 ghế!) $\rightarrow$ Gây lỗi chia cho 0 (`DivisionByZero`) khi tính `Occupancy Rate` nếu không khôi phục từ `screens.seats`.
- **Ví dụ bản ghi thật:**
  - `show_id='SH0146614' | screen_id='C09-S3' | 2025-05-03 18:30 | seats_available=0 | screens.seats=130 | vé sạch đã bán=130`
  - `show_id='SH0112779' | screen_id='C03-S3' | 2025-01-11 20:45 | seats_available=0 | screens.seats=180 | vé sạch đã bán=152`

### `DQ-06` [HIGH] – Số vé bán thô vượt quá số ghế (`raw_tickets > seats`)
- **Bảng / Cột:** `showtimes.csv × tickets.csv × screens.csv`
- **Quy mô ảnh hưởng:** **`973` suất chiếu** (`0,4443%`) có số vé thô `> showtimes.seats_available`, trong đó có **`559` suất chiếu** có số vé thô vượt cả sức chứa vật lý `screens.seats` (`112–113` vé trên phòng `110` ghế; `152–153` vé trên phòng `150` ghế; `302` vé trên phòng `300` ghế).
- **Truy nguyên gốc rễ (Root-Cause Proof):** `973 = 417` suất lỗi `seats_available = 0` (`DQ-05`) `+ 559` suất bán hết 100% ghế bị cộng dồn vé nhân bản `ticket_id` (`DQ-01`) `- 3` suất giao nhau dính cả 2 lỗi. **Sau khi khử trùng `ticket_id` và khôi phục `screens.seats`, số suất có `clean_tickets > screens.seats` giảm về đúng `0` suất** (`4.081` suất chạm trần chính xác `100,0%`!).
- **Ví dụ bản ghi thật:**
  - `show_id='SH0109321' | screen_id='C07-S5' | screens.seats=110 | raw_tickets=113 | clean_dedup_tickets=110`
  - `show_id='SH0045403' | screen_id='C04-S4' | screens.seats=150 | raw_tickets=153 | clean_dedup_tickets=150`

### `DQ-07` [MEDIUM] – Chồng giờ chiếu giữa 2 suất liên tiếp trong cùng `screen_id` (`show_start + runtime_min`)
- **Bảng / Cột:** `showtimes.csv × movies.csv` (`show_start`, `runtime_min`)
- **Quy mô ảnh hưởng:** **`26.172` cặp suất chiếu chồng giờ** (liên quan đến **`45.872` suất chiếu duy nhất** = `20,9445%` tổng số suất toàn hệ thống), chưa tính thời gian dọn vệ sinh phòng giữa 2 suất:
  - **`20.082` cặp chồng `5` phút**: Xảy ra khi phim có `runtime_min = 140` phút được xếp vào khung lưới giờ chiếu cách nhau cố định `135` phút (`2 giờ 15 phút`).
  - **`6.090` cặp chồng `20` phút**: Xảy ra khi phim có `runtime_min = 155` phút được xếp vào khung lưới cố định `135` phút.
- **Ý nghĩa nghiệp vụ & Xử lý:** Đây vừa là lỗi quy tắc lập lịch tự động (cố định slot 135 phút bất kể độ dài phim), vừa là bằng chứng vận hành quan trọng cho bài toán tối ưu hóa lịch chiếu (`Q2`, `Q8`). Ở bước làm sạch, **không xóa các suất này** (vì có vé bán thật), mà gắn cờ `has_schedule_overlap = 1` và `overlap_minutes` để phân tích vận hành.
- **Ví dụ bản ghi thật:**
  - Phòng `C06-S1` ngày `2024-01-01`: `SH0000190` chiếu `MV0001` (`155` phút) lúc `09:00` $\rightarrow$ kết thúc `11:35`, nhưng `SH0000191` (`MV0005`) cùng phòng đã bắt đầu lúc `11:15` (chồng `20` phút).

### `DQ-08` [CRITICAL] – Sai đơn vị tiền tệ `concessions.amount` (nhân thừa `1.000` lần)
- **Bảng / Cột:** `concessions.csv` (`amount`)
- **Quy mô ảnh hưởng:** **`1.401` giao dịch** (`0,2073%` bảng `concessions`) bị nhân thừa đúng **`1.000` lần** (ví dụ `1` hộp `Bắp ngọt nhỏ` giá `55.000 VNĐ` bị ghi thành `55.000.000 VNĐ`; `2` `Combo gia đình` bị ghi thành **`438.000.000 VNĐ`**!).
- **Mức độ bóp méo báo cáo nếu bỏ sót:** Chỉ `0,21%` dòng lỗi này đã thổi phồng tổng doanh thu bắp nước thô từ **`82.366.144.000 VNĐ` (~82,37 tỷ)** vọt lên **`252.690.649.000 VNĐ` (~252,69 tỷ — gấp `3,07 lần` thực tế, sai lệch ảo `+170,32 tỷ VNĐ`!)**.
- **Phân rã theo cả 6 mặt hàng (100% khớp quy luật `× 1.000`, `0` dòng thiếu số 0 hay `<= 0`):**
  - `Bắp + nước (combo 1)`: chuẩn `89.000` $\rightarrow$ lỗi `89.000.000` (`421` dòng)
  - `Combo đôi 2 bắp 2 nước`: chuẩn `149.000` $\rightarrow$ lỗi `149.000.000` (`344` dòng)
  - `Bắp ngọt nhỏ`: chuẩn `55.000` $\rightarrow$ lỗi `55.000.000` (`197` dòng)
  - `Nước ngọt lớn`: chuẩn `39.000` $\rightarrow$ lỗi `39.000.000` (`163` dòng)
  - `Combo gia đình`: chuẩn `219.000` $\rightarrow$ lỗi `219.000.000` (`148` dòng)
  - `Snack + nước`: chuẩn `69.000` $\rightarrow$ lỗi `69.000.000` (`128` dòng)
- **Ví dụ bản ghi thật:**
  - `BN0000227 | C04 | 2024-01-01 15:40:00 | BK00000626 | Quầy | Bắp ngọt nhỏ | qty=1 | amount=55000000`
  - `BN0000724 | C09 | 2024-01-02 18:01:00 | BK00002136 | Quầy | Combo gia đình | qty=1 | amount=219000000`

### `DQ-09` [MEDIUM] – Giao dịch bắp nước thiếu `booking_id` (khách mua tại Quầy không quét vé)
- **Bảng / Cột:** `concessions.csv` (`booking_id`)
- **Quy mô ảnh hưởng:** **`182.492 / 675.756` giao dịch** (**`27,0056%`** toàn bảng `concessions`). Phân tách theo kênh:
  - Kênh `Đặt trước online` (`67.618` đơn): **`0` đơn thiếu `booking_id` (`0,00%`)**.
  - Kênh `Quầy` (`608.138` đơn): **`182.492` đơn thiếu `booking_id` (`30,0083%` ~ đúng 30% đơn tại quầy)**.
- **Ví dụ bản ghi thật:** `BN0000004 | C01 | 2024-01-01 13:27:00 | booking_id=NULL | Quầy | Bắp + nước (combo 1) | qty=1 | amount=89000`.
- *(Ghi chú phụ về biên thời gian: Có `10` đơn `Đặt trước online` phát sinh ngày `30–31/12/2023` gắn với các `booking_id` đặt vé sớm cho suất chiếu ngày `01/01/2024` — hoàn toàn hợp lệ về nghiệp vụ).*

### `DQ-10` [MEDIUM] – Năm sinh thành viên `members.birth_year` vô lý (`0`, `1900`, `2030`)
- **Bảng / Cột:** `members.csv` (`birth_year`)
- **Quy mô ảnh hưởng:** **`1.545 / 160.000` thành viên** (`0,9656%`) mang 3 giá trị vô lý:
  - `birth_year = 0`: **`498` dòng** (mặc định rỗng chuyển thành số 0)
  - `birth_year = 1900`: **`517` dòng** (124–125 tuổi – mốc ngày mặc định cổ điển của form nhập liệu)
  - `birth_year = 2030`: **`530` dòng** (năm sinh trong tương lai!)
  *(Toàn bộ `158.455` thành viên còn lại đều có `birth_year` hợp lệ từ `1965` đến `2011`, tức 13–60 tuổi).*
- **Ví dụ bản ghi thật:**
  - `M000080 | join_date=2020-02-25 | VVIP | Nữ | birth_year=0 | C02`
  - `M000274 | join_date=2023-01-15 | Thành viên | Nữ | birth_year=1900 | C09`
  - `M000504 | join_date=2023-06-11 | Thành viên | Nam | birth_year=2030 | C09`

### `DQ-11` [MEDIUM] – Bất nhất mốc thời gian `members.join_date` so với năm mở rạp và lịch sử mua vé
- **Bảng / Cột:** `members.csv` (`join_date`) đối chiếu `cinemas.open_year` & `tickets.booking_ts`
- **Quy mô ảnh hưởng (2 khía cạnh):**
  1. **`1.890` thành viên** (`1,1812%` bảng `members`) có `home_cinema = 'C06'` (Galaxy Biên Hòa, `open_year = 2019`) nhưng lại có `join_date` trong năm **`2018`** (trước khi rạp `C06` khai trương!).
  2. **`201.833` vé sạch** (thuộc **`23.354` thành viên**) có ngày đặt vé `DATE(booking_ts) < join_date` (sớm hơn tới `730` ngày — phản ánh việc gán hồi tố tài khoản hoặc cập nhật lại `join_date` khi nâng cấp/đồng bộ thẻ).
- **Ví dụ bản ghi thật:** `M123056 | join_date=2018-03-27 | home_cinema=C06 (open_year=2019) | tier=Thành viên`.

### `DQ-12` [LOW] – Đánh giá `online_reviews.csv` trùng lặp y hệt nội dung trong cùng ngày, rạp và nền tảng
- **Bảng / Cột:** `online_reviews.csv` (`cinema_id, review_date, platform, rating, review_text`)
- **Kiểm tra chuẩn cơ bản:** `0` dòng có `rating` ngoài `[1..5]`; `0` dòng thiếu/rỗng `review_text`; `0` dòng trùng `review_id`; `0` dòng lộ thông tin cá nhân (SĐT/Email).
- **Phát hiện trùng lặp nội dung:** Có **`359` cụm trùng** (tổng `724` dòng, dư **`365` dòng trùng lặp y hệt** = `1,1190%` bảng `online_reviews`) có cùng `cinema_id`, cùng `review_date`, cùng `platform`, cùng `rating` và cùng từng ký tự `review_text` (nhiều cụm lặp 3 lần liên tiếp với `review_id` sát nhau như `RV009221, RV009223, RV009224`, dấu hiệu lỗi gửi đúp / retry từ phía client hoặc crawler).
- **Ví dụ bản ghi thật:**
  - `RV009221, RV009223, RV009224` cùng tại `C02 | 2024-07-30 | Google Maps | 5* | "Đặt vé trên app nhanh, chọn ghế dễ."`
  - `RV013663, RV013667, RV013671` cùng tại `C02 | 2024-11-11 | Ứng dụng | 2* | "Bắp nước quá đắt so với giá vé."`

### `DQ-13` [MEDIUM – Phát hiện mở rộng] – Tài khoản `member_id` mua gom cực đoan phi vật lý (Outlier / Đại lý / Thẻ quầy dùng chung)
- **Bảng / Cột:** `tickets.csv × members.csv` (`member_id`, `tier`)
- **Quy mô ảnh hưởng:** Trong khi trung vị khách thành viên chỉ mua **`5` vé/2 năm** (`P90 = 22` vé, `P99 = 113` vé), có **`132` tài khoản** mua **`> 500` vé sạch** (nắm giữ tổng cộng **`190.197` vé sạch**; trong đó `44` tài khoản `> 1.000` vé). Đỉnh điểm là mã **`M146142`** (`tier = 'Thành viên'` hạng cơ bản, `home_cinema = 'C04'`) đứng tên **`51.656` vé thô (`51.573` vé sạch, `28.049` booking) trải khắp cả `9/9` cụm rạp ở 5 tỉnh/thành phố** trên cả 4 kênh (`Ứng dụng`: 21.150; `Quầy`: 13.026; `Website`: 9.607; `Ví điện tử`: 7.873)!
- **Hàm ý xử lý:** Không xóa doanh thu vé thật của các giao dịch này, nhưng **bắt buộc gắn cờ `is_b2b_or_aggregator_outlier = 1` (ngưỡng `> 500` vé/2 năm)** khi phân tích hành vi cá nhân CRM/RFM (`Q6`) để không làm méo trung bình tần suất của hạng `Thành viên`!

---

## 6. Phân tích Mẫu Ngẫu nhiên 100 Đánh giá & Thống kê Chủ đề Phàn nàn / Khen ngợi (`online_reviews.csv`)

- **Phương pháp lấy mẫu tái lập được:** `ORDER BY md5(review_id || '_GLX_DA301_SEED_42') LIMIT 100` (lưu đầy đủ 100 dòng đã kiểm duyệt ẩn danh PII tại `data/processed/sample_100_online_reviews.csv`).
- **Phân phối điểm sao trong mẫu 100 đánh giá:** `1 sao`: `14` (`14%`) \| `2 sao`: `32` (`32%`) \| `3 sao`: `11` (`11%`) \| `4 sao`: `17` (`17%`) \| `5 sao`: `26` (`26%`) $\rightarrow$ Trung bình mẫu `3,09` sao (rất sát trung bình toàn cục `3,04` sao của `32.617` đánh giá).
- **Cấu trúc văn bản phát hiện khi đọc trực tiếp 100 mẫu:** Một đánh giá có thể chứa 1 mệnh đề đơn hoặc ghép 2 mệnh đề trái chiều (ví dụ mẫu `#27 RV030407` – `2 sao`: *"App lỗi thanh toán, phải ra quầy mua lại. Nhân viên soát vé thân thiện."*).

### 6.1. Thống kê các Chủ đề Phàn nàn Phổ biến Nhất (Đối chiếu Mẫu 100 & Toàn bộ 32.617 Review)

| Hạng (Toàn cục) | Nhóm chủ đề phàn nàn | Tần suất trong Mẫu `n = 100` | Tần suất Toàn bảng (`N = 32.617`) | Tỷ lệ `%` toàn bảng | Trích dẫn mẫu thực tế (đã kiểm tra không chứa PII) |
|---:|---|---:|---:|---:|---|
| **1** | **Chất lượng, giá Bắp nước & Phục vụ quầy F&B** *(bắp nguội, nước nhạt, giá đắt so với vé, nhân viên quầy chậm)* | **9** / 100 | **4.853** | **14,88%** | `[RV013840 - C01 - 2*]`: *"Nhân viên quầy bắp nước chậm, thái độ không vui."*<br>`[RV004182 - C09 - 1*]`: *"Bắp bị nguội, nước ngọt nhạt."* |
| **2** | **Cơ sở vật chất Phòng chiếu & Vệ sinh** *(ghế cũ bị lún, phòng có mùi ẩm, nhà vệ sinh không sạch)* | **17** / 100 | **4.558** | **13,97%** | `[RV015456 - C02 - 1*]`: *"Nhà vệ sinh không sạch."*<br>`[RV008888 - C04 - 1*]`: *"Phòng chiếu có mùi ẩm."* |
| **3** | **Trải nghiệm Ứng dụng & Đặt trước F&B Online** *(không đặt trước được bắp nước trên App phải xếp hàng, App lỗi thanh toán)* | **10** / 100 | **4.078** | **12,50%** | `[RV023446 - C01 - 2*]`: *"Không đặt trước bắp nước được trên app, phải xếp hàng."*<br>`[RV004923 - C07 - 2*]`: *"App lỗi thanh toán, phải ra quầy mua lại."* |
| **4** | **Giá vé cuối tuần & Thiếu suất tối phim hot** *(giá cuối tuần cao, ít suất tối khiến phim hot hết vé – bằng chứng trực tiếp của Censored Demand!)* | **8** / 100 | **3.087** | **9,46%** | `[RV022091 - C04 - 2*]`: *"Xếp lịch suất tối ít quá, phim hot hết vé."*<br>`[RV020673 - C05 - 2*]`: *"Giá vé cuối tuần hơi cao."* |
| **5** | **Sự cố Kỹ thuật Hình ảnh & Âm thanh** *(máy chiếu vệt sáng, màn mờ nhòe, kính/hình 3D tối, âm thanh rè — **tập trung đột biến 15,84% tại rạp `C07` Đà Nẵng!**)* | **9** / 100 | **2.417** | **7,41%** | `[RV001675 - C07 - 1*]`: *"Hình bị tối, xem 3D như xem trong sương."*<br>`[RV029361 - C04 - 1*]`: *"Máy chiếu có vệt sáng giữa màn hình, rất khó chịu."* |
| **6** | **Nội dung phim chiếu** *(phim dài, hơi chán)* | **2** / 100 | **1.428** | **4,38%** | `[RV021247 - C06 - 1*]`: *"Phim dài, hơi chán."* |

### 6.2. Thống kê các Chủ đề Khen ngợi Phổ biến Nhất (Đối chiếu Mẫu 100 & Toàn bộ 32.617 Review)

| Hạng (Toàn cục) | Nhóm chủ đề khen ngợi | Tần suất trong Mẫu `n = 100` | Tần suất Toàn bảng (`N = 32.617`) | Tỷ lệ `%` toàn bảng | Trích dẫn mẫu thực tế (đã kiểm tra không chứa PII) |
|---:|---|---:|---:|---:|---|
| **1** | **Không gian rạp, ghế ngồi êm & chất lượng nghe nhìn tốt** | **10** / 100 | **4.156** | **12,74%** | `[RV004396 - C07 - 5*]`: *"Ghế ngồi êm, phòng sạch sẽ."*<br>`[RV016102 - C03 - 5*]`: *"Rạp rộng, xem rất thích."* |
| **2** | **Thái độ nhân viên soát vé & hỗ trợ tại rạp thân thiện, nhiệt tình** | **15** / 100 | **4.137** | **12,68%** | `[RV023496 - C02 - 5*]`: *"Nhân viên lịch sự, hướng dẫn tận tình."*<br>`[RV008341 - C01 - 4*]`: *"Bạn nhân viên hỗ trợ đổi ghế rất nhiệt tình."* |
| **3** | **Bắp nóng giòn & Combo đôi đáng tiền** | **7** / 100 | **4.060** | **12,45%** | `[RV008584 - C06 - 5*]`: *"Bắp ngon, nóng giòn."*<br>`[RV030481 - C04 - 4*]`: *"Combo đôi đáng tiền."* |
| **4** | **Mức giá hợp lý & Ưu đãi Thứ Ba giá rẻ** | **9** / 100 | **3.038** | **9,31%** | `[RV009472 - C05 - 4*]`: *"Giá vé hợp lý, thứ Ba rất rẻ."*<br>`[RV020950 - C05 - 5*]`: *"Giá ổn so với chất lượng."* |
| **5** | **Giao diện đặt vé & chọn ghế trên App nhanh, dễ dùng** *(khi không gặp lỗi cổng thanh toán)* | **7** / 100 | **2.053** | **6,29%** | `[RV013790 - C09 - 5*]`: *"Đặt vé trên app nhanh, chọn ghế dễ."* |
| **6** | **Chất lượng bộ phim hay, đáng xem** | **13** / 100 | **1.542** | **4,73%** | `[RV019030 - C05 - 5*]`: *"Phim hay, đáng xem."* |

---

## 7. Từ điển Dữ liệu Đầy đủ (Complete Data Dictionary – 8 Bảng Nội bộ & 1 Bảng Lịch Ngoài)

| Bảng | Tên cột | Kiểu chuẩn sau làm sạch | Vai trò khóa | Miền giá trị / Đơn vị | Ý nghĩa nghiệp vụ & Quy tắc xử lý |
|---|---|---|---|---|---|
| `cinemas` | `cinema_id` | `VARCHAR` | **PK** | `C01` .. `C09` | Mã định danh duy nhất của cụm rạp chiếu phim Galaxy. |
| `cinemas` | `cinema_name` | `VARCHAR` | — | 9 tên rạp | Tên thương mại của cụm rạp. |
| `cinemas` | `city` | `VARCHAR` | — | 5 tỉnh/thành | Thành phố/Tỉnh đặt rạp (`TP.HCM`, `Hà Nội`, `Đà Nẵng`, `Cần Thơ`, `Đồng Nai`). |
| `cinemas` | `district` | `VARCHAR` | — | 9 quận/huyện/TP | Quận/Huyện hoặc Thành phố trực thuộc tỉnh nơi đặt cụm rạp. |
| `cinemas` | `open_year` | `INTEGER` | — | `2009 .. 2019` | Năm khai trương cụm rạp (dùng kiểm soát tuổi đời cơ sở vật chất/máy chiếu). |
| `screens` | `screen_id` | `VARCHAR` | **PK** | `C01-S1` .. `C09-S5` | Mã định danh duy nhất của phòng chiếu. |
| `screens` | `cinema_id` | `VARCHAR` | **FK** $\rightarrow$ `cinemas` | `C01` .. `C09` | Mã cụm rạp sở hữu phòng chiếu. |
| `screens` | `screen_no` | `INTEGER` | — | `1 .. 6` | Số thứ tự phòng chiếu trong cụm rạp (`1` luôn là phòng `Màn hình lớn`). |
| `screens` | `screen_type` | `VARCHAR` | — | `2D`, `3D`, `Màn hình lớn` | Công nghệ/định dạng chuẩn của phòng chiếu. |
| `screens` | `seats` | `INTEGER` | — | `90 .. 300` ghế | Tổng sức chứa ghế thiết kế chuẩn của phòng chiếu (nguồn chuẩn khôi phục `DQ-05`). |
| `movies` | `movie_id` | `VARCHAR` | **PK** | `MV0001` .. `MV0237` | Mã định danh duy nhất của bộ phim. |
| `movies` | `title` | `VARCHAR` | — | 237 tên phim | Tựa đề bộ phim. |
| `movies` | `genre` | `VARCHAR` | — | 7 thể loại | Thể loại chính của phim (`Hành động`, `Hoạt hình`, `Kinh dị`, `Hài`, v.v.). |
| `movies` | `origin` | `VARCHAR` | — | 7 nhóm quốc gia | Quốc gia sản xuất (`Mỹ`, `Việt Nam`, `Hàn Quốc`, `Thái Lan`, `Nhật Bản`, `Trung Quốc`, `Khác`). |
| `movies` | `release_date` | `DATE` | — | `2023-12-01 .. 2025-12-26` | Ngày khởi chiếu chính thức (mốc gốc tính `film_age_days` và `film_age_weeks`). |
| `movies` | `runtime_min` | `INTEGER` | — | `95 .. 155` phút | Thời lượng chiếu chính thức của phim (phút). |
| `movies` | `age_rating` | `VARCHAR` | — | `P`, `T13`, `T16`, `T18` | Phân loại độ tuổi phổ biến phim theo quy định Luật Điện ảnh Việt Nam. |
| `movies` | `distributor` | `VARCHAR` | — | `Nhà phát hành A .. E` | Đơn vị phát hành bộ phim. |
| `movies` | `partner_title` | `TINYINT` | — | `0` hoặc `1` | Cờ đánh dấu phim hợp tác đối tác (`1` = phim đối tác, `0` = phim thương mại thường). |
| `members` | `member_id` | `VARCHAR` | **PK** | `M000001` .. `M160000` | Mã thành viên ẩn danh (tuyệt đối không chứa và không khôi phục PII). |
| `members` | `join_date` | `DATE` | — | `2018-01-01 .. 2025-12-31` | Ngày đăng ký tài khoản thành viên (cần gắn cờ bất nhất thời gian `DQ-11`). |
| `members` | `tier` | `VARCHAR` | — | `Thành viên`, `VIP`, `VVIP` | Hạng thẻ khách hàng thân thiết hiện tại. |
| `members` | `gender` | `VARCHAR` | — | `Nam`, `Nữ` | Giới tính khai báo. |
| `members` | `birth_year` | `INTEGER` (nullable) | — | Hợp lệ `1965 .. 2011` | Năm sinh thành viên (chuyển `0`, `1900`, `2030` thành `NULL` ở bước làm sạch `DQ-10`). |
| `members` | `home_cinema` | `VARCHAR` | **FK** $\rightarrow$ `cinemas` | `C01` .. `C09` | Cụm rạp chính gắn với hồ sơ thành viên. |
| `showtimes` | `show_id` | `VARCHAR` | **PK** | `SH0000001` .. `SH0219017` | Mã định danh duy nhất của suất chiếu. |
| `showtimes` | `cinema_id` | `VARCHAR` | **FK** $\rightarrow$ `cinemas` | `C01` .. `C09` | Mã rạp tổ chức suất chiếu. |
| `showtimes` | `screen_id` | `VARCHAR` | **FK** $\rightarrow$ `screens` | `C01-S1` .. `C09-S5` | Mã phòng chiếu của suất chiếu. |
| `showtimes` | `movie_id` | `VARCHAR` | **FK** $\rightarrow$ `movies` | `MV0001` .. `MV0237` | Mã phim trình chiếu. |
| `showtimes` | `show_start` | `TIMESTAMP` | — | `2024-01-01 .. 2025-12-31` | Thời điểm bắt đầu suất chiếu (`YYYY-MM-DD HH:MM`). |
| `showtimes` | `format` | `VARCHAR` | — | `2D`, `3D`, `Màn hình lớn` | Định dạng trình chiếu của suất. |
| `showtimes` | `base_price` | `BIGINT` | — | `45.000 .. 125.000` VNĐ | Giá vé cơ sở niêm yết của suất chiếu (VNĐ). |
| `showtimes` | `seats_available` | `INTEGER` | — | Chuẩn `90 .. 300` ghế | Số ghế mở bán của suất (khôi phục 472 dòng `= 0` từ `screens.seats` ở `DQ-05`). |
| `tickets` | `ticket_id` | `VARCHAR` | **PK** *(sau khử trùng)* | `VE00000001` .. | Mã vé duy nhất (cần khử `5.000` bản ghi nhân bản `DQ-01`). |
| `tickets` | `booking_id` | `VARCHAR` | Khóa liên kết F&B | `BK00000001` .. | Mã đơn đặt vé (1 `booking_id` gồm 1 hoặc nhiều `ticket_id` mua cùng lần). |
| `tickets` | `show_id` | `VARCHAR` | **FK** $\rightarrow$ `showtimes` | `SH0000001` .. | Mã suất chiếu của vé. |
| `tickets` | `booking_ts` | `TIMESTAMP` | — | `2023-12-30 .. 2025-12-31` | Thời điểm đặt/mua vé (hợp nhất 2 định dạng `YYYY-MM-DD` và `DD/MM/YYYY` ở `DQ-03`). |
| `tickets` | `channel` | `VARCHAR` | — | `Quầy`, `Ứng dụng`, `Website`, `Ví điện tử đối tác` | Kênh bán vé (chuẩn hóa chữ hoa đầu dòng cho `11.758` dòng chữ thường `DQ-04`). |
| `tickets` | `ticket_type` | `VARCHAR` | — | `Người lớn`, `HSSV`, `Trẻ em` | Phân loại đối tượng khách trên vé. |
| `tickets` | `seat_type` | `VARCHAR` | — | `Thường`, `VIP`, `Đôi` | Hạng ghế của vé (`1` dòng vé = `1` đơn vị công suất ghế trong `screens.seats`). |
| `tickets` | `price_paid` | `BIGINT` | — | Dương: `43.000 .. 138.000` VNĐ | Số tiền thực thu trên vé (`VNĐ`; xử lý riêng `7.847` vé sạch có `price_paid = 0` ở `DQ-02`). |
| `tickets` | `member_id` | `VARCHAR` (nullable) | **FK** $\rightarrow$ `members` | `NULL` (`60,02%`) hoặc `M...` | Mã thành viên tích điểm (`NULL` là khách vãng lai không đăng nhập thành viên). |
| `concessions` | `concession_id` | `VARCHAR` | **PK** | `BN0000001` .. `BN0675756` | Mã dòng giao dịch bắp nước. |
| `concessions` | `cinema_id` | `VARCHAR` | **FK** $\rightarrow$ `cinemas` | `C01` .. `C09` | Cụm rạp phát sinh giao dịch bắp nước. |
| `concessions` | `txn_ts` | `TIMESTAMP` | — | `2023-12-30 .. 2025-12-31` | Thời điểm thanh toán/ghi nhận đơn bắp nước. |
| `concessions` | `booking_id` | `VARCHAR` (nullable) | **FK** $\rightarrow$ `tickets.booking_id` | `NULL` (`27,01%`) hoặc `BK...` | Mã đặt vé liên kết (`NULL` khi khách mua trực tiếp tại Quầy không quét vé `DQ-09`). |
| `concessions` | `purchase_channel` | `VARCHAR` | — | `Quầy`, `Đặt trước online` | Kênh mua bắp nước. |
| `concessions` | `item` | `VARCHAR` | — | 6 sản phẩm/combo | Tên mặt hàng hoặc combo bắp nước. |
| `concessions` | `quantity` | `INTEGER` | — | `1` hoặc `2` | Số lượng đơn vị sản phẩm/combo trong dòng giao dịch. |
| `concessions` | `amount` | `BIGINT` | — | Chuẩn `39.000 .. 438.000` VNĐ | Thành tiền (`VNĐ`; chia `1.000` cho `1.401` dòng bị nhân thừa `1.000` lần ở `DQ-08`). |
| `online_reviews` | `review_id` | `VARCHAR` | **PK** | `RV000001` .. `RV032617` | Mã định danh đánh giá trực tuyến. |
| `online_reviews` | `cinema_id` | `VARCHAR` | **FK** $\rightarrow$ `cinemas` | `C01` .. `C09` | Cụm rạp được đánh giá. |
| `online_reviews` | `review_date` | `DATE` | — | `2024-01-01 .. 2025-12-31` | Ngày đăng đánh giá. |
| `online_reviews` | `platform` | `VARCHAR` | — | `Google Maps`, `Ứng dụng`, `Fanpage` | Nền tảng thu thập đánh giá. |
| `online_reviews` | `rating` | `TINYINT` | — | `1 .. 5` sao | Điểm đánh giá sao nguyên từ 1 đến 5. |
| `online_reviews` | `review_text` | `VARCHAR` | — | Văn bản tiếng Việt | Nội dung nhận xét của khách (khử/gắn cờ `365` dòng trùng lặp cùng ngày-rạp `DQ-12`). |
| `calendar_vn` | `date` | `DATE` | **PK** | `2024-01-01 .. 2025-12-31` | Ngày dương lịch (`731` ngày). |
| `calendar_vn` | `day_of_week_num` / `vn` | `TINYINT` / `VARCHAR` | — | `1..7` / `Thứ Hai..Chủ Nhật` | Thứ trong tuần theo chuẩn ISO (`1` = Thứ Hai, `2` = Thứ Ba, ..., `7` = Chủ Nhật). |
| `calendar_vn` | `is_weekend` | `TINYINT` | — | `0`, `1` | Cờ ngày cuối tuần (`Thứ Bảy`, `Chủ Nhật`). |
| `calendar_vn` | `is_tuesday` / `is_tuesday_45k` | `TINYINT` | — | `0`, `1` | Cờ ngày Thứ Ba (`105` ngày) và cờ Thứ Ba áp dụng giá ưu đãi `45K` từ `04/06/2024` (`83` ngày). |
| `calendar_vn` | `is_tet_holiday` / `tet_day_label` | `TINYINT` / `VARCHAR` | — | `0`, `1` / `29_Tet..Mung_10` | Cờ kỳ nghỉ Tết Nguyên Đán chính thức (`16` ngày) và nhãn ngày mùa phim Tết. |
| `calendar_vn` | `is_public_holiday` / `is_holiday_break` | `TINYINT` | — | `0`, `1` | Ngày lễ theo Bộ luật Lao động (`22` ngày) và kỳ nghỉ lễ liên tục có hoán đổi/nghỉ bù (`40` ngày). |
| `calendar_vn` | `is_summer_break` | `TINYINT` | — | `0`, `1` | Cờ mùa nghỉ hè học sinh tháng 6–8 (`184` ngày). |
| `calendar_vn` | `day_category` | `VARCHAR` | — | 7 nhóm ngày | Phân nhóm ngày ưu tiên không chồng lấn phục vụ mô hình hóa nhu cầu. |
