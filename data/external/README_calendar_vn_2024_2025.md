# Metadata Dữ liệu Lịch Việt Nam 2024–2025 (`calendar_vn_2024_2025.csv`)

- **Tệp dữ liệu:** `data/external/calendar_vn_2024_2025.csv`
- **Mã nguồn sinh dữ liệu:** `src/00_build_external_calendar.py`
- **Ngày khởi tạo:** `2026-12-15`
- **Phạm vi thời gian:** `2024-01-01` đến `2025-12-31` (**731 ngày** = 366 ngày năm 2024 + 365 ngày năm 2025)

## Nguồn pháp lý & đối chiếu
1. **Bộ luật Lao động 2019** (Điều 112 quy định các ngày nghỉ lễ, tết hưởng nguyên lương).
2. **Thông báo số 5015/TB-LĐTBXH** (ngày 22/11/2023) và **Thông báo số 1570/TB-BLĐTBXH** (ngày 12/04/2024) của Bộ Lao động – Thương binh và Xã hội về lịch nghỉ Tết Nguyên Đán Giáp Thìn (08/02/2024–14/02/2024, Mùng 1 = 10/02/2024), Giỗ Tổ Hùng Vương (18/04/2024), kỳ nghỉ 5 ngày dịp 30/4–1/5 (27/04/2024–01/05/2024, làm bù Thứ Bảy 04/05/2024) và Quốc khánh 2/9 (31/08/2024–03/09/2024).
3. **Thông báo số 6150/TB-BLĐTBXH** (ngày 03/12/2024) của Bộ Lao động – Thương binh và Xã hội về lịch nghỉ Tết Nguyên Đán Ất Tỵ (25/01/2025–02/02/2025, Mùng 1 = 29/01/2025), Giỗ Tổ Hùng Vương (05/04/2025–07/04/2025, chính lễ 07/04/2025), kỳ nghỉ 5 ngày dịp 30/4–1/5 (30/04/2025–04/05/2025, làm bù Thứ Bảy 26/04/2025) và Quốc khánh 2/9 (30/08/2025–02/09/2025).
4. **Mùa nghỉ hè học sinh:** Tháng 6, 7, 8 hằng năm (`01/06`–`31/08`) theo khung kế hoạch năm học phổ thông của Bộ Giáo dục & Đào tạo.
5. **Chính sách Galaxy Cinema:** Cờ `is_tuesday_45k = 1` cho tất cả các ngày Thứ Ba kể từ ngày `2024-06-04` trở đi.

## Thống kê kiểm chứng
| Chỉ tiêu | Giá trị |
|---|---|
| Tổng số ngày (`2024-01-01` .. `2025-12-31`) | 731 |
| Tổng số ngày Thứ Ba (`is_tuesday = 1`) | 105 |
| Số ngày Thứ Ba áp dụng giá 45K (`is_tuesday_45k = 1`, từ `2024-06-04`) | 83 |
| Số ngày nghỉ Tết Nguyên Đán chính thức (`is_tet_holiday = 1`) | 16 |
| Số ngày lễ theo luật định (`is_public_holiday = 1`) | 22 |
| Số ngày thuộc kỳ nghỉ lễ liên tục (`is_holiday_break = 1`) | 40 |
| Số ngày mùa hè tháng 6–8 (`is_summer_break = 1`) | 184 |
