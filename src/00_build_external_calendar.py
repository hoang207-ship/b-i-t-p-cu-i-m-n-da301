"""
02_build_external_calendar.py
Dự án: DA301 – Đề 08: Galaxy Cinema (GLX-OPS-DA-08)
Mục đích: Tạo bảng lịch Việt Nam 2024-2025 (731 ngày) phục vụ phân tích nhu cầu vé,
          hiệu ứng Thứ Ba Vui Vẻ 45K (từ 04/06/2024), Tết Nguyên Đán, ngày lễ lớn và mùa hè.
Nguồn tham chiếu pháp lý & lịch:
  1. Bộ luật Lao động 2019 (Điều 112 - Nghỉ lễ, tết).
  2. Thông báo số 5015/TB-LĐTBXH ngày 22/11/2023 và Thông báo số 1570/TB-BLĐTBXH ngày 12/04/2024
     của Bộ Lao động - Thương binh và Xã hội về lịch nghỉ lễ, Tết năm 2024.
  3. Thông báo số 6150/TB-BLĐTBXH ngày 03/12/2024 của Bộ Lao động - Thương binh và Xã hội
     về lịch nghỉ Tết Âm lịch và nghỉ lễ năm 2025.
  4. Khung kế hoạch thời gian năm học của Bộ Giáo dục & Đào tạo (nghỉ hè học sinh: tháng 6-8).
Ngày tạo: 2026-12-15
"""

from __future__ import annotations
import csv
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = PROJECT_ROOT / "data" / "external" / "calendar_vn_2024_2025.csv"
OUT_META = PROJECT_ROOT / "data" / "external" / "README_calendar_vn_2024_2025.md"

CREATED_AT = "2026-12-15"
SOURCE_REF = (
    "Bo luat Lao dong 2019 (Dieu 112); TB 5015/TB-LDTBXH (22/11/2023); "
    "TB 1570/TB-BLDTBXH (12/04/2024); TB 6150/TB-BLDTBXH (03/12/2024); Bo GD&DT (He T6-T8)"
)

DOW_VN = {
    1: "Thứ Hai",
    2: "Thứ Ba",
    3: "Thứ Tư",
    4: "Thứ Năm",
    5: "Thứ Sáu",
    6: "Thứ Bảy",
    7: "Chủ Nhật",
}

DOW_EN = {
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
    7: "Sunday",
}


def daterange(start: date, end: date):
    curr = start
    while curr <= end:
        yield curr
        curr += timedelta(days=1)


# 1. Ngày lễ theo luật định (Statutory holidays)
STATUTORY_HOLIDAYS: dict[date, str] = {
    # 2024
    date(2024, 1, 1): "Tết Dương lịch 2024",
    date(2024, 2, 9): "Tết Nguyên Đán Giáp Thìn (30 Tết)",
    date(2024, 2, 10): "Tết Nguyên Đán Giáp Thìn (Mùng 1 Tết)",
    date(2024, 2, 11): "Tết Nguyên Đán Giáp Thìn (Mùng 2 Tết)",
    date(2024, 2, 12): "Tết Nguyên Đán Giáp Thìn (Mùng 3 Tết)",
    date(2024, 2, 13): "Tết Nguyên Đán Giáp Thìn (Mùng 4 Tết)",
    date(2024, 4, 18): "Giỗ Tổ Hùng Vương 2024 (10/3 ÂL)",
    date(2024, 4, 30): "Ngày Chiến thắng 30/4",
    date(2024, 5, 1): "Ngày Quốc tế Lao động 1/5",
    date(2024, 9, 2): "Quốc khánh 2/9",
    date(2024, 9, 3): "Nghỉ lễ Quốc khánh 2/9",
    # 2025
    date(2025, 1, 1): "Tết Dương lịch 2025",
    date(2025, 1, 27): "Tết Nguyên Đán Ất Tỵ (28 Tết)",
    date(2025, 1, 28): "Tết Nguyên Đán Ất Tỵ (29 Tết - Giao thừa)",
    date(2025, 1, 29): "Tết Nguyên Đán Ất Tỵ (Mùng 1 Tết)",
    date(2025, 1, 30): "Tết Nguyên Đán Ất Tỵ (Mùng 2 Tết)",
    date(2025, 1, 31): "Tết Nguyên Đán Ất Tỵ (Mùng 3 Tết)",
    date(2025, 4, 7): "Giỗ Tổ Hùng Vương 2025 (10/3 ÂL)",
    date(2025, 4, 30): "Ngày Chiến thắng 30/4",
    date(2025, 5, 1): "Ngày Quốc tế Lao động 1/5",
    date(2025, 9, 1): "Nghỉ lễ Quốc khánh 2/9",
    date(2025, 9, 2): "Quốc khánh 2/9",
}

# 2. Kỳ nghỉ lễ liên tục chính thức (bao gồm nghỉ bù & hoán đổi theo thông báo Bộ LĐ-TB&XH)
HOLIDAY_BREAK_WINDOWS: list[tuple[date, date, str]] = [
    (date(2024, 1, 1), date(2024, 1, 1), "Kỳ nghỉ Tết Dương lịch 2024"),
    (date(2024, 2, 8), date(2024, 2, 14), "Kỳ nghỉ Tết Nguyên Đán Giáp Thìn 2024 (7 ngày)"),
    (date(2024, 4, 18), date(2024, 4, 18), "Kỳ nghỉ Giỗ Tổ Hùng Vương 2024"),
    (date(2024, 4, 27), date(2024, 5, 1), "Kỳ nghỉ Lễ 30/4 - 1/5 năm 2024 (5 ngày)"),
    (date(2024, 8, 31), date(2024, 9, 3), "Kỳ nghỉ Quốc khánh 2/9 năm 2024 (4 ngày)"),
    (date(2025, 1, 1), date(2025, 1, 1), "Kỳ nghỉ Tết Dương lịch 2025"),
    (date(2025, 1, 25), date(2025, 2, 2), "Kỳ nghỉ Tết Nguyên Đán Ất Tỵ 2025 (9 ngày)"),
    (date(2025, 4, 5), date(2025, 4, 7), "Kỳ nghỉ Giỗ Tổ Hùng Vương 2025 (3 ngày)"),
    (date(2025, 4, 30), date(2025, 5, 4), "Kỳ nghỉ Lễ 30/4 - 1/5 năm 2025 (5 ngày)"),
    (date(2025, 8, 30), date(2025, 9, 2), "Kỳ nghỉ Quốc khánh 2/9 năm 2025 (4 ngày)"),
]

# 3. Ngày đi làm bù thứ Bảy do hoán đổi kỳ nghỉ 30/4 - 1/5
MAKEUP_WORKDAYS: set[date] = {
    date(2024, 5, 4),   # Làm bù cho Thứ Hai 29/04/2024
    date(2025, 4, 26),  # Làm bù cho Thứ Sáu 02/05/2025
}

# 4. Nhãn chi tiết mùa phim Tết (từ 29/26 Tết đến Mùng 10 Tết - cao điểm phòng vé VN)
TET_LABELS: dict[date, str] = {
    # Tết Giáp Thìn 2024 (Mùng 1 = 10/02/2024)
    date(2024, 2, 8): "29_Tet_2024",
    date(2024, 2, 9): "30_Tet_2024",
    date(2024, 2, 10): "Mung_1_Tet_2024",
    date(2024, 2, 11): "Mung_2_Tet_2024",
    date(2024, 2, 12): "Mung_3_Tet_2024",
    date(2024, 2, 13): "Mung_4_Tet_2024",
    date(2024, 2, 14): "Mung_5_Tet_2024",
    date(2024, 2, 15): "Mung_6_Tet_2024",
    date(2024, 2, 16): "Mung_7_Tet_2024",
    date(2024, 2, 17): "Mung_8_Tet_2024",
    date(2024, 2, 18): "Mung_9_Tet_2024",
    date(2024, 2, 19): "Mung_10_Tet_2024",
    # Tết Ất Tỵ 2025 (Tháng Chạp đủ 29 ngày, Mùng 1 = 29/01/2025)
    date(2025, 1, 25): "26_Tet_2025",
    date(2025, 1, 26): "27_Tet_2025",
    date(2025, 1, 27): "28_Tet_2025",
    date(2025, 1, 28): "29_Tet_2025",
    date(2025, 1, 29): "Mung_1_Tet_2025",
    date(2025, 1, 30): "Mung_2_Tet_2025",
    date(2025, 1, 31): "Mung_3_Tet_2025",
    date(2025, 2, 1): "Mung_4_Tet_2025",
    date(2025, 2, 2): "Mung_5_Tet_2025",
    date(2025, 2, 3): "Mung_6_Tet_2025",
    date(2025, 2, 4): "Mung_7_Tet_2025",
    date(2025, 2, 5): "Mung_8_Tet_2025",
    date(2025, 2, 6): "Mung_9_Tet_2025",
    date(2025, 2, 7): "Mung_10_Tet_2025",
}

# 5. Ngày sự kiện thương mại ngành rạp (không phải ngày nghỉ lễ pháp lý)
COMMERCIAL_EVENTS: dict[tuple[int, int], str] = {
    (2, 14): "Valentine 14/2",
    (3, 8): "Quốc tế Phụ nữ 8/3",
    (6, 1): "Quốc tế Thiếu nhi 1/6",
    (10, 20): "Phụ nữ Việt Nam 20/10",
    (10, 31): "Halloween 31/10",
    (12, 24): "Đêm Giáng sinh 24/12",
    (12, 25): "Giáng sinh 25/12",
    (12, 31): "Đêm Giao thừa Dương lịch 31/12",
}


def get_break_name(d: date) -> str:
    for s, e, name in HOLIDAY_BREAK_WINDOWS:
        if s <= d <= e:
            return name
    return ""


def build_calendar() -> list[dict]:
    rows: list[dict] = []
    promo_start = date(2024, 6, 4)

    for d in daterange(date(2024, 1, 1), date(2025, 12, 31)):
        iso_dow = d.isoweekday()  # 1=Mon .. 7=Sun
        is_weekend = 1 if iso_dow in (6, 7) else 0
        is_tuesday = 1 if iso_dow == 2 else 0
        is_tuesday_45k = 1 if (is_tuesday == 1 and d >= promo_start) else 0

        statutory_name = STATUTORY_HOLIDAYS.get(d, "")
        is_public_holiday = 1 if statutory_name else 0

        break_name = get_break_name(d)
        is_holiday_break = 1 if break_name else 0

        is_tet_official = 1 if (
            date(2024, 2, 8) <= d <= date(2024, 2, 14)
            or date(2025, 1, 25) <= d <= date(2025, 2, 2)
        ) else 0
        tet_label = TET_LABELS.get(d, "")
        is_tet_boxoffice_window = 1 if tet_label else 0

        is_summer_break = 1 if d.month in (6, 7, 8) else 0
        is_makeup_workday = 1 if d in MAKEUP_WORKDAYS else 0
        commercial_event = COMMERCIAL_EVENTS.get((d.month, d.day), "")

        # Phân loại ngày ưu tiên phục vụ phân tích doanh thu/lấp đầy
        if is_tet_official:
            day_category = "Tet_Nguyen_Dan"
        elif is_holiday_break:
            day_category = "Public_Holiday_Break"
        elif is_tuesday_45k:
            day_category = "Tuesday_45K"
        elif is_tuesday:
            day_category = "Tuesday_Pre_Promo"
        elif is_weekend and not is_makeup_workday:
            day_category = "Weekend"
        elif is_summer_break:
            day_category = "Summer_Weekday"
        else:
            day_category = "Regular_Weekday"

        rows.append(
            {
                "date": d.isoformat(),
                "year": d.year,
                "quarter": (d.month - 1) // 3 + 1,
                "month": d.month,
                "iso_week": d.isocalendar().week,
                "day_of_week_num": iso_dow,
                "day_of_week_en": DOW_EN[iso_dow],
                "day_of_week_vn": DOW_VN[iso_dow],
                "is_weekend": is_weekend,
                "is_tuesday": is_tuesday,
                "is_tuesday_45k": is_tuesday_45k,
                "is_tet_holiday": is_tet_official,
                "is_tet_boxoffice_window": is_tet_boxoffice_window,
                "tet_day_label": tet_label,
                "is_public_holiday": is_public_holiday,
                "holiday_name": statutory_name,
                "is_holiday_break": is_holiday_break,
                "holiday_break_name": break_name,
                "is_makeup_workday": is_makeup_workday,
                "is_summer_break": is_summer_break,
                "commercial_event": commercial_event,
                "day_category": day_category,
                "created_at": CREATED_AT,
                "source_reference": SOURCE_REF,
            }
        )
    return rows


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = build_calendar()
    fieldnames = list(rows[0].keys())
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Thống kê kiểm chứng
    total_days = len(rows)
    cnt_2024 = sum(1 for r in rows if r["year"] == 2024)
    cnt_2025 = sum(1 for r in rows if r["year"] == 2025)
    cnt_tue = sum(1 for r in rows if r["is_tuesday"] == 1)
    cnt_tue_45k = sum(1 for r in rows if r["is_tuesday_45k"] == 1)
    cnt_tet = sum(1 for r in rows if r["is_tet_holiday"] == 1)
    cnt_pub = sum(1 for r in rows if r["is_public_holiday"] == 1)
    cnt_brk = sum(1 for r in rows if r["is_holiday_break"] == 1)
    cnt_sum = sum(1 for r in rows if r["is_summer_break"] == 1)

    meta_md = f"""# Metadata Dữ liệu Lịch Việt Nam 2024–2025 (`calendar_vn_2024_2025.csv`)

- **Tệp dữ liệu:** `data/external/calendar_vn_2024_2025.csv`
- **Mã nguồn sinh dữ liệu:** `src/02_build_external_calendar.py`
- **Ngày khởi tạo:** `{CREATED_AT}`
- **Phạm vi thời gian:** `2024-01-01` đến `2025-12-31` (**{total_days} ngày** = {cnt_2024} ngày năm 2024 + {cnt_2025} ngày năm 2025)

## Nguồn pháp lý & đối chiếu
1. **Bộ luật Lao động 2019** (Điều 112 quy định các ngày nghỉ lễ, tết hưởng nguyên lương).
2. **Thông báo số 5015/TB-LĐTBXH** (ngày 22/11/2023) và **Thông báo số 1570/TB-BLĐTBXH** (ngày 12/04/2024) của Bộ Lao động – Thương binh và Xã hội về lịch nghỉ Tết Nguyên Đán Giáp Thìn (08/02/2024–14/02/2024, Mùng 1 = 10/02/2024), Giỗ Tổ Hùng Vương (18/04/2024), kỳ nghỉ 5 ngày dịp 30/4–1/5 (27/04/2024–01/05/2024, làm bù Thứ Bảy 04/05/2024) và Quốc khánh 2/9 (31/08/2024–03/09/2024).
3. **Thông báo số 6150/TB-BLĐTBXH** (ngày 03/12/2024) của Bộ Lao động – Thương binh và Xã hội về lịch nghỉ Tết Nguyên Đán Ất Tỵ (25/01/2025–02/02/2025, Mùng 1 = 29/01/2025), Giỗ Tổ Hùng Vương (05/04/2025–07/04/2025, chính lễ 07/04/2025), kỳ nghỉ 5 ngày dịp 30/4–1/5 (30/04/2025–04/05/2025, làm bù Thứ Bảy 26/04/2025) và Quốc khánh 2/9 (30/08/2025–02/09/2025).
4. **Mùa nghỉ hè học sinh:** Tháng 6, 7, 8 hằng năm (`01/06`–`31/08`) theo khung kế hoạch năm học phổ thông của Bộ Giáo dục & Đào tạo.
5. **Chính sách Galaxy Cinema:** Cờ `is_tuesday_45k = 1` cho tất cả các ngày Thứ Ba kể từ ngày `2024-06-04` trở đi.

## Thống kê kiểm chứng
| Chỉ tiêu | Giá trị |
|---|---|
| Tổng số ngày (`2024-01-01` .. `2025-12-31`) | {total_days} |
| Tổng số ngày Thứ Ba (`is_tuesday = 1`) | {cnt_tue} |
| Số ngày Thứ Ba áp dụng giá 45K (`is_tuesday_45k = 1`, từ `2024-06-04`) | {cnt_tue_45k} |
| Số ngày nghỉ Tết Nguyên Đán chính thức (`is_tet_holiday = 1`) | {cnt_tet} |
| Số ngày lễ theo luật định (`is_public_holiday = 1`) | {cnt_pub} |
| Số ngày thuộc kỳ nghỉ lễ liên tục (`is_holiday_break = 1`) | {cnt_brk} |
| Số ngày mùa hè tháng 6–8 (`is_summer_break = 1`) | {cnt_sum} |
"""
    OUT_META.write_text(meta_md, encoding="utf-8")
    print(f"[OK] Wrote {OUT_CSV} ({total_days} rows)")
    print(
        f"Summary: 2024={cnt_2024}, 2025={cnt_2025}, Tuesdays={cnt_tue}, "
        f"Tue45k={cnt_tue_45k}, TetOfficial={cnt_tet}, PublicHoliday={cnt_pub}, "
        f"HolidayBreak={cnt_brk}, Summer={cnt_sum}"
    )


if __name__ == "__main__":
    main()
