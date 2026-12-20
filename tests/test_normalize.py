from datetime import date

from ledgerai.normalize import norm_key, parse_date, parse_number, strip_diacritics


def test_parse_number_vietnamese_formats():
    assert parse_number("1.234.567") == 1_234_567
    assert parse_number("560,000") == 560_000
    assert parse_number("12,4") == 12.4
    assert parse_number("2tr5") == 2_500_000
    assert parse_number("25k") == 25_000
    assert parse_number("(123)") == -123
    assert parse_number(42) == 42.0


def test_parse_number_rejects_non_numbers():
    assert parse_number("") is None
    assert parse_number("abc") is None
    assert parse_number(None) is None
    assert parse_number(True) is None


def test_parse_date_formats():
    assert parse_date("1/6/2025") == date(2025, 6, 1)
    assert parse_date("2025-06-01") == date(2025, 6, 1)
    assert parse_date("1 thg 6 2025") == date(2025, 6, 1)
    assert parse_date("2025-06-01 00:00:00") == date(2025, 6, 1)
    assert parse_date("") is None
    assert parse_date("khong phai ngay") is None


def test_norm_key_and_diacritics():
    assert strip_diacritics("Tiếng Việt") == "Tieng Viet"
    assert norm_key("Đơn Hàng 2026") == "don hang 2026"
    assert norm_key("  MÃ--KHÁCH   ") == "ma khach"
