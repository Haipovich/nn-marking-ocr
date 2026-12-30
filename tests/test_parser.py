"""Тесты нормализации омоглифов и парсера реквизитов маркировки."""

from __future__ import annotations

from marking_ocr.models.base import OCRBox
from marking_ocr.models.parser import (
    canonicalize_heat,
    canonicalize_sheet,
    is_camera_stamp,
    parse_marking_fields,
)


def _box(text: str, conf: float = 0.9) -> OCRBox:
    return OCRBox(bbox=[(0, 0), (10, 0), (10, 10), (0, 10)], text=text, confidence=conf)


def test_camera_stamp_detection() -> None:
    assert is_camera_stamp("ГД42") is True
    assert is_camera_stamp("22:16:04") is True
    assert is_camera_stamp("5:41:03") is True
    assert is_camera_stamp("B303529") is False


def test_canonicalization_homoglyphs_and_dash() -> None:
    assert canonicalize_heat("2023-B3O3529") == "В303529"
    assert canonicalize_heat("V30595") == "V30595"
    assert canonicalize_sheet("19120-1002") == "191201002"
    assert canonicalize_sheet("191201O02") == "191201002"


def test_parse_mmk_marking() -> None:
    boxes = [
        _box("ГД42", 0.99),
        _box("22:16:04", 0.99),
        _box("ММК 10Г2ФБЮ", 0.91),
        _box("2023 B303529 100", 0.88),
        _box("19120-1002", 0.87),
        _box("12,0x3134x12030", 0.86),
    ]
    parsed = parse_marking_fields(boxes)
    assert parsed.supplier == "ММК"
    assert parsed.heat_no == "В303529"
    assert parsed.sheet_no == "191201002"
    assert parsed.steel_grade == "10Г2ФБЮ"
    assert parsed.dimensions == "12,0x3134x12030"
    assert parsed.boxes_used == 4


def test_parse_uralskaya_stal_marking() -> None:
    boxes = [_box("2023 Z33527", 0.84), _box("3402", 0.81), _box("7", 0.79)]
    parsed = parse_marking_fields(boxes)
    assert parsed.supplier == "Уральская Сталь"
    assert parsed.heat_no == "Z33527"
    assert parsed.sheet_no == "7"


def test_parse_empty_boxes() -> None:
    parsed = parse_marking_fields([_box("ГД42")])
    assert parsed.supplier == "Не определён"
    assert parsed.heat_no == ""
    assert parsed.boxes_used == 0


def test_parse_noisy_rapidocr_mmk_output() -> None:
    boxes = [
        _box("MMK K60 D", 0.90),
        _box("2023-8305222200", 0.85),
        _box("19160-1002", 0.91),
        _box("16.00*3122*12020", 0.88),
    ]
    parsed = parse_marking_fields(boxes)
    assert parsed.supplier == "ММК"
    assert parsed.heat_no == "В305222"
    assert parsed.sheet_no == "191601002"
    assert parsed.dimensions == "16.00x3122x12020"


def test_parse_noisy_us_output_with_digit_z() -> None:
    boxes = [
        _box("2023-233527", 0.78),
        _box("7", 0.75),
    ]
    parsed = parse_marking_fields(boxes)
    assert parsed.supplier == "Уральская Сталь"
    assert parsed.heat_no == "Z33527"
    assert parsed.sheet_no == "7"
