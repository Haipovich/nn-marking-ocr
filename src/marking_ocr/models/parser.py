"""Нормализация омоглифов и предметный парсер реквизитов маркировки листов."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from marking_ocr.models.base import OCRBox

CAMERA_STAMP_RE = re.compile(r"^\s*(?:ГД|GD|TA)\s*\d{2}\s*$|^\s*\d{1,2}:\d{2}:\d{2}\s*$", re.I)

# Замена визуально совпадающих букв и цифр для цифровых сегментов.
DIGIT_FIX_MAP = str.maketrans(
    {
        "O": "0",
        "О": "0",
        "o": "0",
        "о": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "l": "1",
        "|": "1",
        "І": "1",
        "Z": "2",
        "S": "5",
        "З": "3",
        "з": "3",
        "Б": "6",
        "G": "6",
        "T": "7",
        "B": "8",
        "В": "8",
        "g": "9",
    }
)

LAT_TO_CYR_PREFIX = {"B": "В", "b": "В", "C": "С", "K": "К", "M": "М", "H": "Н"}

HEAT_MMK_YEAR_RE = re.compile(r"(?:20\d{2}|02\d)\s*[-–—_/ ]\s*[ВB8]\s*([0-9OОoоIlІ|Зз]{6})")
HEAT_US_YEAR_RE = re.compile(
    r"(?:20\d{2}|02\d)\s*[-–—_/ ]\s*([ZVvz2])\s*([0-9OОoоIlІ|Зз]{5})(?!\d)"
)
HEAT_WITH_YEAR_RE = re.compile(
    r"(?:20\d{2})?[-_/ ]*([ВBBZVvz])[ ]*([0-9OОoоIlІ|ЗзSB]{4,7})(?!\d)",
)
HEAT_MMK_RE = re.compile(r"\b([ВB])[ ]*([0-9OОoоIlІ|Зз]{5,6})\b")
HEAT_US_RE = re.compile(r"\b([ZVvz])[ ]*([0-9OОoоIlІ|Зз]{4,6})\b")

# Номер листа ММК: 19120-1002 или 191201002 (8-9 цифр).
SHEET_MMK_DASH_RE = re.compile(r"\b(\d{4,5})\s*[-–—]\s*(\d{3,4})\b")
SHEET_MMK_SOLID_RE = re.compile(r"\b(1[89]\d{6,7}|2\d{7})\b")

# Габариты листа вида 12,0x3134x12030 (также * и + как искажённый символ умножения).
DIMENSIONS_RE = re.compile(r"(\d{1,2}[.,]?\d{0,2})\s*[xхXХ*×+]\s*(\d{3,4})\s*[xхXХ*×+]\s*(\d{4,5})")
# Марка стали / класс прочности.
STEEL_GRADE_RE = re.compile(r"\b(10Г2ФБЮ|09Г2С|17Г1С|К\d{2}(?:-\d)?|K\d{2}(?:-\d)?)\b")


def is_camera_stamp(text: str) -> bool:
    """Определяет штамп видеокамеры (ГД42 или время HH:MM:SS)."""
    return bool(CAMERA_STAMP_RE.match(text.strip()))


def normalize_digits(text: str) -> str:
    """Приводит омоглифы внутри цифрового фрагмента к арабским цифрам."""
    return text.translate(DIGIT_FIX_MAP)


def canonicalize_heat(heat: str) -> str:
    """Приводит номер плавки к единому виду для сравнения (префикс В/Z/V + цифры)."""
    cleaned = re.sub(r"[\s\-_/]+", "", heat.strip().upper())
    cleaned = re.sub(r"^20\d{2}", "", cleaned)
    if not cleaned:
        return ""
    first = cleaned[0]
    rest = normalize_digits(cleaned[1:])
    if first in ("B", "В"):
        prefix = "В"
    elif first in ("Z", "V"):
        prefix = first
    elif first == "8":
        # Иногда B/В распознаётся как 8 в начале плавки ММК.
        prefix = "В"
    else:
        return cleaned
    digits = re.sub(r"\D", "", rest)
    return f"{prefix}{digits}" if digits else ""


def canonicalize_sheet(sheet: str) -> str:
    """Убирает дефисы и пробелы из номера листа (19120-1002 -> 191201002)."""
    cleaned = normalize_digits(sheet.strip())
    return re.sub(r"\D", "", cleaned)


@dataclass(frozen=True)
class ParsedMarking:
    """Структурированные реквизиты, извлечённые из OCR-вывода."""

    supplier: str
    heat_no: str
    sheet_no: str
    steel_grade: str
    dimensions: str
    mean_confidence: float
    boxes_used: int

    def to_dict(self) -> dict[str, str | float | int]:
        return asdict(self)


def _extract_heat(joined_text: str) -> tuple[str, str]:
    """Ищет номер плавки и соответствующего поставщика."""
    # Реальный OCR-паттерн ММК с годом (где В может читаться как 8, партия может склеиться справа).
    for match in HEAT_MMK_YEAR_RE.finditer(joined_text):
        digits = re.sub(r"\D", "", normalize_digits(match.group(1)))
        if len(digits) == 6:
            return f"В{digits}", "ММК"

    # Реальный OCR-паттерн Уральской Стали с годом (Z после дефиса иногда читается как 2).
    for match in HEAT_US_YEAR_RE.finditer(joined_text):
        raw_pref = match.group(1).upper()
        prefix = "Z" if raw_pref == "2" else raw_pref
        digits = re.sub(r"\D", "", normalize_digits(match.group(2)))
        if len(digits) == 5:
            return f"{prefix}{digits}", "Уральская Сталь"

    for match in HEAT_MMK_RE.finditer(joined_text):
        digits = re.sub(r"\D", "", normalize_digits(match.group(2)))
        if 5 <= len(digits) <= 6:
            return f"В{digits}", "ММК"

    for match in HEAT_US_RE.finditer(joined_text):
        prefix = match.group(1).upper()
        digits = re.sub(r"\D", "", normalize_digits(match.group(2)))
        if 4 <= len(digits) <= 6:
            return f"{prefix}{digits}", "Уральская Сталь"

    for match in HEAT_WITH_YEAR_RE.finditer(joined_text):
        raw_pref = match.group(1).upper()
        pref = LAT_TO_CYR_PREFIX.get(raw_pref, raw_pref)
        digits = re.sub(r"\D", "", normalize_digits(match.group(2)))
        if pref == "В" and 5 <= len(digits) <= 6:
            return f"В{digits}", "ММК"
        if pref in ("Z", "V") and 4 <= len(digits) <= 6:
            return f"{pref}{digits}", "Уральская Сталь"

    return "", "Не определён"


def _extract_sheet(texts: list[str], joined_text: str, supplier: str, heat_no: str) -> str:
    """Извлекает номер листа с учётом формата поставщика."""
    norm_joined = normalize_digits(joined_text) if "ММК" in supplier else joined_text

    # Формат ММК: раскат-лист (19120-1002) или слитные 8-9 цифр.
    dash_match = SHEET_MMK_DASH_RE.search(norm_joined)
    if dash_match:
        return f"{dash_match.group(1)}{dash_match.group(2)}"

    solid_match = SHEET_MMK_SOLID_RE.search(norm_joined)
    if solid_match:
        return solid_match.group(1)

    if supplier == "Уральская Сталь":
        # Ищем 1-3-значное число рядом со строкой плавки/партии.
        heat_digits = re.sub(r"\D", "", heat_no)
        candidates: list[str] = []
        for t in texts:
            clean = t.strip()
            if heat_digits and heat_digits in re.sub(r"\D", "", normalize_digits(clean)):
                continue
            if re.fullmatch(r"\d{1,3}", clean):
                candidates.append(clean)
        if candidates:
            return candidates[-1]

    # Общий fallback: короткий номер или составной номер, отличный от года и плавки.
    heat_digits = re.sub(r"\D", "", heat_no)
    for t in texts:
        m = re.fullmatch(r"(\d{4,5})\s*[-–—]\s*(\d{1,4})", t.strip())
        if m:
            return f"{m.group(1)}{m.group(2)}"
        d = re.sub(r"\D", "", t)
        if d and d not in (heat_digits, "2022", "2023", "2024") and 7 <= len(d) <= 10:
            return d
    return ""


def parse_marking_fields(boxes: list[OCRBox]) -> ParsedMarking:
    """Разбирает список OCRBox в структурированные реквизиты прокатного листа."""
    filtered = [b for b in boxes if b.text.strip() and not is_camera_stamp(b.text)]
    if not filtered:
        return ParsedMarking(
            supplier="Не определён",
            heat_no="",
            sheet_no="",
            steel_grade="",
            dimensions="",
            mean_confidence=0.0,
            boxes_used=0,
        )

    texts = [b.text.strip() for b in filtered]
    joined = " ".join(texts)

    heat_no, supplier = _extract_heat(joined)
    if supplier == "Не определён" and re.search(r"\b(MMK|ММК)\b", joined, re.I):
        supplier = "ММК"

    sheet_no = _extract_sheet(texts, joined, supplier, heat_no)

    grade_match = STEEL_GRADE_RE.search(joined.upper())
    steel_grade = grade_match.group(1) if grade_match else ""

    dim_match = DIMENSIONS_RE.search(joined)
    dimensions = (
        f"{dim_match.group(1)}x{dim_match.group(2)}x{dim_match.group(3)}" if dim_match else ""
    )

    mean_conf = sum(b.confidence for b in filtered) / len(filtered)
    return ParsedMarking(
        supplier=supplier,
        heat_no=heat_no,
        sheet_no=sheet_no,
        steel_grade=steel_grade,
        dimensions=dimensions,
        mean_confidence=round(mean_conf, 4),
        boxes_used=len(filtered),
    )
