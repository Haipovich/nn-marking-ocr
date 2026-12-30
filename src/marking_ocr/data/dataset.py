"""Индексация изображений, парсинг эталонов из имён файлов и стратифицированный split."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

FILENAME_RE = re.compile(
    r"Труба №(?P<pipe>\d+)\s+Плавка №(?:(?P<year>\d{4})-)?(?P<heat>[^\s]+)\s+"
    r"Лист №(?P<sheet>[^.]+)",
    re.IGNORECASE,
)


def _infer_supplier(prefix: str) -> str:
    upper = prefix.upper()
    if upper in ("В", "B"):
        return "ММК"
    if upper in ("Z", "V"):
        return "Уральская Сталь"
    return "Не определён"


def _extract_prefix(heat_no: str) -> str:
    match = re.match(r"^([^\d]+)", heat_no)
    if match:
        return match.group(1).upper()
    return "DIGITS"


@dataclass(frozen=True)
class MarkingSample:
    """Описание одного снимка маркировки с эталонными полями из имени файла."""

    path: Path
    filename: str
    pipe_no: str
    year: str
    heat_no: str
    sheet_no: str
    prefix: str
    supplier: str


def parse_filename_ground_truth(path: Path) -> MarkingSample:
    """Извлекает эталонные значения номера плавки и номера листа из имени файла."""
    match = FILENAME_RE.search(path.name)
    if not match:
        raise ValueError(f"Имя файла не соответствует шаблону разметки: {path.name}")
    heat_no = match.group("heat").strip()
    sheet_no = match.group("sheet").strip()
    prefix = _extract_prefix(heat_no)
    return MarkingSample(
        path=path,
        filename=path.name,
        pipe_no=match.group("pipe").strip(),
        year=(match.group("year") or "").strip(),
        heat_no=heat_no,
        sheet_no=sheet_no,
        prefix=prefix,
        supplier=_infer_supplier(prefix),
    )


def load_dataset_index(raw_dir: Path) -> list[MarkingSample]:
    """Сканирует каталог изображений и возвращает отсортированный индекс с разметкой."""
    samples: list[MarkingSample] = []
    for path in sorted(raw_dir.glob("*.jpg")):
        if not path.is_file():
            continue
        samples.append(parse_filename_ground_truth(path))
    return samples


def stratified_split(
    samples: list[MarkingSample],
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> tuple[list[MarkingSample], list[MarkingSample], list[MarkingSample]]:
    """Делит выборку на (train, val, test) со стратификацией по префиксу плавки."""
    groups: dict[str, list[MarkingSample]] = defaultdict(list)
    for sample in samples:
        groups[sample.prefix].append(sample)

    rng = random.Random(seed)
    train: list[MarkingSample] = []
    val: list[MarkingSample] = []
    test: list[MarkingSample] = []

    for prefix in sorted(groups.keys()):
        bucket = list(groups[prefix])
        rng.shuffle(bucket)
        n = len(bucket)
        n_test = max(1, round(n * test_ratio)) if n >= 3 else 0
        n_val = max(1, round(n * val_ratio)) if n - n_test >= 2 else 0
        test.extend(bucket[:n_test])
        val.extend(bucket[n_test : n_test + n_val])
        train.extend(bucket[n_test + n_val :])

    return train, val, test


def stratified_subsample(
    samples: list[MarkingSample],
    n_total: int,
    seed: int = 42,
) -> list[MarkingSample]:
    """Формирует сбалансированную стратифицированную подвыборку размером ~n_total."""
    if len(samples) <= n_total:
        return list(samples)
    groups: dict[str, list[MarkingSample]] = defaultdict(list)
    for sample in samples:
        groups[sample.prefix].append(sample)

    rng = random.Random(seed)
    total = len(samples)
    chosen: list[MarkingSample] = []
    for prefix in sorted(groups.keys()):
        bucket = list(groups[prefix])
        rng.shuffle(bucket)
        take = max(1, round(n_total * len(bucket) / total))
        chosen.extend(bucket[:take])
    return chosen[:n_total]
