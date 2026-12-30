"""Тесты парсинга эталонной разметки из имён файлов и стратификации."""

from __future__ import annotations

from pathlib import Path

import pytest

from marking_ocr.data.dataset import (
    MarkingSample,
    load_dataset_index,
    parse_filename_ground_truth,
    stratified_split,
    stratified_subsample,
)


def test_parse_filename_mmk_and_us() -> None:
    s1 = parse_filename_ground_truth(Path("Труба №18985 Плавка №2023-В303529 Лист №191201002.jpg"))
    assert s1.pipe_no == "18985"
    assert s1.year == "2023"
    assert s1.heat_no == "В303529"
    assert s1.sheet_no == "191201002"
    assert s1.prefix == "В"
    assert s1.supplier == "ММК"

    s2 = parse_filename_ground_truth(Path("Труба №64308 Плавка №2023-Z33527 Лист №7.jpg"))
    assert s2.prefix == "Z"
    assert s2.supplier == "Уральская Сталь"
    assert s2.sheet_no == "7"


def test_parse_filename_invalid_raises() -> None:
    with pytest.raises(ValueError, match="не соответствует шаблону"):
        parse_filename_ground_truth(Path("random_photo.jpg"))


def test_stratified_split_and_subsample() -> None:
    samples = [
        MarkingSample(Path(f"{i}.jpg"), f"{i}.jpg", str(i), "2023", f"В{i:05d}", "1", "В", "ММК")
        for i in range(20)
    ] + [
        MarkingSample(
            Path(f"z{i}.jpg"), f"z{i}.jpg", str(i), "2023", f"Z{i:05d}", "1", "Z", "Уральская Сталь"
        )
        for i in range(10)
    ]
    tr, va, te = stratified_split(samples, val_ratio=0.1, test_ratio=0.2, seed=42)
    assert len(tr) + len(va) + len(te) == 30
    assert {s.prefix for s in te} == {"В", "Z"}

    sub = stratified_subsample(te, n_total=4, seed=42)
    assert len(sub) == 4


def test_load_dataset_index(tmp_path: Path) -> None:
    (tmp_path / "Труба №1 Плавка №2023-V12345 Лист №2.jpg").write_bytes(b"jpg")
    idx = load_dataset_index(tmp_path)
    assert len(idx) == 1
    assert idx[0].prefix == "V"
