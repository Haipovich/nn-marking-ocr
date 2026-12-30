"""CLI оценки и сравнения OCR-конфигураций на отложенной тестовой выборке."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from marking_ocr.config import ProjectConfig
from marking_ocr.data.dataset import (
    MarkingSample,
    load_dataset_index,
    stratified_split,
    stratified_subsample,
)
from marking_ocr.models.base import ImageArray, OCREngine
from marking_ocr.models.metrics import EvalRecord, evaluate_predictions
from marking_ocr.pipeline.inference import recognize_image


def _read_image_unicode(path: Path) -> ImageArray:
    """Читает изображение с кириллическим путём на Windows."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"Не удалось прочитать изображение: {path}")
    return np.asarray(img, dtype=np.uint8)


def _get_versions() -> list[dict[str, str]]:
    pkgs = [
        ("Python", "runtime", platform.python_version()),
        ("Численные массивы", "numpy", ""),
        ("Таблицы", "pandas", ""),
        ("Компьютерное зрение", "opencv-python-headless", ""),
        ("Работа с фото", "pillow", ""),
        ("OCR (PP-OCRv4/v5 ONNX)", "rapidocr", ""),
        ("ONNX Runtime", "onnxruntime", ""),
        ("OCR (CRAFT + CRNN)", "easyocr", ""),
        ("PyTorch", "torch", ""),
        ("Конфигурация", "pydantic", ""),
        ("Веб-интерфейс", "streamlit", ""),
        ("Графики", "plotly", ""),
    ]
    rows: list[dict[str, str]] = []
    for comp, lib, fixed in pkgs:
        if fixed:
            ver = fixed
        else:
            try:
                ver = importlib.metadata.version(lib)
            except importlib.metadata.PackageNotFoundError:
                ver = "not-installed"
        rows.append({"component": comp, "library": lib, "version": ver})
    return rows


def _copy_demo_samples(test_samples: list[MarkingSample], samples_dir: Path) -> list[str]:
    """Сохраняет 12 репрезентативных тестовых фото (по 4 на каждую группу В/Z/V)."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    for existing in samples_dir.glob("*.jpg"):
        existing.unlink()

    saved: list[str] = []
    for prefix in ("В", "Z", "V"):
        bucket = [s for s in test_samples if s.prefix == prefix][:4]
        for sample in bucket:
            dst = samples_dir / sample.filename
            shutil.copy2(sample.path, dst)
            saved.append(sample.filename)
    return saved


def _eval_config(
    samples: list[MarkingSample],
    engine: OCREngine,
    label: str,
    multi_angle: bool,
    preprocess: bool,
    cfg: ProjectConfig,
    angles_override: tuple[int, ...] | None = None,
    single_variant: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[EvalRecord] = []
    raw_rows: list[dict[str, Any]] = []
    total = len(samples)
    print(f"  [{label}] Обработка {total} изображений...", flush=True)
    for idx, sample in enumerate(samples, start=1):
        img = _read_image_unicode(sample.path)
        out = recognize_image(
            img,
            engine,
            multi_angle=multi_angle,
            preprocess=preprocess,
            cfg=cfg.preprocess,
            angles_override=angles_override,
            single_variant=single_variant,
        )
        rec = EvalRecord(
            filename=sample.filename,
            prefix=sample.prefix,
            supplier=sample.supplier,
            gt_heat=sample.heat_no,
            gt_sheet=sample.sheet_no,
            pred_heat=out.parsed.heat_no,
            pred_sheet=out.parsed.sheet_no,
            angle=out.result.angle,
            variant=out.result.variant,
            confidence=out.parsed.mean_confidence,
            elapsed_sec=out.result.elapsed_sec,
        )
        records.append(rec)
        raw_rows.append(
            {
                "config": label,
                "filename": rec.filename,
                "prefix": rec.prefix,
                "supplier": rec.supplier,
                "gt_heat": rec.gt_heat,
                "gt_sheet": rec.gt_sheet,
                "pred_heat": rec.pred_heat,
                "pred_sheet": rec.pred_sheet,
                "angle": rec.angle,
                "variant": rec.variant,
                "confidence": rec.confidence,
                "elapsed_sec": rec.elapsed_sec,
            }
        )
        if idx % 15 == 0 or idx == total:
            print(f"    {idx}/{total}", flush=True)

    metrics = evaluate_predictions(records, cfg.thresholds)
    ov = metrics["overall"]
    print(
        f"    -> EM heat={ov['exact_match_heat'] * 100:.1f}%, "
        f"EM sheet={ov['exact_match_sheet'] * 100:.1f}%, "
        f"Pair EM={ov['pair_exact_match'] * 100:.1f}%, "
        f"CER={ov['cer_avg'] * 100:.1f}%, "
        f"t={ov['avg_sec_per_image']:.2f}s/img"
    )
    return raw_rows, metrics


def run_evaluation(
    config: ProjectConfig | None = None,
    rapid_n: int = 120,
    easy_n: int = 24,
) -> dict[str, Any]:
    """Полный бенчмарк OCR-движков и предобработки на отложенном тесте."""
    cfg = config or ProjectConfig()
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Индексация датасета и стратифицированное разбиение...")
    samples = load_dataset_index(cfg.raw_data_dir)
    train_s, val_s, test_s = stratified_split(
        samples, val_ratio=cfg.val_ratio, test_ratio=cfg.test_ratio, seed=cfg.random_seed
    )
    print(f"  Всего={len(samples)} | Train={len(train_s)} | Val={len(val_s)} | Test={len(test_s)}")

    sample_files = _copy_demo_samples(test_s, cfg.samples_dir)
    rapid_subset = stratified_subsample(test_s, n_total=rapid_n, seed=cfg.random_seed)
    easy_subset = stratified_subsample(test_s, n_total=easy_n, seed=cfg.random_seed)

    print("[2/4] Инициализация RapidOCR (PP-OCRv4 ONNX)...")
    from marking_ocr.models.rapid_engine import RapidOCREngine

    rapid_engine = RapidOCREngine(text_score=0.25, box_thresh=0.20, det_thresh=0.15)
    all_rows: list[dict[str, Any]] = []
    results_by_cfg: dict[str, Any] = {}

    rows_base, metrics_base = _eval_config(
        rapid_subset,
        rapid_engine,
        label="RapidOCR baseline (0°, raw)",
        multi_angle=False,
        preprocess=False,
        cfg=cfg,
    )
    all_rows.extend(rows_base)
    results_by_cfg["RapidOCR baseline (0°, raw)"] = metrics_base

    rows_enh, metrics_enh = _eval_config(
        rapid_subset,
        rapid_engine,
        label="RapidOCR enhanced (multi-angle + CLAHE/dot)",
        multi_angle=True,
        preprocess=True,
        cfg=cfg,
    )
    all_rows.extend(rows_enh)
    results_by_cfg["RapidOCR enhanced (multi-angle + CLAHE/dot)"] = metrics_enh

    print("[3/4] Инициализация EasyOCR (CRAFT + CRNN)...", flush=True)
    from marking_ocr.models.easy_engine import EasyOCREngine

    easy_engine = EasyOCREngine(langs=["ru", "en"], gpu=False)
    rows_easy, metrics_easy = _eval_config(
        easy_subset,
        easy_engine,
        label="EasyOCR enhanced (90°/270° + CLAHE/dot)",
        multi_angle=True,
        preprocess=True,
        cfg=cfg,
        angles_override=(90, 270),
        single_variant=True,
    )
    all_rows.extend(rows_easy)
    results_by_cfg["EasyOCR enhanced (90°/270° + CLAHE/dot)"] = metrics_easy

    pd.DataFrame(all_rows).to_parquet(cfg.eval_results_path, index=False)

    prefix_counts: dict[str, int] = {}
    for s in samples:
        prefix_counts[s.prefix] = prefix_counts.get(s.prefix, 0) + 1

    report: dict[str, Any] = {
        "project": (
            "Создание системы автоматического считывания маркировки продукции "
            "(буквенные и цифровые изображения)"
        ),
        "author": "Хисматов Егор, группа ИПО-3",
        "version": "v1.0",
        "dataset": {
            "total": len(samples),
            "train": len(train_s),
            "val": len(val_s),
            "test": len(test_s),
            "by_prefix": prefix_counts,
            "rapid_eval_n": len(rapid_subset),
            "easy_eval_n": len(easy_subset),
            "demo_samples": sample_files,
        },
        "thresholds": cfg.thresholds.model_dump(),
        "preprocess": cfg.preprocess.model_dump(),
        "hardware": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": platform.os.cpu_count() if hasattr(platform, "os") else None,
        },
        "versions": _get_versions(),
        "configs": results_by_cfg,
    }
    cfg.metrics_report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[4/4] Готово! Отчёт сохранён в {cfg.metrics_report_path}")
    return report


def main() -> None:
    """Точка входа CLI."""
    run_evaluation()


if __name__ == "__main__":
    main()
