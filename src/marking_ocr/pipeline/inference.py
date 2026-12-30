"""Пайплайн инференса, визуализации bounding boxes и экспорта результатов."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import pandas as pd

from marking_ocr.config import PreprocessConfig
from marking_ocr.data.preprocess import ImageArray, prepare_variants, rotate_image
from marking_ocr.models.base import OCRBox, OCREngine, OCRResult
from marking_ocr.models.parser import ParsedMarking, parse_marking_fields


@dataclass(frozen=True)
class RecognitionOutput:
    """Полный результат обработки одного изображения."""

    result: OCRResult
    parsed: ParsedMarking
    rotated_image_bgr: ImageArray
    overlay_image_bgr: ImageArray


def _score_candidate(parsed: ParsedMarking) -> float:
    """Эвристика выбора лучшего угла/варианта предобработки без знания ground truth."""
    score = 0.0
    if parsed.heat_no:
        score += 3.0
    if parsed.sheet_no:
        score += 2.5
    if parsed.supplier != "Не определён":
        score += 0.5
    if parsed.steel_grade:
        score += 0.3
    if parsed.dimensions:
        score += 0.3
    score += parsed.mean_confidence * min(parsed.boxes_used, 8) * 0.1
    return score


def draw_ocr_overlay(img_bgr: ImageArray, boxes: list[OCRBox]) -> ImageArray:
    """Рисует рамки распознанного текста и короткие подписи confidence на изображении."""
    canvas = img_bgr.copy()
    for box in boxes:
        pts = np.array(box.bbox, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=True, color=(0, 220, 0), thickness=2)
        if box.bbox:
            x0, y0 = int(box.bbox[0][0]), max(18, int(box.bbox[0][1]) - 6)
            label = f"{box.confidence:.2f}"
            cv2.putText(
                canvas,
                label,
                (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return np.asarray(canvas, dtype=np.uint8)


def recognize_image(
    img_bgr: ImageArray,
    engine: OCREngine,
    multi_angle: bool = True,
    preprocess: bool = True,
    cfg: PreprocessConfig | None = None,
    angles_override: tuple[int, ...] | None = None,
    single_variant: bool = False,
) -> RecognitionOutput:
    """Запускает OCR с опциональным перебором углов поворота и предобработкой."""
    p_cfg = cfg or PreprocessConfig()
    start = time.perf_counter()

    angles = (
        angles_override
        if angles_override is not None
        else (p_cfg.candidate_angles if multi_angle else (0,))
    )
    if preprocess:
        all_variants = prepare_variants(img_bgr, p_cfg)
        variants: list[tuple[str, ImageArray]] = (
            [all_variants[-1]] if single_variant else all_variants
        )
    else:
        variants = [("raw", img_bgr)]

    best_score = -1.0
    best_boxes: list[OCRBox] = []
    best_parsed: ParsedMarking | None = None
    best_angle = 0
    best_variant = variants[0][0]
    best_img = variants[0][1]

    for variant_name, variant_img in variants:
        for angle in angles:
            rotated = rotate_image(variant_img, angle)
            boxes = engine.recognize(rotated)
            parsed = parse_marking_fields(boxes)
            score = _score_candidate(parsed)
            if score > best_score:
                best_score = score
                best_boxes = boxes
                best_parsed = parsed
                best_angle = angle
                best_variant = variant_name
                best_img = rotated
            # Ранний выход: нашли и плавку, и лист с хорошей уверенностью.
            if parsed.heat_no and parsed.sheet_no and parsed.mean_confidence >= 0.65:
                break
        if (
            best_parsed is not None
            and best_parsed.heat_no
            and best_parsed.sheet_no
            and best_parsed.mean_confidence >= 0.65
        ):
            break

    elapsed = time.perf_counter() - start
    final_parsed = best_parsed or parse_marking_fields([])
    raw_text = "\n".join(f"{b.text} ({b.confidence:.2f})" for b in best_boxes)
    ocr_result = OCRResult(
        boxes=best_boxes,
        raw_text=raw_text,
        angle=best_angle,
        variant=best_variant,
        elapsed_sec=round(elapsed, 3),
    )
    overlay = draw_ocr_overlay(best_img, best_boxes)
    return RecognitionOutput(
        result=ocr_result,
        parsed=final_parsed,
        rotated_image_bgr=best_img,
        overlay_image_bgr=overlay,
    )


def output_to_json_bytes(output: RecognitionOutput, filename: str = "") -> bytes:
    """Сериализует результат распознавания в JSON."""
    payload: dict[str, Any] = {
        "filename": filename,
        "angle": output.result.angle,
        "variant": output.result.variant,
        "elapsed_sec": output.result.elapsed_sec,
        "fields": output.parsed.to_dict(),
        "raw_boxes": [
            {"text": b.text, "confidence": round(b.confidence, 4)} for b in output.result.boxes
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def output_to_csv_bytes(output: RecognitionOutput, filename: str = "") -> bytes:
    """Сериализует извлечённые реквизиты в UTF-8 BOM CSV."""
    row: dict[str, str | float | int] = {
        "filename": filename,
        "angle": output.result.angle,
        "variant": output.result.variant,
        "elapsed_sec": output.result.elapsed_sec,
        **output.parsed.to_dict(),
    }
    raw_csv: str = pd.DataFrame([row]).to_csv(index=False, sep=";")
    return raw_csv.encode("utf-8-sig")
