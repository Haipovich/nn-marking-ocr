"""Тесты пайплайна инференса с моком OCREngine (без скачивания весов)."""

from __future__ import annotations

import json

import numpy as np

from marking_ocr.models.base import ImageArray, OCRBox
from marking_ocr.pipeline.inference import (
    output_to_csv_bytes,
    output_to_json_bytes,
    recognize_image,
)


class _StubEngine:
    name = "StubOCR"

    def recognize(self, img_bgr: ImageArray) -> list[OCRBox]:
        # Имитируем, что текст читается только при вертикальном повороте (h > w).
        h, w = img_bgr.shape[:2]
        if h > w:
            return [
                OCRBox([(10, 10), (100, 10), (100, 30), (10, 30)], "В303529", 0.92),
                OCRBox([(10, 40), (100, 40), (100, 60), (10, 60)], "19120-1002", 0.89),
            ]
        return []


def test_recognize_image_multi_angle_and_exports() -> None:
    img = np.full((120, 200, 3), 80, dtype=np.uint8)
    out = recognize_image(img, _StubEngine(), multi_angle=True, preprocess=True)
    assert out.result.angle == 90
    assert out.parsed.heat_no == "В303529"
    assert out.parsed.sheet_no == "191201002"
    assert out.overlay_image_bgr.shape == out.rotated_image_bgr.shape

    js = json.loads(output_to_json_bytes(out, filename="sample.jpg").decode("utf-8"))
    assert js["fields"]["heat_no"] == "В303529"

    csv_bytes = output_to_csv_bytes(out, filename="sample.jpg")
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
