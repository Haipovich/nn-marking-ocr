"""Обёртка над EasyOCR (детектор CRAFT + распознаватель CRNN на PyTorch)."""

from __future__ import annotations

from typing import Any

import easyocr
import torch

from marking_ocr.models.base import ImageArray, OCRBox


class EasyOCREngine:
    """Нейросетевой OCR-движок EasyOCR для сравнения с RapidOCR."""

    name = "EasyOCR (CRAFT+CRNN)"

    def __init__(self, langs: list[str] | None = None, gpu: bool | None = None) -> None:
        use_gpu = bool(torch.cuda.is_available()) if gpu is None else gpu
        self._reader: Any = easyocr.Reader(langs or ["ru", "en"], gpu=use_gpu, verbose=False)

    def recognize(self, img_bgr: ImageArray) -> list[OCRBox]:
        raw_result = self._reader.readtext(img_bgr)
        boxes: list[OCRBox] = []
        for pts_raw, text, conf in raw_result:
            bbox = [(float(p[0]), float(p[1])) for p in pts_raw]
            boxes.append(OCRBox(bbox=bbox, text=str(text).strip(), confidence=float(conf)))
        return boxes
