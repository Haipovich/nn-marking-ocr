"""Обёртка над RapidOCR (локальные ONNX-модели PP-OCRv6_det_small / PP-OCRv6_rec_small)."""

from __future__ import annotations

from typing import Any

from rapidocr import RapidOCR

from marking_ocr.models.base import ImageArray, OCRBox


class RapidOCREngine:
    """Быстрый офлайн CPU-движок на встроенных ONNX-моделях RapidOCR."""

    name = "RapidOCR (PP-OCRv6)"

    def __init__(
        self,
        text_score: float = 0.25,
        box_thresh: float = 0.20,
        det_thresh: float = 0.15,
    ) -> None:
        self._text_score = text_score
        self._ocr: Any = RapidOCR(
            params={
                "Det.box_thresh": box_thresh,
                "Det.thresh": det_thresh,
                "Global.text_score": text_score,
            }
        )

    def recognize(self, img_bgr: ImageArray) -> list[OCRBox]:
        output: Any = self._ocr(img_bgr)
        if output is None:
            return []

        boxes_raw = getattr(output, "boxes", None)
        txts = getattr(output, "txts", None)
        scores = getattr(output, "scores", None)

        if boxes_raw is not None and txts is not None and scores is not None:
            boxes: list[OCRBox] = []
            for pts_raw, text, conf in zip(boxes_raw, txts, scores, strict=False):
                score_val = float(conf)
                if score_val < self._text_score:
                    continue
                bbox = [(float(p[0]), float(p[1])) for p in pts_raw]
                boxes.append(OCRBox(bbox=bbox, text=str(text).strip(), confidence=score_val))
            return boxes

        # Совместимость с кортежным форматом более ранних версий RapidOCR.
        if isinstance(output, tuple) and output[0]:
            boxes = []
            for pts_raw, text, conf in output[0]:
                score_val = float(conf)
                if score_val < self._text_score:
                    continue
                bbox = [(float(p[0]), float(p[1])) for p in pts_raw]
                boxes.append(OCRBox(bbox=bbox, text=str(text).strip(), confidence=score_val))
            return boxes
        return []
