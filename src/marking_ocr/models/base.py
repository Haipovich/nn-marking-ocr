"""Базовые структуры данных и протокол для взаимозаменяемых OCR-движков."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

ImageArray = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class OCRBox:
    """Один распознанный текстовый фрагмент с координатами рамки."""

    bbox: list[tuple[float, float]]
    text: str
    confidence: float


@dataclass(frozen=True)
class OCRResult:
    """Результат запуска OCR-движка на одном варианте изображения."""

    boxes: list[OCRBox]
    raw_text: str
    angle: int
    variant: str
    elapsed_sec: float


class OCREngine(Protocol):
    """Единый интерфейс для RapidOCR, EasyOCR и тестовых заглушек."""

    name: str

    def recognize(self, img_bgr: ImageArray) -> list[OCRBox]:
        """Возвращает список распознанных областей текста на изображении."""
        ...
