from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

ImageArray = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class OCRBox:
    bbox: list[tuple[float, float]]
    text: str
    confidence: float


@dataclass(frozen=True)
class OCRResult:
    boxes: list[OCRBox]
    raw_text: str
    angle: int
    variant: str
    elapsed_sec: float


class OCREngine(Protocol):
    name: str

    def recognize(self, img_bgr: ImageArray) -> list[OCRBox]: ...
