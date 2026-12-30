"""Предобработка промышленных фотографий маркировки металла."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from marking_ocr.config import PreprocessConfig

ImageArray = npt.NDArray[np.uint8]


def mask_camera_overlay(
    img_bgr: ImageArray,
    height: int = 85,
    width: int = 190,
) -> ImageArray:
    """Закрашивает штамп камеры (ГД42 HH:MM:SS) в левом верхнем углу цветом фона."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    oh = min(height, h)
    ow = min(width, w)
    if oh <= 0 or ow <= 0:
        return np.asarray(out, dtype=np.uint8)
    sample_region = out[min(oh, h - 1) : min(oh + 80, h), :ow]
    if sample_region.size == 0:
        fill = np.array([100, 100, 100], dtype=np.uint8)
    else:
        fill = np.median(sample_region.reshape(-1, 3), axis=0).astype(np.uint8)
    out[:oh, :ow] = fill
    return np.asarray(out, dtype=np.uint8)


def enhance_contrast(
    img_bgr: ImageArray,
    clip_limit: float = 2.5,
    grid_size: int = 8,
) -> ImageArray:
    """Повышает локальный контраст (CLAHE по L-каналу в пространстве LAB)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    result: ImageArray = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR).astype(np.uint8)
    return result


def connect_dot_matrix(img_bgr: ImageArray, kernel_size: int = 3) -> ImageArray:
    """Соединяет близкие точки точечно-матричной маркировки морфологическим расширением."""
    k = max(1, kernel_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    # Для светлой краски на тёмном металле dilate соединяет точки в более цельные штрихи.
    result: ImageArray = cv2.dilate(img_bgr, kernel, iterations=1).astype(np.uint8)
    return result


def rotate_image(img_bgr: ImageArray, angle: int) -> ImageArray:
    """Поворачивает изображение на 0, 90, 180 или 270 градусов по часовой стрелке."""
    norm = angle % 360
    if norm == 0:
        return np.asarray(img_bgr.copy(), dtype=np.uint8)
    if norm == 90:
        return np.asarray(cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE), dtype=np.uint8)
    if norm == 180:
        return np.asarray(cv2.rotate(img_bgr, cv2.ROTATE_180), dtype=np.uint8)
    if norm == 270:
        return np.asarray(cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE), dtype=np.uint8)
    raise ValueError(f"Поддерживаются только углы 0/90/180/270, получено: {angle}")


def prepare_variants(
    img_bgr: ImageArray,
    cfg: PreprocessConfig | None = None,
) -> list[tuple[str, ImageArray]]:
    """Готовит варианты изображения для OCR: базовый (без штампа) и усиленный."""
    p_cfg = cfg or PreprocessConfig()
    masked = mask_camera_overlay(img_bgr, height=p_cfg.overlay_height, width=p_cfg.overlay_width)
    enhanced = enhance_contrast(
        masked,
        clip_limit=p_cfg.clahe_clip_limit,
        grid_size=p_cfg.clahe_grid_size,
    )
    dot_fixed = connect_dot_matrix(enhanced, kernel_size=p_cfg.dot_morph_kernel)
    return [
        ("masked", masked),
        ("clahe_dot", dot_fixed),
    ]
