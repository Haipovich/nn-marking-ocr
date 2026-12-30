"""Тесты функций предобработки изображений."""

from __future__ import annotations

import numpy as np
import pytest

from marking_ocr.data.preprocess import (
    connect_dot_matrix,
    enhance_contrast,
    mask_camera_overlay,
    prepare_variants,
    rotate_image,
)


def test_mask_camera_overlay_replaces_corner() -> None:
    img = np.full((240, 320, 3), 80, dtype=np.uint8)
    img[:30, :60] = 255  # имитация белого штампа ГД42
    masked = mask_camera_overlay(img, height=50, width=100)
    assert masked[:30, :60].mean() == pytest.approx(80.0, abs=1.0)
    assert img[:30, :60].mean() == 255.0  # исходник не мутирован


def test_enhance_and_dot_matrix_preserve_shape() -> None:
    img = np.full((120, 160, 3), 90, dtype=np.uint8)
    img[50, 50] = 240
    img[50, 52] = 240
    enh = enhance_contrast(img)
    dot = connect_dot_matrix(enh, kernel_size=3)
    assert enh.shape == img.shape
    assert dot.shape == img.shape
    assert dot[50, 51, 0] > 90  # промежуток между точками заполнился


def test_rotate_image_and_variants() -> None:
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    assert rotate_image(img, 0).shape == (100, 200, 3)
    assert rotate_image(img, 90).shape == (200, 100, 3)
    assert rotate_image(img, 180).shape == (100, 200, 3)
    assert rotate_image(img, 270).shape == (200, 100, 3)
    with pytest.raises(ValueError, match="углы"):
        rotate_image(img, 45)

    variants = prepare_variants(img)
    assert [name for name, _ in variants] == ["masked", "clahe_dot"]
