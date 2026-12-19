"""Spatially registered thumbnails for change detection, never for OCR."""

import cv2
import numpy as np


def thumbnail(gray: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Average a regular grid of bilinear samples over each output pixel.

    OpenCV has a fast integer area kernel. Resample the *whole* input onto
    that grid first so odd ROI dimensions never shift the screen origin.
    """
    w, h = size
    height, width = gray.shape[:2]
    if height < 2 * h or width < 2 * w:
        return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    nx = min(4, width // (2 * w))
    ny = min(4, height // (2 * h))
    grid = cv2.resize(gray, (max(2, nx) * w, max(2, ny) * h))
    return cv2.resize(grid, size, interpolation=cv2.INTER_AREA)
