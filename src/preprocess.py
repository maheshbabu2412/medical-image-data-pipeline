"""Cleansing / preprocessing with numpy + Pillow only.

Pipeline per image: load -> grayscale -> resize -> histogram
equalization (numpy CDF mapping) -> intensity normalization to [0, 1].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def histogram_equalize(img: np.ndarray) -> np.ndarray:
    """Equalize a uint8 grayscale image via its cumulative distribution."""
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0][0] if (cdf > 0).any() else 0.0
    denom = max(img.size - cdf_min, 1.0)
    lut = np.clip(np.round((cdf - cdf_min) / denom * 255), 0, 255).astype(np.uint8)
    return lut[img]


def normalize(img: np.ndarray) -> np.ndarray:
    """Scale intensities to float32 in [0, 1] (min-max, guard constant images)."""
    arr = img.astype(np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-6:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def preprocess_array(img: np.ndarray, size: int = 64) -> np.ndarray:
    """Preprocess an in-memory grayscale/RGB array -> float32 (size, size) in [0,1]."""
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("L")
    if pil.size != (size, size):
        pil = pil.resize((size, size), Image.BILINEAR)
    return normalize(histogram_equalize(np.asarray(pil)))


def load_and_preprocess(path: str | Path, size: int = 64) -> np.ndarray:
    """Load an image file and return a preprocessed float32 array in [0, 1]."""
    with Image.open(path) as img:
        gray = img.convert("L")
        if gray.size != (size, size):
            gray = gray.resize((size, size), Image.BILINEAR)
        arr = np.asarray(gray)
    return normalize(histogram_equalize(arr))
