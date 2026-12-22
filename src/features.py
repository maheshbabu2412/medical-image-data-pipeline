"""Feature extraction from preprocessed images (numpy only).

Features: intensity statistics, percentiles, histogram bins, bright-pixel
fractions, gradient/edge statistics, and per-quadrant maxima/means (coarse
spatial information, so a localized bright region is visible to the model).
"""
from __future__ import annotations

import numpy as np

FEATURE_NAMES = (
    ["mean", "std", "min", "max", "median",
     "p10", "p25", "p75", "p90", "p95", "p99", "iqr"]
    + [f"hist_bin_{i}" for i in range(10)]
    + ["bright_frac_0.7", "bright_frac_0.85", "dark_frac_0.2",
       "grad_mean", "grad_max", "grad_std", "edge_frac"]
    + [f"quadrant{i}_{stat}" for i in range(4) for stat in ("max", "mean")]
    + ["center_mean", "center_max"]
)


def extract_features(img: np.ndarray) -> np.ndarray:
    """Extract a fixed-length feature vector from a 2-D float image in [0, 1]."""
    if img.ndim != 2:
        raise ValueError(f"Expected 2-D image, got shape {img.shape}")
    flat = img.ravel()
    pct = np.percentile(flat, [10, 25, 50, 75, 90, 95, 99])
    hist, _ = np.histogram(flat, bins=10, range=(0.0, 1.0))
    hist = hist / max(hist.sum(), 1)

    gy, gx = np.gradient(img)
    grad = np.hypot(gx, gy)

    h, w = img.shape
    quadrants = [img[:h // 2, :w // 2], img[:h // 2, w // 2:],
                 img[h // 2:, :w // 2], img[h // 2:, w // 2:]]
    center = img[h // 4:3 * h // 4, w // 4:3 * w // 4]

    feats = [
        flat.mean(), flat.std(), flat.min(), flat.max(), pct[2],
        pct[0], pct[1], pct[3], pct[4], pct[5], pct[6], pct[3] - pct[1],
        *hist.tolist(),
        float((flat > 0.7).mean()), float((flat > 0.85).mean()),
        float((flat < 0.2).mean()),
        grad.mean(), grad.max(), grad.std(), float((grad > 0.15).mean()),
    ]
    for q in quadrants:
        feats += [q.max(), q.mean()]
    feats += [center.mean(), center.max()]

    vec = np.asarray(feats, dtype=np.float64)
    assert vec.shape == (len(FEATURE_NAMES),), (vec.shape, len(FEATURE_NAMES))
    return vec


def extract_batch(images: np.ndarray) -> np.ndarray:
    """Extract features for a stack of images -> (n_samples, n_features)."""
    return np.vstack([extract_features(img) for img in images])
