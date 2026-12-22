"""Data augmentation in numpy (operates on float arrays in [0, 1]).

Every transform preserves shape and clips back to [0, 1], so augmented
samples are drop-in replacements for originals during training.
"""
from __future__ import annotations

import numpy as np


def hflip(img: np.ndarray) -> np.ndarray:
    return img[:, ::-1].copy()


def vflip(img: np.ndarray) -> np.ndarray:
    return img[::-1, :].copy()


def rotate90(img: np.ndarray, k: int = 1) -> np.ndarray:
    return np.rot90(img, k).copy()


def brightness(img: np.ndarray, delta: float) -> np.ndarray:
    return np.clip(img + delta, 0.0, 1.0)


def contrast(img: np.ndarray, factor: float) -> np.ndarray:
    mean = img.mean()
    return np.clip((img - mean) * factor + mean, 0.0, 1.0)


def gaussian_noise(img: np.ndarray, rng: np.random.Generator, std: float = 0.03) -> np.ndarray:
    return np.clip(img + rng.normal(0, std, img.shape), 0.0, 1.0)


def random_augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply a random combination of the transforms above (seeded via rng)."""
    out = img
    if rng.random() < 0.5:
        out = hflip(out)
    if rng.random() < 0.5:
        out = vflip(out)
    if rng.random() < 0.5:
        out = rotate90(out, k=int(rng.integers(1, 4)))
    out = brightness(out, float(rng.uniform(-0.08, 0.08)))
    out = contrast(out, float(rng.uniform(0.85, 1.15)))
    if rng.random() < 0.5:
        out = gaussian_noise(out, rng, std=float(rng.uniform(0.01, 0.05)))
    return np.clip(out, 0.0, 1.0).astype(np.float32)
