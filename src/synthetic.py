"""Seeded synthetic MRI-like fixture generator (demo/test data only).

These images are NOT medical images and are NOT the Kaggle dataset. They
are geometric phantoms (an elliptical "brain" with inner structures and
class-conditional bright blobs) arranged in the exact folder layout of
the Kaggle Brain Tumor MRI Dataset (Training/Testing/<class>/*.jpg), so
the full pipeline can be exercised end-to-end without Kaggle credentials.
Class signatures are deliberately overlapping (varying blob size/intensity
plus vessel-like confounders in every class), so fixture metrics are a
pipeline smoke test, not a performance claim.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Same class names as the Kaggle Brain Tumor MRI Dataset.
CLASSES = ("glioma", "meningioma", "notumor", "pituitary")


def make_synthetic_scan(rng: np.random.Generator, class_name: str,
                        size: int = 64) -> np.ndarray:
    """Return one synthetic scan as a uint8 array of shape (size, size)."""
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size / 2 + rng.normal(0, 1.5), size / 2 + rng.normal(0, 1.5)
    rx, ry = size * rng.uniform(0.34, 0.40), size * rng.uniform(0.40, 0.46)
    ellipse = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2

    img = rng.normal(12, 5, (size, size))                      # dark background
    brain = ellipse <= 1.0
    img[brain] = rng.normal(95, 10, brain.sum())               # brain tissue
    rim = (ellipse > 0.82) & brain
    img[rim] += rng.uniform(25, 45)                            # brighter rim
    for dx in (-0.13, 0.13):                                   # ventricles
        vent = (((xx - (cx + dx * size)) / (0.07 * size)) ** 2
                + ((yy - cy) / (0.16 * size)) ** 2) <= 1.0
        img[vent] = rng.normal(45, 7, vent.sum())
    img += np.linspace(rng.uniform(-12, 12), rng.uniform(-12, 12), size)[None, :]

    def blob(bx, by, radius, intensity):
        return np.exp(-(((xx - bx) ** 2 + (yy - by) ** 2)
                        / (2 * (radius / 1.6) ** 2))) * intensity

    if class_name == "glioma":
        # Large, diffuse, off-center blob.
        angle = rng.uniform(0, 2 * np.pi)
        bx = cx + np.cos(angle) * rx * rng.uniform(0.2, 0.5)
        by = cy + np.sin(angle) * ry * rng.uniform(0.2, 0.5)
        img += blob(bx, by, rng.uniform(8, 13), rng.uniform(45, 85))
    elif class_name == "meningioma":
        # Blob at the brain rim (meninges).
        angle = rng.uniform(0, 2 * np.pi)
        bx = cx + np.cos(angle) * rx * rng.uniform(0.78, 0.92)
        by = cy + np.sin(angle) * ry * rng.uniform(0.78, 0.92)
        img += blob(bx, by, rng.uniform(4.5, 7.5), rng.uniform(60, 110))
    elif class_name == "pituitary":
        # Small, bright, near-center (sellar region) blob.
        bx = cx + rng.normal(0, 2.5)
        by = cy + ry * rng.uniform(0.05, 0.3)
        img += blob(bx, by, rng.uniform(3, 5), rng.uniform(80, 130))
    elif class_name != "notumor":
        raise ValueError(f"Unknown class: {class_name}")

    # Vessel-like bright confounders in every class.
    for _ in range(rng.integers(0, 4)):
        vx = rng.uniform(cx - rx * 0.7, cx + rx * 0.7)
        vy = rng.uniform(cy - ry * 0.7, cy + ry * 0.7)
        img += blob(vx, vy, rng.uniform(1.6, 3.2), rng.uniform(35, 80))

    img += rng.normal(0, 6, (size, size))
    return np.clip(img, 0, 255).astype(np.uint8)


def generate_fixture_dataset(out_dir: str | Path, train_per_class: int = 120,
                             test_per_class: int = 40, seed: int = 42,
                             size: int = 64) -> Path:
    """Write the fixture as <out>/Training/<class>/*.jpg + Testing/<class>/*.jpg,
    mirroring the Kaggle Brain Tumor MRI Dataset layout."""
    out = Path(out_dir)
    rng = np.random.default_rng(seed)
    total = 0
    for split, per_class in (("Training", train_per_class),
                             ("Testing", test_per_class)):
        for cls in CLASSES:
            cls_dir = out / split / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            for i in range(per_class):
                scan = make_synthetic_scan(rng, cls, size=size)
                Image.fromarray(scan, mode="L").save(
                    cls_dir / f"{cls}_{i:04d}.jpg", quality=92)
                total += 1
    logger.info("Generated %d synthetic fixture images under %s "
                "(Training/Testing layout)", total, out)
    return out
