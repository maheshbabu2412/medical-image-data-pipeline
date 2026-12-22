"""Stratified train/val/test splitting with a fixed seed (no leakage:
each index appears in exactly one split, class ratios are preserved)."""
from __future__ import annotations

import numpy as np


def stratified_split(labels: np.ndarray, seed: int = 42,
                     val_frac: float = 0.15, test_frac: float = 0.15
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx, test_idx) index arrays, stratified by class."""
    if not (0 < val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1):
        raise ValueError("val_frac and test_frac must be in (0, 1) and sum to < 1")
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        idx = idx[rng.permutation(len(idx))]
        n_test = max(1, int(round(len(idx) * test_frac)))
        n_val = max(1, int(round(len(idx) * val_frac)))
        test.extend(idx[:n_test])
        val.extend(idx[n_test:n_test + n_val])
        train.extend(idx[n_test + n_val:])
    return (np.array(sorted(train)), np.array(sorted(val)), np.array(sorted(test)))
