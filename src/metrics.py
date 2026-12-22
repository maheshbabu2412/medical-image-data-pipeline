"""Multiclass classification metrics implemented from scratch (numpy).

Reports accuracy, per-class precision/recall/F1/support, macro averages,
and the confusion matrix (rows = true, columns = predicted). Zero-division
is defined as 0.0.
"""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     labels: list[int] | tuple[int, ...]) -> np.ndarray:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    index = {label: i for i, label in enumerate(labels)}
    for t, p in zip(y_true, y_pred):
        cm[index[int(t)], index[int(p)]] += 1
    return cm


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           labels: list[int] | tuple[int, ...] | None = None) -> dict:
    """Accuracy + per-class and macro precision/recall/F1 + confusion matrix."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same shape")
    if labels is None:
        labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    cm = confusion_matrix(y_true, y_pred, labels)

    per_class: dict[str, dict] = {}
    precisions, recalls, f1s = [], [], []
    for i, label in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        per_class[str(label)] = {
            "precision": float(precision), "recall": float(recall),
            "f1": float(f1), "support": int(cm[i, :].sum()),
        }
        precisions.append(precision); recalls.append(recall); f1s.append(f1)

    return {
        "accuracy": float(np.trace(cm) / cm.sum()),
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": [int(x) for x in labels],
        "support": int(cm.sum()),
    }
