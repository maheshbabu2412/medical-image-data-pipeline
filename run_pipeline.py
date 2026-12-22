#!/usr/bin/env python3
"""End-to-end pipeline for the Kaggle Brain Tumor MRI Dataset layout.

Stages: ingest (manifest + corrupt-file quarantine) -> preprocess
(grayscale, resize, histogram equalization, normalize) -> split ->
augment (train only) -> feature extraction -> train -> evaluate
(per-class precision/recall/F1 + confusion matrix) -> report.

Primary data path (real Kaggle data, see download_data.py):
    python download_data.py
    python run_pipeline.py --data-dir data/kaggle

Without --data-dir, a seeded synthetic fixture in the SAME
Training/Testing/<class>/ layout is generated under data/synthetic_fixture
so the pipeline runs anywhere. Fixture metrics are labeled as such in the
report and are never real MRI performance.

Split behavior: by default the dataset's provided Training/Testing split
is respected (a stratified validation set is carved from Training).
Pass --resplit to pool everything and do a fresh stratified
train/val/test split instead.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from src.augment import random_augment
from src.features import extract_batch
from src.ingest import build_manifest, write_manifest
from src.metrics import classification_metrics
from src.model_numpy import SoftmaxRegressionNumpy
from src.preprocess import load_and_preprocess
from src.split import stratified_split
from src.synthetic import generate_fixture_dataset

logger = logging.getLogger("pipeline")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=None,
                   help="Dataset dir with Training/Testing/<class>/*.jpg "
                        "(e.g. data/kaggle). Default: synthetic fixture.")
    p.add_argument("--dataset-name", default=None)
    p.add_argument("--train-per-class", type=int, default=120,
                   help="Fixture Training images per class (default 120).")
    p.add_argument("--test-per-class", type=int, default=40,
                   help="Fixture Testing images per class (default 40).")
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--augmentations-per-image", type=int, default=1)
    p.add_argument("--resplit", action="store_true",
                   help="Ignore provided Training/Testing split; pool and "
                        "re-split stratified train/val/test.")
    p.add_argument("--output-dir", type=Path, default=Path("reports"))
    return p.parse_args()


def named_metrics(metrics: dict, class_names: list[str]) -> dict:
    """Replace numeric per-class keys with class names for the report."""
    metrics = dict(metrics)
    metrics["per_class"] = {class_names[int(k)]: v
                            for k, v in metrics["per_class"].items()}
    metrics["labels"] = class_names
    return metrics


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    rng = np.random.default_rng(args.seed)
    fixture = args.data_dir is None

    # 1. Data source -------------------------------------------------------
    if fixture:
        data_dir = Path("data") / "synthetic_fixture"
        generate_fixture_dataset(data_dir,
                                 train_per_class=args.train_per_class,
                                 test_per_class=args.test_per_class,
                                 seed=args.seed, size=args.image_size)
        dataset_name = args.dataset_name or "synthetic_fixture_brain_tumor_layout"
    else:
        data_dir = args.data_dir
        dataset_name = args.dataset_name or data_dir.name

    # 2. Ingestion + manifest ------------------------------------------------
    records = build_manifest(data_dir)
    write_manifest(records, args.output_dir, dataset_name, args.seed)
    ok = [r for r in records if r["status"] == "ok"]
    class_names = [name for _, name in sorted(
        {(r["label"], r["class_name"]) for r in ok})]
    if len(class_names) < 2:
        raise SystemExit("Need at least 2 classes with usable images.")

    # 3. Preprocess -----------------------------------------------------------
    images = np.stack([load_and_preprocess(data_dir / r["path"],
                                           size=args.image_size) for r in ok])
    labels = np.array([r["label"] for r in ok])
    splits = np.array([r["split"] for r in ok])
    logger.info("Preprocessed %d images %s; classes=%s",
                len(images), images.shape[1:], class_names)

    # 4. Split ------------------------------------------------------------------
    if not args.resplit and {"Training", "Testing"} <= set(splits.tolist()):
        provided_train = np.where(splits == "Training")[0]
        test_idx = np.where(splits == "Testing")[0]
        # Carve a stratified validation set out of Training only.
        sub_train, val_sub, _ = stratified_split(
            labels[provided_train], seed=args.seed,
            val_frac=0.15, test_frac=0.01)
        train_idx = provided_train[np.concatenate([sub_train, _])]
        val_idx = provided_train[val_sub]
        split_mode = "provided Training/Testing (val carved from Training)"
    else:
        train_idx, val_idx, test_idx = stratified_split(labels, seed=args.seed)
        split_mode = "pooled stratified re-split"
    logger.info("Split mode: %s | train=%d val=%d test=%d",
                split_mode, len(train_idx), len(val_idx), len(test_idx))

    # 5. Augment training split only ---------------------------------------------
    train_images = [images[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    for i in train_idx:
        for _ in range(args.augmentations_per_image):
            train_images.append(random_augment(images[i], rng))
            train_labels.append(labels[i])
    X_train = extract_batch(np.stack(train_images))
    y_train = np.array(train_labels)
    X_val, y_val = extract_batch(images[val_idx]), labels[val_idx]
    X_test, y_test = extract_batch(images[test_idx]), labels[test_idx]
    logger.info("Training rows after augmentation: %d (features=%d)",
                len(y_train), X_train.shape[1])

    # 6. Train + evaluate ---------------------------------------------------------
    model = SoftmaxRegressionNumpy(seed=args.seed).fit(X_train, y_train)
    all_labels = list(range(len(class_names)))
    report = {
        "dataset": dataset_name,
        "synthetic_fixture": fixture,
        "note": ("Metrics measured on the synthetic fixture only (same "
                 "Training/Testing/<class> layout as the Kaggle dataset); "
                 "NOT real MRI performance." if fixture else
                 "Metrics measured on the supplied dataset."),
        "seed": args.seed,
        "classes": class_names,
        "split_mode": split_mode,
        "split_sizes": {"train": int(len(train_idx)), "val": int(len(val_idx)),
                        "test": int(len(test_idx)),
                        "train_after_augmentation": int(len(y_train))},
        "model": "softmax regression on extracted features (numpy); "
                 "see src/model_tf.py for the TensorFlow CNN path",
        "validation": named_metrics(classification_metrics(
            y_val, model.predict(X_val), labels=all_labels), class_names),
        "test": named_metrics(classification_metrics(
            y_test, model.predict(X_test), labels=all_labels), class_names),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for split in ("validation", "test"):
        m = report[split]
        logger.info("%s: accuracy=%.3f macro_precision=%.3f macro_recall=%.3f "
                    "macro_f1=%.3f", split, m["accuracy"],
                    m["macro_precision"], m["macro_recall"], m["macro_f1"])
        for cls, cm_ in m["per_class"].items():
            logger.info("  %-12s precision=%.3f recall=%.3f f1=%.3f support=%d",
                        cls, cm_["precision"], cm_["recall"], cm_["f1"],
                        cm_["support"])
    logger.info("Report written to %s", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
