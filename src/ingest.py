"""Ingestion: scan the dataset layout and build a versioned manifest.

Primary layout (Kaggle Brain Tumor MRI Dataset):

    <data_dir>/Training/<class>/*.jpg
    <data_dir>/Testing/<class>/*.jpg

A flat <data_dir>/<class>/* layout is also accepted (split recorded as
"unsplit"). Every file is hashed (SHA-256) and probed with Pillow; files
that cannot be decoded are recorded with status="corrupt" and excluded
downstream (quarantined in the manifest) instead of crashing the run.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SPLIT_DIRS = ("Training", "Testing")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_layout(data_dir: str | Path) -> list[tuple[str, Path]]:
    """Return [(split_name, class_dir), ...] for the dataset at data_dir."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    layout: list[tuple[str, Path]] = []
    for split in SPLIT_DIRS:
        split_dir = data_dir / split
        if split_dir.is_dir():
            layout += [(split, p) for p in sorted(split_dir.iterdir()) if p.is_dir()]
    if not layout:  # flat <class>/* layout
        layout = [("unsplit", p) for p in sorted(data_dir.iterdir()) if p.is_dir()]
    if not layout:
        raise ValueError(f"No class subdirectories found in {data_dir}")
    return layout


def build_manifest(data_dir: str | Path) -> list[dict]:
    """One manifest record per image file. Labels are assigned by sorted
    class name (deterministic across splits and runs)."""
    data_dir = Path(data_dir)
    layout = discover_layout(data_dir)
    class_names = sorted({cls_dir.name for _, cls_dir in layout})
    label_of = {name: i for i, name in enumerate(class_names)}

    records: list[dict] = []
    for split, cls_dir in layout:
        for path in sorted(cls_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            record = {
                "path": str(path.relative_to(data_dir)),
                "split": split,
                "class_name": cls_dir.name,
                "label": label_of[cls_dir.name],
                "sha256": _sha256(path),
                "width": None,
                "height": None,
                "mode": None,
                "status": "ok",
            }
            try:
                with Image.open(path) as img:
                    img.verify()
                with Image.open(path) as img:
                    record["width"], record["height"] = img.size
                    record["mode"] = img.mode
            except Exception as exc:  # corrupt / undecodable -> quarantine
                record["status"] = "corrupt"
                record["error"] = f"{type(exc).__name__}: {exc}"
                logger.warning("Quarantining corrupt file %s (%s)", path, exc)
            records.append(record)

    ok = sum(r["status"] == "ok" for r in records)
    logger.info("Manifest: %d files (%d ok, %d corrupt), classes=%s",
                len(records), ok, len(records) - ok, class_names)
    return records


def write_manifest(records: list[dict], out_dir: str | Path, dataset_name: str,
                   seed: int) -> tuple[Path, Path]:
    """Write manifest.csv + dataset_card.json (text-only versioning artifacts)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "manifest.csv"
    fields = ["path", "split", "class_name", "label", "sha256",
              "width", "height", "mode", "status"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    counts: dict[str, dict[str, int]] = {}
    for r in records:
        if r["status"] == "ok":
            counts.setdefault(r["split"], {}).setdefault(r["class_name"], 0)
            counts[r["split"]][r["class_name"]] += 1
    card = {
        "dataset": dataset_name,
        "seed": seed,
        "n_files": len(records),
        "n_ok": sum(r["status"] == "ok" for r in records),
        "n_corrupt": sum(r["status"] != "ok" for r in records),
        "classes": sorted({r["class_name"] for r in records}),
        "ok_counts_by_split_and_class": counts,
        "manifest_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    card_path = out / "dataset_card.json"
    card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return csv_path, card_path
