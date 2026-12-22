#!/usr/bin/env python3
"""Download the Kaggle Brain Tumor MRI Dataset with YOUR Kaggle credentials.

Dataset: masoudnickparvar/brain-tumor-mri-dataset
         https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Setup (one time):
  1. Create a Kaggle account and accept the dataset's terms on its page.
  2. Kaggle -> Settings -> API -> "Create New Token" downloads kaggle.json.
  3. Place it at ~/.kaggle/kaggle.json and run: chmod 600 ~/.kaggle/kaggle.json
  4. pip install -r requirements-optional.txt   (provides the kaggle CLI)

Then:
  python download_data.py              # downloads + unzips into data/kaggle/
  python download_data.py --check      # only verify credentials / CLI presence

Images land in the gitignored data/ directory and are never committed.
This script never asks for or prints your token.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DATASET_SLUG = "masoudnickparvar/brain-tumor-mri-dataset"
DEFAULT_DEST = Path("data") / "kaggle"


def check_setup() -> list[str]:
    """Return a list of setup problems (empty = ready to download)."""
    problems = []
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.is_file():
        problems.append(
            f"Missing {kaggle_json}. Create an API token in Kaggle "
            "(Settings -> API -> Create New Token) and save kaggle.json there, "
            "then: chmod 600 ~/.kaggle/kaggle.json")
    if shutil.which("kaggle") is None:
        try:
            import kagglehub  # noqa: F401
        except ImportError:
            problems.append(
                "Neither the `kaggle` CLI nor `kagglehub` is installed. "
                "Run: pip install -r requirements-optional.txt")
    return problems


def download(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    if shutil.which("kaggle") is not None:
        cmd = ["kaggle", "datasets", "download", "-d", DATASET_SLUG,
               "-p", str(dest), "--unzip"]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        return dest
    import kagglehub  # fallback path

    path = kagglehub.dataset_download(DATASET_SLUG)
    print(f"kagglehub downloaded to {path}; copy/symlink its Training/ and "
          f"Testing/ folders into {dest}/ if they are not already there.")
    return Path(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--check", action="store_true",
                        help="Only verify credential/CLI setup, do not download.")
    args = parser.parse_args()

    problems = check_setup()
    if problems:
        print("Kaggle setup incomplete:")
        for problem in problems:
            print(f"  - {problem}")
        print(f"\nDataset page: https://www.kaggle.com/datasets/{DATASET_SLUG}")
        return 1
    print("Kaggle credentials and CLI found.")
    if args.check:
        return 0
    dest = download(args.dest)
    print(f"\nDone. Run the pipeline on the real data with:\n"
          f"  python run_pipeline.py --data-dir {dest} "
          f"--dataset-name brain_tumor_mri_kaggle")
    return 0


if __name__ == "__main__":
    sys.exit(main())
