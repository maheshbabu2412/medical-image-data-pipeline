# Medical Image Data Pipeline for Deep Learning

A reproducible data-engineering pipeline for brain-tumor MRI classification:
ingestion with a versioned manifest and corrupt-file quarantine, cleansing /
preprocessing, augmentation, feature extraction, model training, and
per-class evaluation (precision / recall / F1 / confusion matrix).

By **Mahesh Babu Pallapolu** — Data Engineer portfolio project.

> **Honest scope — read first**
> - **Primary dataset:** the Kaggle [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
>   (`masoudnickparvar/brain-tumor-mri-dataset`). The pipeline is built for its
>   exact `Training/` + `Testing/` layout and 4 classes. Images are downloaded
>   with your own Kaggle credentials into the gitignored `data/` folder and are
>   **never committed to this repo**.
> - **Demo/fixture mode:** with no `--data-dir`, the pipeline generates a seeded
>   *synthetic* MRI-like fixture in the same folder layout so everything runs
>   anywhere. The metrics in this README are from that fixture run only — they
>   are a pipeline smoke test, **not** real MRI performance.
> - This project is for education/portfolio purposes and is **not for clinical
>   use**. It must not be used for diagnosis or treatment decisions.

## Architecture

```mermaid
flowchart LR
    A[Kaggle Brain Tumor MRI Dataset<br/>Training/ Testing/ 4 classes] -->|download_data.py<br/>your kaggle.json| B[data/kaggle/<br/>gitignored]
    S[Synthetic fixture generator<br/>same layout, seeded] -.->|demo mode| B
    B --> C[Ingestion<br/>manifest.csv + dataset_card.json<br/>SHA-256, dimensions, corrupt quarantine]
    C --> D[Preprocessing<br/>grayscale, resize,<br/>histogram equalization, normalize]
    D --> E[Split<br/>provided Training/Testing<br/>or stratified re-split]
    E --> F[Augmentation<br/>train split only]
    F --> G[Feature extraction<br/>intensity, histogram,<br/>edge, quadrant features]
    G --> H1[Softmax regression<br/>numpy baseline]
    D -.-> H2[TensorFlow/Keras CNN<br/>optional, src/model_tf.py]
    H1 --> I[Evaluation<br/>per-class precision/recall/F1<br/>confusion matrix, JSON report]
    H2 -.-> I
```

## Dataset

**Brain Tumor MRI Dataset** by Masoud Nickparvar on Kaggle:
<https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset>
(slug: `masoudnickparvar/brain-tumor-mri-dataset`). It is curated from the
figshare, SARTAJ, and Br35H brain-tumor MRI sources. The balanced version has
7,200 JPG images of varying sizes:

| Class | Training | Testing |
|---|---:|---:|
| glioma | 1,400 | 400 |
| meningioma | 1,400 | 400 |
| notumor | 1,400 | 400 |
| pituitary | 1,400 | 400 |

Folder layout after download:

```text
data/kaggle/
├── Training/
│   ├── glioma/       *.jpg
│   ├── meningioma/   *.jpg
│   ├── notumor/      *.jpg
│   └── pituitary/    *.jpg
└── Testing/
    ├── glioma/  meningioma/  notumor/  pituitary/
```

### Download with your Kaggle credentials

1. Create a Kaggle account and accept the dataset terms on its page.
2. Kaggle → Settings → API → **Create New Token** downloads `kaggle.json`.
3. Save it as `~/.kaggle/kaggle.json` and run `chmod 600 ~/.kaggle/kaggle.json`.
4. Install the optional dependencies and download:

```bash
pip install -r requirements-optional.txt
python download_data.py --check   # verify credential/CLI setup
python download_data.py           # downloads + unzips into data/kaggle/
# equivalent manual command:
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p data/kaggle --unzip
```

Never commit `kaggle.json` or the downloaded images; `data/` is gitignored.

## Quickstart

Core pipeline needs only numpy + Pillow:

```bash
pip install -r requirements.txt

# 1) Demo mode — synthetic fixture, same layout, runs anywhere (~3 seconds)
python run_pipeline.py

# 2) Real Kaggle data (after download_data.py)
python run_pipeline.py --data-dir data/kaggle --dataset-name brain_tumor_mri_kaggle

# Options: --resplit (ignore provided split, stratified re-split),
#          --image-size 128, --seed 7, --augmentations-per-image 2
python run_pipeline.py --help

# Tests
python -m unittest discover -s tests -v
```

Outputs (gitignored `reports/`): `manifest.csv` (per-file hash, split, class,
dimensions, ok/corrupt status), `dataset_card.json` (counts by split/class +
manifest hash for dataset versioning), and `evaluation_report.json`
(per-class metrics + confusion matrix).

## Pipeline stages

| Stage | Module | What it does |
|---|---|---|
| Ingestion | `src/ingest.py` | Scans `Training/Testing/<class>/` (flat layout also accepted), SHA-256 hashes, probes dimensions/mode, quarantines corrupt files in the manifest instead of crashing |
| Preprocessing | `src/preprocess.py` | Grayscale → resize (handles the dataset's varying image sizes) → histogram equalization (numpy CDF) → normalize to [0, 1] |
| Split | `src/split.py`, `run_pipeline.py` | Respects the provided Training/Testing split (stratified validation carved from Training), or `--resplit` for a pooled stratified train/val/test split; no index leakage |
| Augmentation | `src/augment.py` | Flips, 90° rotations, brightness/contrast, Gaussian noise — training split only, seeded, shape/range preserving |
| Features | `src/features.py` | 39 features: intensity stats/percentiles, histogram bins, bright/dark fractions, gradient/edge stats, per-quadrant and center stats |
| Model (baseline) | `src/model_numpy.py` | Softmax regression in pure numpy (standardization fit on train only, L2, gradient descent) — runs anywhere |
| Model (CNN) | `src/model_tf.py` | TensorFlow/Keras CNN (3 conv blocks → GAP → dense softmax, 4 classes) + OpenCV/CLAHE loader; optional, guarded imports |
| Evaluation | `src/metrics.py` | Accuracy, per-class precision/recall/F1/support, macro averages, confusion matrix — implemented from scratch, unit-tested on hand-computed values |
| Fixture | `src/synthetic.py` | Seeded synthetic MRI-like phantoms with class-conditional blobs, in the Kaggle layout, for demo/tests |

## Measured demo metrics (synthetic fixture only)

From `python run_pipeline.py` with defaults (seed 42; fixture: 120 train +
40 test images per class = 640 images; provided split respected, validation
carved from Training; train 408 / val 72 / test 160; 816 training rows after
augmentation). **These numbers describe the synthetic fixture, not the Kaggle
MRI data.**

| Split | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Validation (n=72) | 0.694 | 0.704 | 0.694 | 0.694 |
| Test (n=160) | 0.725 | 0.745 | 0.725 | 0.729 |

Test per-class (fixture):

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| glioma | 0.683 | 0.700 | 0.691 | 40 |
| meningioma | 0.842 | 0.800 | 0.821 | 40 |
| notumor | 0.867 | 0.650 | 0.743 | 40 |
| pituitary | 0.588 | 0.750 | 0.659 | 40 |

Test confusion matrix (rows = true, columns = predicted, order:
glioma, meningioma, notumor, pituitary): `[[28,2,3,7],[4,32,1,3],[3,0,26,11],[6,4,0,30]]`

Real-data metrics will be produced by the same report when run against
`data/kaggle`; they are intentionally not stated here until measured on the
actual dataset.

## TensorFlow CNN path (real data)

```bash
pip install -r requirements-optional.txt   # tensorflow, opencv-python, kaggle
python download_data.py
```

`src/model_tf.py` provides `build_cnn(input_shape=(128, 128, 1), num_classes=4)`
and an OpenCV loader with CLAHE equalization. The core pipeline's preprocessing
produces identically shaped inputs, so the CNN swaps in at the model boundary;
evaluate it with the same `src/metrics.py` per-class report. For the full
7,200-image dataset, prefer `--image-size 128` or larger and GPU training.

## Project structure

```text
├── run_pipeline.py            # end-to-end entry point (argparse, logging, seed)
├── download_data.py           # Kaggle download via your ~/.kaggle/kaggle.json
├── requirements.txt           # core: numpy, Pillow
├── requirements-optional.txt  # tensorflow, opencv-python, kaggle, kagglehub
├── src/
│   ├── ingest.py  preprocess.py  augment.py  features.py
│   ├── split.py   metrics.py     synthetic.py
│   ├── model_numpy.py            # softmax regression baseline
│   └── model_tf.py               # optional TensorFlow CNN + OpenCV loader
└── tests/                     # unittest: preprocess, augment/split, metrics, manifest
```

## Limitations & ethics

- The numpy baseline uses hand-crafted features; it is a reproducible
  reference point, not a state-of-the-art model. The CNN path is the intended
  model for real data.
- The Kaggle dataset aggregates multiple sources (figshare / SARTAJ / Br35H);
  check for duplicate images across its Training/Testing split before drawing
  conclusions from real-data metrics — the manifest hashes make this auditable.
- Class labels come from folder names; no patient-level metadata is available,
  so patient-level split leakage cannot be ruled out on the real data.
- **Not for clinical use.** No diagnostic or treatment decisions should be
  based on this project.

## Citation

- Nickparvar, M. *Brain Tumor MRI Dataset*. Kaggle.
  <https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset>
- Original sources as credited on the dataset page: figshare brain tumor
  dataset, SARTAJ dataset, and Br35H dataset. Please cite the original
  sources and follow the dataset's license/terms when using the data.

## License

MIT — see [LICENSE](LICENSE). The Kaggle dataset itself is governed by its
own terms on Kaggle; no dataset images are included in this repository.
