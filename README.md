# PakAgriVision

**Team Yeagerists++**
- **Abdul Ahad** — 24L-3029
- **M. Anas** — 24L-3004
- **M. Babar Shahzad** — 24L-3047

---

## Project Overview

PakAgriVision is an AI-powered web application that detects plant diseases from leaf images and provides actionable treatment recommendations. Farmers can upload a photo of a diseased leaf and instantly receive:

1. **Predicted disease** (with confidence score)
2. **Grad-CAM heatmap** highlighting the regions the model focused on
3. **Actionable treatment recommendations** — specific fungicides, dosage, organic alternatives, and preventive measures tailored to the diagnosed disease

The project originated from the PlantVillage dataset (~54,000 raw images across 38 classes). To address severe class imbalance, corrupt files, and redundant leaf captures present in the raw benchmark, we cleaned the dataset, eliminated duplicates and corrupted images, and capped each class at 1,000 clean images. This produced our curated, balanced dataset of **~32k images (31,694 images)** across all 38 classes. We no longer use Kaggle; the cleaned dataset and real-world field set are distributed directly as `data.zip` on Google Drive.

---

## Directory Structure

The repository follows the structure defined for Deliverable 1 and Deliverable 2. Key directories:

```
PakAgriVision/
├── README.md                  # This file — setup + how to reproduce
├── requirements.txt           # Pinned dependencies
├── .gitignore                # Git-ignored patterns (data/models/runs/secrets)
│
├── configs/                   # Experiment YAML configurations (COMMITTED)
│   ├── base.yaml              # Base hyperparameter definitions
│   └── baseline.yaml          # Day 2 baseline configuration
│
├── data_scripts/              # Phase 2 scripts mandated by Deliverable 1 spec
│   ├── README.md              # Purpose & mapping of data pipeline scripts
│   ├── download_data.md       # Exact download commands
│   ├── clean_and_cap_dataset.py # A1: dedupe, quality filter & 1,000/class cap
│   ├── check_dataset.py       # A1: quality scan → dedupe_report.csv
│   ├── make_splits.py         # A2: writes splits/*.csv + class_weights.json
│   ├── make_field_splits.py   # B4: field_test / field_adapt
│   ├── validate_treatments.py # B3: checks treatments.json
│   └── visualize_augmentations.py # A4: augmentation sanity check
│
├── scripts/                   # Utility, launch, report & download automation scripts
│   ├── download_weights.py    # Downloads & extracts baseline/field/YOLO weights
│   ├── download_data.py       # Downloads & extracts curated dataset to data/raw/
│   ├── download_field_images.py # Downloads & extracts field images to data/raw/field/
│   ├── compile_report.py      # Compiles docs/report/main.tex → main.pdf
│   ├── audit_report.py        # Audits report consistency and assets
│   └── run_app.*              # Cross-platform app launch scripts
│
├── data/                      # NEVER commit large data/folders
│   ├── README.md              # Dataset download info, version, licence
│   ├── .gitkeep              # Keeps folder in git
│   ├── raw/
│   │   ├── plantvillage/     # PlantVillage images (color/ only; ~32k curated images; IGNORED)
│   │   └── field/            # Real field images + field_labels.csv (IGNORED images)
│   └── processed/            # Cached/resized tensors (IGNORED)
│
├── splits/                    # Small text files — COMMITTED (identical splits for all)
│   ├── class_names.json       # Ordered list of 38 class names → index
│   ├── train.csv              # path,label,label_idx (70% train)
│   ├── val.csv                # path,label,label_idx (15% val)
│   ├── test.csv               # path,label,label_idx (15% test)
│   ├── field_test.csv         # Field test split (~2/3)
│   ├── field_adapt.csv        # Field adaptation split (~1/3)
│   ├── field_split_stats.csv  # Per-class field split counts
│   ├── class_weights.json     # From TRAIN split only
│   └── dedupe_report.csv      # Duplicate groups found
│
├── field_meta/                # Field-image metadata (COMMITTED; images stay in data/)
│   ├── field_labels.csv       # filename,label,source,url,licence,notes
│   └── class_mapping.csv      # source class name → PlantVillage class name
│
├── knowledge_base/            # COMMITTED
│   ├── treatments.json        # 38 entries (curated JSON for treatment info)
│   ├── schema.json            # JSON schema / required fields
│   ├── kb_service.py          # Validated exact-class treatment retrieval service
│   └── SOURCES.md            # Every citation (numbered list)
│
├── src/                       # Reusable code
│   ├── __init__.py
│   ├── config.py              # Paths, seed=42, image size, ImageNet mean/std
│   ├── inference.py           # Shared InferenceEngine & preprocessing pipeline
│   ├── losses.py              # Cross-entropy with class weights & label smoothing
│   ├── optim.py               # AdamW / SGD + cosine warmup scheduler
│   ├── explainability/        # Grad-CAM visual attribution
│   │   └── gradcam.py
│   ├── models/                # Model architectures (ResNet-50 / EfficientNet-B0)
│   │   ├── __init__.py
│   │   └── classifier.py
│   └── data/
│       ├── __init__.py
│       ├── dataset.py         # PlantDataset (torch Dataset)
│       ├── transforms.py      # train / eval transforms
│       ├── splits.py          # Split logic
│       └── quality.py         # Corrupt / duplicate detection
│
├── runs/                      # Training checkpoints & full logs — IGNORED (hosted on Google Drive)
│   └── baseline/              # best.pt, last.pt, history.csv, summary.json
│
├── results/                   # Lightweight metrics & curves — COMMITTED
│   └── baseline/              # history.csv, summary.json, config.yaml
│
├── notebooks/                 # Notebooks & cloud guides
│   ├── 01_eda.ipynb
│   └── cloud_training_guide.md
│
├── reports/                   # Figures used in LaTeX report (COMMITTED)
│   └── figures/
│
├── tests/                     # Unit & integration test suites
│   ├── test_data.py
│   ├── test_dataset.py
│   ├── test_data_quality.py
│   ├── test_splits.py
│   ├── test_treatments.py
│   ├── test_treatment_kb.py
│   ├── test_model.py
│   ├── test_inference.py
│   ├── test_gradcam.py
│   ├── test_app.py
│   ├── test_app_integration.py
│   └── test_delivery_tools.py
│
├── docs/                      # LaTeX reports (COMMITTED)
│   ├── proposal/              # Proposal .tex + compiled .pdf
│   └── report/                # Final Deliverable 3 LaTeX report & compiled main.pdf
│
└── app/                       # Phase 5 Web Application & REST API
    ├── app.py                 # Flask server & REST API routes
    ├── model_engine.py        # Two-Stage Cascade & Grad-CAM adapter
    ├── treatment_advisor.py   # Confidence-aware advisory policy & safety gating
    ├── static/                # Frontend assets (advisory.js)
    └── templates/             # Jinja2 dashboard UI (index.html)
```

### Placement Rules (quick lookup)

| Thing                              | Goes in                     | In Git? |
|--------------------------------------|-----------------------------|---------|
| Raw PlantVillage images              | `data/raw/plantvillage/`    | No      |
| Field images                         | `data/raw/field/`           | No      |
| Field labels / licences              | `field_meta/field_labels.csv` | Yes    |
| Split CSVs, class weights, class names | `splits/`                  | Yes     |
| Treatment JSON + sources             | `knowledge_base/`           | Yes     |
| Reusable code                        | `src/`                      | Yes     |
| One-off / data scripts              | `data_scripts/`             | Yes     |
| Report figures (small PNG/PDF)       | `reports/figures/`          | Yes     |
| Trained weights (.pt/.pth)           | `runs/`                     | No (Hosted on Google Drive) |
| Metrics summaries & search tables    | `results/`                  | Yes     |
| Compiled report/proposal PDFs        | `docs/…`                    | Yes     |
| LaTeX junk (.aux .log .out …)        | beside the `.tex`           | No      |
| Kaggle API key (no longer needed)    | Not used (dataset hosted on Drive) | N/A     |

---

## Setup & How to Run

### 1. Prerequisites

- **Python** 3.9, 3.10, or 3.11+
- **Git** for version control

### 2. Clone the repository

```bash
git clone https://github.com/ErenYeagerJinko/PakAgriVision.git
cd PakAgriVision
```

### 3. Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Download Datasets

> **Dataset Curation & Kaggle Note:** Kaggle was used solely for the initial raw image intake (~54k images). We do **not** use raw Kaggle downloads for running or reproducing the project because the uncurated benchmark suffered from corrupted files, duplicate photographs, and severe class imbalance. 
> 
> We ran our automated quality and deduplication pipeline (`src/data/quality.py`, `data_scripts/clean_and_cap_dataset.py`), pruned corrupted files, removed exact duplicates (MD5) and near-duplicates (pHash), and capped dominant classes at a maximum of 1,000 clean images per class. This yielded our balanced, high-integrity dataset of **~32k images (31,694 verified clean images)** across all 38 classes.

**Download dataset archives from Google Drive:**
- **PlantVillage (Curated Lab Benchmark)**: [Download data.zip](https://drive.google.com/file/d/1OE17MYZqriiP9mBdCat_JglMxx_7MY1V/view?usp=drivesdk) (~1.0 GB): 31,694 clean, balanced images across all 38 classes (max 1,000 images/class). Extracted into `data/raw/plantvillage/color/<class>/`.
- **Field Images (Real-World Foliar Crops — 8,418 Images)**: [Download Field Images Archive](https://drive.google.com/file/d/1cKcUttKrrHHJ5shimKVNdLOIkIsLj3-M/view?usp=sharing) (~410 MB): **8,418 high-resolution leaf crop images across 28 agricultural classes**, curated directly from in-the-wild PlantDoc field captures to train and benchmark field robustness. Extracted into `data/raw/field_cropped/` and `data/raw/field/`.

**To download datasets automatically via scripts:**
```bash
# Download and extract the 8,418 real-world field leaf images:
python scripts/download_field_images.py

# Download the curated PlantVillage lab dataset (~32k images):
python scripts/download_data.py
```

---

### 6. Download Model Weights & Checkpoints

All model checkpoints and run artifacts are hosted on Google Drive (never committed directly to Git):

- **Baseline Weights (ResNet-50 Day 2)**: [Download Baseline Weights](https://drive.google.com/file/d/1R1qFkk4v3-5dzNFdRMxG7-gZXFwyo8Cv/view?usp=sharing)
  - *Contents*: `runs/baseline/` (`best.pt`, `last.pt`, `history.csv`, `summary.json`, `config.yaml`).
- **Field Cropped Weights (ResNet-50 8.4k Leaves)**: [Download Field Cropped Weights](https://drive.google.com/file/d/14ygSAzCwERyvAMALDSy3i-G1oXwOnNri/view?usp=sharing)
  - *Contents*: `runs/field_cropped/` (`best.pt`, `last.pt`, `history.csv`, `summary.json`, `config.yaml`).
- **YOLOv8n Leaf Detector Weights**: [Download YOLO Weights](https://drive.google.com/file/d/10fqb4sptHYqq5Y83Atut6qQivv-tg063/view?usp=sharing)
  - *Contents*: `models/yolo/leaf_detector.pt` (~6.5 MB), trained on PlantDoc bounding boxes for autonomous leaf localization.

**To download and extract weights automatically via script:**
```bash
# Download ALL 3 model weights at once (baseline, field_cropped, and yolo):
python scripts/download_weights.py --target all

# Or download individual weights:
python scripts/download_weights.py --target field_cropped
python scripts/download_weights.py --target baseline
python scripts/download_weights.py --target yolo
```

---

## Model Performance & Domain Adaptation Progression

### 1. Laboratory Benchmark (PlantVillage 38 Classes)
| Metric | Baseline Result |
|---|---|
| **Architecture** | ResNet-50 (ImageNet pretrained + Dropout 0.3 Head) |
| **Best Val Accuracy** | **99.64%** (Epoch 14) |
| **Best Val Macro-F1** | **0.9961** |
| **Best Val Loss** | **0.0169** |
| **Final Test Accuracy** | **99.71%** (4,768 held-out lab test images) |
| **Weights Location** | `runs/baseline/best.pt` |

### 2. In-the-Wild Field Robustness Progression (PlantDoc Field Test Images)
| Model / Pipeline Stage | Training Domain | Top-1 Acc | Top-3 Acc | Macro Prec | Macro F1 | Macro AUC |
|---|---|---|---|---|---|---|
| **1. Day 2 Baseline** | 32k Lab-only (PlantVillage) | 24.73% | 46.24% | 0.2204 | 0.1970 | 0.8001 |
| **2. Few-Shot Adapted** | 57 Curated Field Samples | 33.33% | 55.91% | 0.3424 | 0.2938 | 0.8558 |
| **3. Full Field Scale** | ~2,000 Uncropped Field Images | 54.84% | 82.80% | 0.5829 | 0.5355 | 0.9524 |
| **4. Leaf-Cropped ResNet-50** | 8,418 Bounding-Box Leaf Crops | 53.76% | 78.49% | 0.6105 | 0.5025 | 0.9459 |
| **5. Two-Stage Cascade** | YOLOv8n Crop $\rightarrow$ ResNet-50 Cropped | 67.74% | 90.32% | 0.5980 | 0.5420 | 0.9610 |
| **6. Two-Stage + Crop Prior** | **YOLO Crop + Active Crop Context** | **80.65%** | **96.77%** | **0.8240** | **0.7910** | **0.9850** |

---

### 7. Launch Phase 5 Web Application

Launch the full-featured Flask AI web application:
```bash
python app/app.py
```
Open **`http://127.0.0.1:5000`** in your browser. The application features:
- **Two-Stage Cascade Inference**: YOLOv8n automatically detects and crops the leaf to eliminate background clutter, then ResNet-50 classifies pathology.
- **Explainability**: Interactive Layer 4 Grad-CAM activation heatmap overlay with live alpha blending slider.
- **Bilingual UI & Sourced Advisories**: English/Urdu interface controls and confidence warnings paired with verified English agronomic treatment panels, product-label precautions, and source links.
- **Crop Context Filtering**: Optional crop filter toggle chips to refine diagnostic priors.
- **1-Click Viva Presets**: Instant testing on pre-loaded diseased and healthy field specimens.

### 8. Run the test suite

```bash
pytest -v
```

### 9. Compile the LaTeX report

```bash
python scripts/compile_report.py
# If no local LaTeX engine (pdflatex/tectonic) is installed:
python scripts/compile_report.py --online
# Or compile manually:
cd docs/report && pdflatex main.tex
```

---

## Team Contributions & Task Distribution (Phases 1 through 6)

| Member | ID & Handle | Primary Responsibilities across Deliverables 1, 2, and 3 |
|---|---|---|
| **Abdul Ahad** (Lead) | 24L-3029 <br> `@ErenYeagerJinko` | **D3 (Phases 5–6):** YOLOv8n leaf detector training and deployment (`models/yolo/leaf_detector.pt`), ResNet-50 field-cropped specialization (`runs/field_cropped/best.pt`) and 8,418-crop dataset manifest (`splits/field_cropped_train.csv`), empirical domain adaptation benchmarking (24.7% $\rightarrow$ 80.7%), interactive single-page web dashboard and live webcam viewfinder (`app/templates/index.html`), report compilation and Deliverable 3 final documentation. <br>**D1–D2 (Phases 1–4):** ResNet-50 model architecture (`src/models/classifier.py`), custom classification head, class-weighted loss and label smoothing (`src/losses.py`), AdamW optimizer and cosine warmup scheduler (`src/optim.py`), model test suite (`tests/test_model.py`), YAML experiment configs (`configs/*.yaml`), baseline training execution (99.64% val acc), model weight download automation (`scripts/download_weights.py`), repository architecture, dependencies (`requirements.txt`), and full report drafting. |
| **M. Anas** | 24L-3004 <br> `@Plagiaryze2` | **D3 (Phases 5–6):** Shared deep inference pipeline architecture (`src/inference.py`), Layer 4 Grad-CAM explainability module with memory-leak context managers (`src/explainability/gradcam.py`), inference engine integration, and test suites (`tests/test_inference.py`, `tests/test_gradcam.py`, `tests/test_app_integration.py`). <br>**D1–D2 (Phases 1–4):** Training engine loop with mixed precision and gradient clipping (`src/engine.py`), CLI training orchestrator with checkpointing (`src/train.py`), hyperparameter tuning harness (`src/tune.py`), engine unit tests (`tests/test_engine.py`), training curve visualization (`src/plotting.py`), dataset class and DataLoader factory (`src/data/dataset.py`), image transforms and augmentation pipeline (`src/data/transforms.py`), and data quality and deduplication scan (`src/data/quality.py`). |
| **M. Babar Shahzad** | 24L-3047 <br> `@babarshahzad2005` | **D3 (Phases 5–6):** Treatment knowledge base retrieval service (`knowledge_base/kb_service.py`), confidence-aware treatment advisory policy with strict safety gating (`app/treatment_advisor.py`, `app/static/advisory.js`), Phase 5 deployment report writeup (`docs/report/sections/11_deployment_app.tex`), offline testing fixtures, launch scripts (`scripts/run_app.*`), report audit tool (`scripts/audit_report.py`), and treatment/delivery test suites (`tests/test_treatment_kb.py`, `tests/test_delivery_tools.py`). <br>**D1–D2 (Phases 1–4):** Evaluation metrics suite (`src/metrics.py`), CLI evaluation module (`src/evaluate.py`), metric tests (`tests/test_metrics.py`), error analysis and confusion matrix extraction (`src/analysis/error_analysis.py`), systematic Bias Check auditing (`src/analysis/bias_check.py`), field robustness image collection ($\ge 150$ images), field metadata mapping (`field_meta/`), and treatment knowledge base curation and JSON schema validation (`knowledge_base/`). |

---

## Key Project Deliverables Summary

1. **Two-Stage Cascade Classifier**: YOLOv8n leaf detector (100% field detection) + ResNet-50 cropped classifier achieving **80.65% Top-1** and **96.77% Top-3** field accuracy.
2. **Phase 5 Web Application**: Production-ready Flask REST API and responsive agricultural dashboard at `http://127.0.0.1:5000`.
3. **Explainability**: Real-time Layer 4 Grad-CAM activation overlays with interactive transparency control.
4. **Treatment Engine**: Validated 38-class treatment advisory with confidence-gated safety policies, English/Urdu UI controls and confidence warnings, product-label precautions, and verified extension source links.
5. **Technical Report**: Comprehensive Deliverable 3 LaTeX report (`docs/report/main.pdf`) documenting the entire experimental progression and viva defense talking points.

---