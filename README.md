# ClinicalX — AI Clinical X-Ray Analysis Service

> **Flask · TorchXRayVision · DenseNet121 · Grad-CAM · PSPNet Segmentation · ReportLab**

A full-stack medical imaging web service that classifies chest X-ray pathologies, generates explainable Grad-CAM heatmaps, performs anatomical structure segmentation, and produces downloadable PDF reports — all in a dark clinical UI.

---

## Table of Contents

- [Demo](#demo)
- [Features](#features)
- [Architecture Overview](#architecture-overview)
- [Models](#models)
  - [Classification — DenseNet121](#classification--densenet121)
  - [Explainability — Grad-CAM](#explainability--grad-cam)
  - [Segmentation — PSPNet](#segmentation--pspnet)
- [Project Structure](#project-structure)
- [Installation & Running](#installation--running)
- [API Reference](#api-reference)
- [UI Tabs](#ui-tabs)
- [DICOM Support & De-identification](#dicom-support--de-identification)
- [PDF Report](#pdf-report)
- [Tech Stack](#tech-stack)
- [Disclaimer](#disclaimer)

---

## Demo

| Original X-Ray | Grad-CAM Heatmap | Segmentation Overlay |
|:-:|:-:|:-:|
| ![original](docs/original.png) | ![heatmap](docs/heatmap.png) | ![seg](docs/seg.png) |

> Screenshots from the live web UI running locally.

---

## Features

| Feature | Details |
|---|---|
| **18-Pathology Classification** | DenseNet121 with sigmoid activation (multi-label) |
| **4 Model Weight Sets** | all · chex · nih · mimic_nb — selectable per analysis |
| **Grad-CAM Heatmaps** | Gradient-weighted Class Activation Maps, top predicted class |
| **Anatomical Segmentation** | PSPNet — 14 anatomical structures with contour overlays |
| **DICOM Support** | Full DICOM read + PHI de-identification (HIPAA Safe Harbor) |
| **DICOM Metadata Viewer** | Non-PHI technical tags displayed in the UI |
| **Multi-Model Comparison** | Run one image through all 4 models side by side |
| **Batch Processing** | Up to 10 files per request, CSV export |
| **PDF Report** | Original + heatmap + segmentation + all scores + metadata |
| **Alert Banner** | Clinical warning at ≥ 60% confidence |
| **Session History** | Last 10 analyses in-memory with thumbnails |
| **Dark Clinical UI** | 4-tab interface — Analyse · Compare · Batch · History |

---

## Architecture Overview

```
                    ┌──────────────────────────────────┐
                    │         ClinicalX Flask App       │
                    └──────────────┬───────────────────┘
                                   │
          ┌────────────────────────┼────────────────────────┐
          │                        │                         │
   ┌──────▼──────┐        ┌────────▼───────┐       ┌────────▼────────┐
   │   /api/     │        │  Classification │       │  Segmentation   │
   │   upload    │        │  DenseNet121    │       │  PSPNet         │
   │   batch     │        │  (4 models)     │       │  ChestX-Det     │
   │   compare   │        │                 │       │  14 structures  │
   └──────┬──────┘        └────────┬───────┘       └────────┬────────┘
          │                        │                         │
   ┌──────▼──────┐        ┌────────▼───────┐       ┌────────▼────────┐
   │  DICOM      │        │  Grad-CAM       │       │  Contour        │
   │  de-id      │        │  Heatmap        │       │  Overlay        │
   │  + metadata │        │  (last conv     │       │  + Coverage %   │
   │  extraction │        │   layer)        │       │                 │
   └──────┬──────┘        └────────┬───────┘       └────────┬────────┘
          │                        │                         │
          └────────────────────────▼─────────────────────────┘
                                   │
                        ┌──────────▼─────────┐
                        │   JSON Response     │
                        │   base64 images     │
                        │   predictions dict  │
                        │   timings           │
                        └──────────┬──────────┘
                                   │
                        ┌──────────▼─────────┐
                        │   Dark Clinical UI  │
                        │   + PDF Report      │
                        └─────────────────────┘
```

---

## Models

### Classification — DenseNet121

**Architecture:** DenseNet-121 (Densely Connected Convolutional Network).
Each layer receives feature maps from **all** previous layers via dense connections.
This prevents vanishing gradients and maximises feature reuse — critical for detecting subtle texture differences in radiographs.

**Input tensor:** `(1, 1, 224, 224)` — float32, range `[-1024, 1024]`
The normalization pipeline:
```
raw pixel [0,1]  →  ×255  →  xrv.datasets.normalize(img, 255)  →  [-1024, 1024]
                          →  XRayResizer(224)  →  (1, 224, 224)
                          →  unsqueeze(0)      →  (1, 1, 224, 224)
```

**Output:** 18 raw logits → `torch.sigmoid()` → 18 independent probabilities `[0, 1]`

> **Why sigmoid and not softmax?**
> Softmax forces all outputs to sum to 1 — correct only for mutually exclusive classes.
> Chest pathologies are **multi-label**: a patient can simultaneously have Effusion, Atelectasis,
> and Cardiomegaly. Sigmoid treats each pathology independently.

**Available weight sets:**

| ID | Weights key | Training data | Pathology strengths |
|---|---|---|---|
| `all` | `densenet121-res224-all` | NIH + CheXpert + MIMIC-CXR + PadChest | Best general purpose |
| `chex` | `densenet121-res224-chex` | Stanford CheXpert (224k images) | Cardiomegaly, Pleural Effusion |
| `nih` | `densenet121-res224-nih` | NIH ChestX-ray14 (112k images) | Classic 14-class benchmark |
| `mimic_nb` | `densenet121-res224-mimic_nb` | MIMIC-CXR with NegBio labeller | Consolidation, Lung Opacity |

**18 detectable pathologies:**
```
Atelectasis · Consolidation · Infiltration · Pneumothorax · Edema
Emphysema · Fibrosis · Effusion · Pneumonia · Pleural Thickening
Cardiomegaly · Nodule · Mass · Hernia · Lung Lesion · Lung Opacity
Enlarged Cardiomediastinum · Fracture
```
> Exact pathology set varies slightly between weight sets as each dataset uses different label schemas.

---

### Explainability — Grad-CAM

**Paper:** Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization* (ICCV 2017)

**How it works:**
1. Forward pass → get logit for the top predicted class
2. Backpropagate gradient of that logit to the **last convolutional layer** (`features[-1]`)
3. Spatial average of gradients → per-channel importance weights
4. Weighted sum of feature maps → raw CAM
5. ReLU (keep only positive activations)
6. Resize to 224×224 → JET colormap → blend 50/50 with original X-ray

**Target layer:** `model.model.features[-1]` — the BatchNorm layer after DenseBlock-4.
This is the deepest layer before the classifier head, giving the highest semantic resolution.

**Critical implementation note:**
The `GradCAM` object must wrap the **outer** xrv model wrapper, not the inner `model.model` backbone.
Wrapping only the backbone means the forward pass during Grad-CAM runs through a different graph
than the outer wrapper — no gradients are captured → identical zero heatmap for every image.

---

### Segmentation — PSPNet

**Architecture:** PSPNet (Pyramid Scene Parsing Network) with ResNet-50 backbone.

**Pyramid Pooling Module:** aggregates spatial context at 4 scales simultaneously:
- 1×1 global average pool → full image context
- 2×2 pool → quadrant-level context
- 3×3 pool → nine-region context
- 6×6 pool → fine-grained context

These four scale representations are concatenated with the original feature map before the final prediction, allowing the model to understand both the global structure (where is the left lung relative to the right lung?) and local detail (exact lung boundary).

**Training data:** ChestX-Det dataset — 3,578 chest X-rays with pixel-level annotations.

**Input:** same `(1, 1, 224, 224)` tensor in `[-1024, 1024]`
The model internally converts: `(x + 1024) / 2048 → [0,1]` then applies ImageNet normalization.

**Output:** `(1, 14, H, W)` sigmoid probability maps — one channel per anatomical structure.

**14 anatomical structures + clinical significance:**

| Structure | Clinical Use |
|---|---|
| Left Lung / Right Lung | Primary pathology localisation |
| Heart | Cardiomegaly, pericardial effusion |
| Aorta | Aortic dilation, aneurysm, tortuosity |
| Left / Right Clavicle | Fractures, positioning check |
| Left / Right Scapula | Bone lesions, fractures |
| Left / Right Hilus Pulmonis | Hilar lymphadenopathy, vascular prominence |
| Facies Diaphragmatica | Diaphragm elevation, sub-phrenic pathology |
| Mediastinum | Widening, masses, lymphadenopathy |
| Weasand (Trachea) | Deviation, narrowing, foreign body |
| Spine | Scoliosis, compression fractures, degenerative disease |

**Overlay technique:** Contours (not filled masks) are drawn using `cv2.findContours`.
A very light alpha fill (8% opacity) is added only for Left Lung, Right Lung, and Heart
to make them easier to identify without obscuring the underlying radiograph texture.

**Weights:** ~80 MB, auto-downloaded from GitHub on the **first** `/api/segment` call.
Cached permanently in torchxrayvision's local cache directory.
All subsequent calls use the local cached weights — no re-download.

---

## Project Structure

```
clinicalx/
│
├── app.py                      # Flask application — all routes + model logic
│   ├── deidentify_dicom()      # HIPAA PHI stripping + pixel extraction
│   ├── extract_dicom_metadata()# Non-PHI technical metadata for UI display
│   ├── normalize_image()       # [0,1] → [-1024,1024] tensor pipeline
│   ├── load_model()            # DenseNet lazy loader with cache
│   ├── load_seg_model()        # PSPNet lazy loader (first call downloads weights)
│   ├── get_predictions()       # sigmoid inference → sorted predictions dict
│   ├── generate_gradcam_heatmap() # Grad-CAM → JET colormap blend
│   ├── generate_segmentation_overlay() # PSPNet → contour drawing → coverage %
│   ├── run_analysis()          # Combined classify + Grad-CAM pipeline
│   ├── generate_pdf_report()   # ReportLab A4 PDF with all results
│   │
│   ├── POST /api/upload        # Single image analysis
│   ├── POST /api/segment       # Anatomical segmentation (separate/lazy)
│   ├── POST /api/batch         # Up to 10 files
│   ├── POST /api/compare       # All 4 models on one image
│   ├── POST /api/report        # PDF download
│   ├── GET  /api/history       # Last 10 analyses
│   ├── GET  /api/models        # Available model list
│   ├── GET  /api/seg_structures# Segmentation structure list + colours
│   └── GET  /api/health        # Server + model status
│
├── templates/
│   └── index.html              # 4-tab dark clinical UI
│
├── static/
│   ├── css/style.css           # Dark theme + all component styles
│   └── js/script.js            # Tab routing + upload + seg + PDF logic
│
├── uploads/                    # Temporary uploaded files (gitignored)
├── requirements.txt
└── .gitignore
```

---

## Installation & Running

### Prerequisites
- Python 3.9 or 3.10
- pip
- (Optional) CUDA GPU for faster inference — CPU works fine

### Step 1 — Clone the repository

```bash
git clone https://github.com/byte-Shubham/clinicalx.git
cd clinicalx
```

### Step 2 — Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> First install takes 3–5 minutes. PyTorch (~800 MB) and TorchXRayVision are the largest packages.

### Step 4 — Run the server

```bash
python app.py
```

Expected output:
```
======================================================================
🏥  ClinicalX v2.1 — AI X-Ray Analysis + Segmentation
======================================================================
  Classification : DenseNet121 (all / chex / nih / mimic_nb)
  Explainability : Grad-CAM (last conv layer, outer model)
  Segmentation   : PSPNet — ChestX-Det (14 anatomical structures)
  PDF Reports    : ReportLab (images + table + metadata)
  History        : In-memory deque (last 10 analyses)
  Batch          : Up to 10 files per request
======================================================================

🔄 Loading primary classification model...

✅ Ready  →  http://127.0.0.1:5000
```

### Step 5 — Open in browser

```
http://127.0.0.1:5000
```

### Notes on first run

| What happens | When |
|---|---|
| DenseNet121-all weights (~100 MB) download | First `python app.py` |
| PSPNet segmentation weights (~80 MB) download | First time you click "Run Segmentation" |
| All subsequent runs | Use cached weights, no download |

---

## API Reference

All endpoints return JSON unless noted.

### `POST /api/upload`
Analyse a single X-ray image.

**Form fields:**
| Field | Type | Required | Description |
|---|---|---|---|
| `file` | file | ✅ | JPG / PNG / DICOM, max 50 MB |
| `model_id` | string | ❌ | `all` (default) · `chex` · `nih` · `mimic_nb` |

**Response:**
```json
{
  "success": true,
  "filename": "chest.dcm",
  "file_type": ".dcm",
  "model_id": "all",
  "model_label": "All Datasets",
  "predictions": { "Effusion": 0.7231, "Atelectasis": 0.4102, ... },
  "top_class": "Effusion",
  "top_confidence": 0.7231,
  "alert": { "level": "high", "message": "High confidence detection: Effusion at 72.3%" },
  "timings": { "preprocess_ms": 45.2, "inference_ms": 312.8, "total_ms": 401.5 },
  "original_image": "data:image/png;base64,...",
  "heatmap": "data:image/png;base64,...",
  "dicom_metadata": { "Modality": "CR", "Rows": "2048", ... },
  "timestamp": "2025-06-19 13:45:22"
}
```

---

### `POST /api/segment`
Run anatomical segmentation on an image.
Called separately from `/api/upload` so the main results appear immediately
without waiting for PSPNet weight download on first use (~80 MB).

**Form fields:**
| Field | Type | Required | Description |
|---|---|---|---|
| `file` | file | ✅ | Same file as uploaded |
| `model_id` | string | ❌ | Model used for normalization |
| `threshold` | float | ❌ | Pixel confidence cutoff, default `0.5` |
| `structures` | string | ❌ | Comma-separated structure names to draw, default all |

**Response:**
```json
{
  "success": true,
  "segmentation_image": "data:image/png;base64,...",
  "seg_data": {
    "Left Lung": 18.4, "Right Lung": 17.9,
    "Heart": 8.2, "Spine": 3.1, ...
  },
  "seg_ms": 1240.3,
  "threshold": 0.5,
  "color_map": { "Left Lung": "rgb(50,205,50)", ... },
  "structures": ["Left Clavicle", "Right Clavicle", ...]
}
```

---

### `POST /api/batch`
Analyse up to 10 files in one request.

**Form fields:**
| Field | Type | Description |
|---|---|---|
| `files` | file[] | Up to 10 JPG / PNG / DICOM files |
| `model_id` | string | Model to use for all files |

---

### `POST /api/compare`
Run one image through all 4 model weight sets simultaneously.

**Form fields:**
| Field | Type | Description |
|---|---|---|
| `file` | file | Single X-ray image |
| `model_ids` | string[] | Optional subset, default all 4 |

---

### `POST /api/report`
Generate and download a PDF report.

**Body:** JSON — the full response object from `/api/upload`
(plus optional `segmentation_image` and `seg_data` fields)

**Response:** `application/pdf` file download

---

### `GET /api/history`
Returns the last 10 analyses from the current server session.

### `POST /api/history/clear`
Clears the in-memory history.

### `GET /api/models`
Returns available classification models with labels and descriptions.

### `GET /api/seg_structures`
Returns the list of 14 segmentation structures and their display colours.

### `GET /api/health`
Returns server status, loaded model list, and history count.

### `GET /api/docs`
Returns a plain JSON listing of all available endpoints.

---

## UI Tabs

### Analyse
Single image analysis. Select one of the 4 model weight sets, upload a JPG/PNG/DICOM,
and get the classification results, Grad-CAM heatmap, and a "Run Segmentation" button.

- **Side by Side** — original X-ray next to Grad-CAM heatmap
- **Overlay mode** — heatmap blended over original with opacity slider
- **Segmentation panel** — anatomical contours with per-structure coverage %
- **Structure filter** — toggle individual structures on/off before re-running
- **Threshold slider** — adjust per-pixel confidence cutoff for segmentation
- **Download PDF Report** — full report including all visualisations

### Compare Models
Upload one image, run it through all 4 weight sets simultaneously.
Shows heatmaps and top predictions side-by-side — useful for understanding
how training distribution affects model outputs.

### Batch
Upload up to 10 files at once. Get a results table with alert levels and preview
thumbnails. Export all results as CSV.

### History
Last 10 analyses from the current session. Shows filename, model used, timestamp,
top prediction, and confidence. Refresh or clear buttons.

---

## DICOM Support & De-identification

DICOM (Digital Imaging and Communications in Medicine) is the standard file format
used by clinical radiology systems. DICOM files contain both pixel data and
extensive metadata including patient-identifiable information (PHI).

**PHI tags stripped before any processing:**

| Tag | Field |
|---|---|
| `(0010,0010)` | Patient Name |
| `(0010,0020)` | Patient ID |
| `(0010,0030)` | Patient Birth Date |
| `(0010,0040)` | Patient Sex |
| `(0008,0080)` | Institution Name |
| `(0008,0090)` | Referring Physician Name |
| `(0008,0020)` | Study Date |
| `(0008,0050)` | Accession Number |
| `(0010,1010)` | Patient Age |
| `(0010,1030)` | Patient Weight |

UIDs (Study, Series, SOP) are replaced with newly generated anonymous UIDs.
`PatientIdentityRemoved = YES` is set per DICOM PS3.15 Basic Profile.

**Non-PHI metadata displayed in UI:**
Modality, Manufacturer, KVP, Exposure, Pixel Spacing, Rows, Columns,
Bits Allocated, Body Part Examined, View Position, Study/Series Description.

---

## PDF Report

Generated with **ReportLab** (pure Python, no browser dependency).

Each report includes:
- Header bar with report title and generation timestamp
- File metadata (filename, model used, file type)
- Alert banner (red if confidence ≥ 60%, teal otherwise)
- Original X-ray image
- Grad-CAM heatmap image
- Segmentation overlay image (if segmentation was run)
- Anatomical coverage table (if segmentation was run)
- Processing timings (preprocess / inference / total)
- Full pathology predictions table (all 18 pathologies, sorted by confidence)
- DICOM technical metadata table (if DICOM file)
- Disclaimer footer

---

## Tech Stack

| Component | Technology |
|---|---|
| Web framework | Flask 2.3.2 |
| Classification | TorchXRayVision 1.4.0 — DenseNet121 |
| Explainability | pytorch-grad-cam (grad-cam 1.4.8) |
| Segmentation | TorchXRayVision PSPNet — ChestX-Det |
| Deep learning | PyTorch 2.0.1 + TorchVision 0.15.2 |
| DICOM | pydicom 2.4.0 |
| Image processing | OpenCV 4.8.0 · Pillow 10.0.0 · scikit-image 0.21.0 |
| PDF generation | ReportLab 4.0.4 |
| Frontend | Vanilla JS · CSS custom properties · Google Fonts |
| Python | 3.9 / 3.10 |

---

## Disclaimer

> This project is for **research and educational purposes only**.
> Results must not be used for clinical decision-making without expert review by a
> qualified radiologist or clinician.
> The models were trained on public datasets and have not been validated for clinical use.
> ClinicalX is not a medical device and is not approved for diagnostic use.

---

## Author

**Shubham** 
GitHub: [@byte-Shubham](https://github.com/byte-Shubham)
