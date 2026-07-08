# ClinicalX

**AI-powered chest X-ray analysis — built with Flask, TorchXRayVision, Grad-CAM, and PSPNet segmentation.**

Upload a chest X-ray (JPG, PNG, or DICOM) and get:
- Classification across 18 pathologies using DenseNet121
- Grad-CAM heatmap showing what the model focused on
- Anatomical segmentation of 14 structures (lungs, heart, aorta, spine, and more)
- A downloadable PDF report with everything included

---

## What it looks like

> Screenshots coming soon — run the project locally and upload a chest X-ray to see the full UI.

---

## Features

- **18-pathology classification** using DenseNet121 with sigmoid activation (multi-label, not softmax)
- **4 pretrained weight sets** — trained on NIH, CheXpert, MIMIC-CXR, and all combined — selectable per analysis
- **Grad-CAM heatmaps** overlaid on the original X-ray with a JET colormap
- **Anatomical segmentation** via PSPNet (ChestX-Det) — draws contour overlays for 14 structures
- **DICOM support** — reads raw DICOM pixel arrays and strips all PHI metadata before processing
- **DICOM metadata viewer** — shows non-PHI technical tags (modality, KVP, pixel spacing, etc.)
- **Multi-model comparison** — run one image through all 4 weight sets side by side
- **Batch processing** — up to 10 files per request with CSV export
- **PDF report** — original image + heatmap + segmentation + all pathology scores + metadata
- **Clinical alert banner** — highlighted warning when top prediction confidence exceeds 60%
- **Session history** — last 10 analyses in memory with thumbnails
- **Dark clinical UI** with 4 tabs: Analyse · Compare Models · Batch · History

---

## How it works

### Classification

The model is **DenseNet-121** from [TorchXRayVision](https://github.com/mlmed/torchxrayvision). DenseNet uses dense connections where every layer receives feature maps from all previous layers — this prevents vanishing gradients and enables feature reuse, which matters a lot when the differences between pathologies are subtle texture changes in a grayscale image.

Input normalization pipeline:
```
raw pixel [0,1]
  → ×255
  → xrv.datasets.normalize(img, 255)   # maps to [-1024, 1024]
  → XRayResizer(224)                    # crops/resizes to 224×224
  → unsqueeze(0)                        # adds batch dim → (1, 1, 224, 224)
```

The model outputs one logit per pathology. `torch.sigmoid()` converts each independently to `[0, 1]`. Sigmoid is used here — not softmax — because a patient can have multiple pathologies simultaneously. Softmax would force them to compete.

**4 available weight sets:**

| ID | Trained on | Notes |
|---|---|---|
| `all` | NIH + CheXpert + MIMIC-CXR + PadChest | Best general purpose, default |
| `chex` | Stanford CheXpert (224k images) | Strong on Cardiomegaly, Effusion |
| `nih` | NIH ChestX-ray14 (112k images) | Classic 14-class benchmark |
| `mimic_nb` | MIMIC-CXR with NegBio labeller | Strong on Consolidation, Lung Opacity |

### Grad-CAM

Grad-CAM backpropagates the gradient of the top predicted class score to the last convolutional layer of the DenseNet (`features[-1]`). Spatially averaging these gradients gives per-channel importance weights. A weighted sum of the feature maps produces a heatmap — after ReLU and resizing, it gets a JET colormap and is blended 50/50 with the original X-ray.

One implementation detail that matters: the `GradCAM` object must wrap the **outer** xrv model, not the inner `model.model` backbone. Wrapping only the backbone means the tensor runs through a different computation graph during Grad-CAM than during normal inference — no gradients get captured and the heatmap is identical for every image regardless of input.

### Segmentation

**PSPNet** (Pyramid Scene Parsing Network) from TorchXRayVision's baseline models, trained on the ChestX-Det dataset. The pyramid pooling module aggregates spatial context at four scales simultaneously (1×1, 2×2, 3×3, 6×6) so the model understands both the global chest layout and precise local boundaries.

Output is a `(1, 14, H, W)` probability map — one channel per anatomical structure. We threshold each channel, find contours with OpenCV, and draw them as colour-coded outlines on the original X-ray. Contours rather than filled masks — so the underlying radiograph texture stays visible underneath.

14 structures detected: Left Lung, Right Lung, Heart, Aorta, Left/Right Clavicle, Left/Right Scapula, Left/Right Hilus Pulmonis, Facies Diaphragmatica, Mediastinum, Weasand (trachea), Spine.

Segmentation weights (~80 MB) are downloaded automatically from GitHub on the first request and cached permanently after that.

---

## Project structure

```
clinicalx/
├── app.py                  # Flask app — all routes, models, PDF generation
├── requirements.txt
├── .gitignore
├── templates/
│   └── index.html          # 4-tab dark clinical UI
├── static/
│   ├── css/style.css
│   └── js/script.js
└── uploads/                # Temp uploaded files (gitignored)
```

---

## Running locally

**Requirements:** Python 3.9 or 3.10

```bash
# 1. Clone
git clone https://github.com/byte-Shubham/clinicalx-.git
cd clinicalx-

# 2. Create virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

**First run:** DenseNet121 weights (~100 MB) download automatically on startup.
**First segmentation:** PSPNet weights (~80 MB) download on the first "Run Segmentation" click.
Both are cached after the first download — no re-download on subsequent runs.

---

## API

| Endpoint | Method | Description |
|---|---|---|
| `/api/upload` | POST | Single image — fields: `file`, `model_id` |
| `/api/segment` | POST | Segmentation — fields: `file`, `threshold`, `structures` |
| `/api/batch` | POST | Up to 10 files — fields: `files[]`, `model_id` |
| `/api/compare` | POST | All 4 models on one image — field: `file` |
| `/api/report` | POST | PDF download — body: JSON from `/api/upload` |
| `/api/history` | GET | Last 10 analyses |
| `/api/history/clear` | POST | Clear history |
| `/api/models` | GET | Available classification models |
| `/api/seg_structures` | GET | Segmentation structures + colours |
| `/api/health` | GET | Server status + loaded models |
| `/api/docs` | GET | Full endpoint listing |

---

## DICOM de-identification

Before any DICOM file touches the model, the following PHI tags are stripped and replaced:

```
(0010,0010) Patient Name        → "ANONYMOUS"
(0010,0020) Patient ID          → "ANON-<random-uuid>"
(0010,0030) Patient Birth Date  → ""
(0010,0040) Patient Sex         → ""
(0008,0080) Institution Name    → ""
(0008,0090) Referring Physician → ""
(0008,0020) Study Date          → ""
(0008,0050) Accession Number    → ""
(0010,1010) Patient Age         → ""
(0010,1030) Patient Weight      → ""
```

Study, Series, and SOP Instance UIDs are replaced with freshly generated anonymous UIDs.
`PatientIdentityRemoved = YES` is set per DICOM PS3.15 Basic Profile.

---

## Stack

| | |
|---|---|
| Web framework | Flask 2.3.2 |
| Classification | TorchXRayVision 1.4.0 — DenseNet121 |
| Explainability | grad-cam 1.4.8 (pytorch-grad-cam) |
| Segmentation | TorchXRayVision PSPNet — ChestX-Det |
| Deep learning | PyTorch 2.0.1 · TorchVision 0.15.2 |
| DICOM | pydicom 2.4.0 |
| Image processing | OpenCV 4.8.0 · Pillow 10.0.0 · scikit-image 0.21.0 |
| PDF | ReportLab 4.0.4 |
| Frontend | Vanilla JS · CSS custom properties |
| Python | 3.9 / 3.10 |

---

## Disclaimer

For research and educational purposes only. Not a substitute for clinical diagnosis. The models were trained on public datasets and have not been validated for clinical deployment. Do not use results for medical decision-making without review by a qualified radiologist.

---

Built by [Shubham](https://github.com/byte-Shubham) · IIT Patna
