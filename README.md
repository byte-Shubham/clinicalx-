# ClinicalX

AI-powered chest X-ray analysis built with Flask and TorchXRayVision.

Upload a chest X-ray — JPG, PNG, or DICOM — and the system runs it through a DenseNet121 classifier to detect 18 pathologies, generates a Grad-CAM heatmap showing what the model focused on, segments 14 anatomical structures using PSPNet, and produces a downloadable PDF report with everything included.

**Live at:** https://github.com/byte-Shubham/clinicalx-

---

## What's inside

```
clinicalx/
├── app.py                  # Flask backend — all routes, models, PDF generation
├── requirements.txt
├── .gitignore
├── README.md
├── templates/
│   └── index.html          # 4-tab UI
├── static/
│   ├── css/style.css       # Dark clinical theme
│   └── js/script.js        # All tab logic — Analyse, Compare, Batch, History
└── uploads/                # Temp files (gitignored)
```

---

## Running locally

**Python 3.9 or 3.10 required.**

```bash
# Clone
git clone https://github.com/byte-Shubham/clinicalx-.git
cd clinicalx-

# Create virtual environment
python -m venv venv

# Activate — Windows
venv\Scripts\activate

# Activate — macOS / Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

On first startup, DenseNet121 weights (~100 MB) download automatically and cache locally. The segmentation model (PSPNet, ~80 MB) downloads the first time you click **Run Segmentation** in the UI. Both are permanent — no re-download on subsequent runs.

---

## The 4 tabs

### Analyse

The main tab. Select one of the four models, upload an X-ray, and get:

- Classification results for all 18 pathologies sorted by confidence
- A clinical alert banner if the top prediction exceeds 60% confidence
- Original X-ray alongside the Grad-CAM heatmap (side-by-side or overlay mode with opacity slider)
- Anatomical segmentation overlay with per-structure coverage percentages (loaded on demand)
- Threshold slider to filter the pathology table by minimum confidence
- PDF report download

### Compare

Upload one image and the system runs it through all 4 pretrained weight sets at the same time. Each model gets its own card showing the Grad-CAM heatmap, top predicted pathology, and confidence score. The model with the highest confidence is highlighted with a star. A summary table beneath the cards shows all four results side by side so you can see where the models agree and where they disagree — which is itself clinically informative, since disagreement often reflects genuine ambiguity in the image.

### Batch

Upload up to 10 files at once. Choose the model, select the files, and run. A queue list shows each file's status (Pending → Done or Error) as processing happens. The results table shows filename, top pathology, confidence, and an alert level pill (HIGH / MEDIUM / LOW) for each file. Export all results as a CSV file with one click.

### History

Shows the last 10 analyses from the current session. Each entry has a thumbnail of the original X-ray, the filename, timestamp, model used, file type, top predicted pathology, and confidence. Refresh or clear with the buttons at the top. History resets when the server restarts since it is stored in memory.

---

## The models

All four models use the same DenseNet121 architecture from TorchXRayVision. The difference is the dataset each was trained on, which changes which pathologies the model is most sensitive to.

### All Datasets — `densenet121-res224-all`

The default. Trained jointly on NIH ChestX-ray14, Stanford CheXpert, MIMIC-CXR, and PadChest — the four largest public chest X-ray datasets combined. Because it learned from the most diverse pool of images, scanners, and patient populations, it generalises better than any single-dataset model. Use this when you are not sure which model to pick.

### CheXpert — `densenet121-res224-chex`

Trained on the Stanford CheXpert dataset — 224,000 frontal chest X-rays collected at Stanford Hospital between 2002 and 2017. CheXpert used an NLP labeller to extract pathology labels from radiology reports, with a special handling for uncertain findings. This model is strongest on **Cardiomegaly, Pleural Effusion, and Atelectasis**, which were the most reliably labelled conditions in that dataset.

### NIH ChestX-ray — `densenet121-res224-nih`

Trained on NIH ChestX-ray14 — 112,120 frontal X-rays from the NIH Clinical Center released in 2017. This was one of the first large-scale public chest X-ray datasets and became the standard academic benchmark for pathology detection. It covers 14 pathology classes. This model is strongest on **Pneumothorax, Nodule, Mass, and Hernia**, which NIH annotated most carefully.

### MIMIC NB — `densenet121-res224-mimic_nb`

Trained on MIMIC-CXR from Beth Israel Deaconess Medical Center — over 227,000 radiographs. The NB stands for NegBio, the NLP tool used to extract labels from the radiology reports. NegBio is more conservative than CheXpert's labeller, assigning a positive label only when confident. This model tends to be strongest on **Consolidation, Lung Opacity, and Pleural Effusion**.

### When to use which

| Use case | Recommended model |
|---|---|
| General analysis | All Datasets |
| Suspected heart enlargement or pleural fluid | CheXpert |
| Suspected lung nodule, mass, or pneumothorax | NIH ChestX-ray |
| Suspected consolidation or lung opacity | MIMIC NB |
| Uncertain — want to see all perspectives | Compare tab |

---

## How the analysis works

### Classification

DenseNet121 uses dense connections — every layer receives feature maps from all previous layers. This prevents vanishing gradients and allows the network to reuse low-level features (edges, textures) at deeper layers, which matters for the subtle differences between chest pathologies.

Input: `(1, 1, 224, 224)` float32 tensor, pixel range `[-1024, 1024]`.

The normalization pipeline:
```
raw pixel [0, 1]
  → × 255
  → xrv.datasets.normalize(img, 255)   # maps [0, 255] → [-1024, 1024]
  → XRayResizer(224)                    # resize to 224×224
  → unsqueeze(0)                        # add batch dim → (1, 1, 224, 224)
```

Output: 18 raw logits → `torch.sigmoid()` → 18 independent probabilities.

Sigmoid is used instead of softmax because this is a multi-label problem. A patient can have Effusion and Atelectasis simultaneously. Softmax would force these to compete by making them sum to 1, which is wrong for independent co-occurring conditions.

### Grad-CAM

Grad-CAM backpropagates the gradient of the top predicted class score to the last convolutional layer of the DenseNet. Spatially averaging those gradients gives per-channel importance weights. A weighted sum of the feature maps produces a raw heatmap — after ReLU and resizing to 224×224 it gets a JET colormap (blue = low attention, red = high attention) and is blended 50/50 with the original X-ray.

The GradCAM object wraps the outer xrv model wrapper, not the inner backbone. This matters because wrapping only the backbone means the forward pass during Grad-CAM runs through a different computation graph than during inference — gradients are never captured and the heatmap is identical for every image regardless of content.

### Anatomical segmentation

PSPNet (Pyramid Scene Parsing Network) with a ResNet-50 backbone, trained on the ChestX-Det dataset. The pyramid pooling module aggregates spatial context at four scales simultaneously — 1×1, 2×2, 3×3, and 6×6 global average pooling — which lets the model understand both the global chest layout and precise local boundaries.

Output: `(1, 14, H, W)` — one probability map per anatomical structure. Pixels above the threshold (adjustable in the UI, default 50%) are treated as belonging to that structure. OpenCV finds the contours of those pixel regions and draws them as coloured outlines on the X-ray. Contours rather than filled masks, so the underlying radiograph texture stays visible.

**14 structures detected:**

| Structure | Why it matters |
|---|---|
| Left Lung / Right Lung | Primary pathology region, coverage drop suggests compression |
| Heart | Cardiothoracic ratio — if heart width > 50% of chest width, suggests Cardiomegaly |
| Aorta | Widening or tortuosity suggests dilation or aneurysm |
| Left / Right Clavicle | Fractures, patient positioning assessment |
| Left / Right Scapula | Bone lesions |
| Left / Right Hilus Pulmonis | Hilar enlargement suggests lymphadenopathy |
| Facies Diaphragmatica | Elevation suggests sub-phrenic pathology or effusion |
| Mediastinum | Widening suggests masses, lymphoma, or aortic dissection |
| Weasand (Trachea) | Deviation from midline suggests tension pneumothorax or large mass |
| Spine | Scoliosis, compression fractures |

Segmentation runs separately from the main analysis — you click **Run Segmentation** after the classification results appear. This way the pathology predictions show up immediately (~1–2 seconds) without waiting for the PSPNet weights to download on first use.

### DICOM de-identification

Before any DICOM file is processed, these PHI tags are stripped and replaced with anonymous values:

```
Patient Name, Patient ID, Patient Birth Date, Patient Sex,
Institution Name, Referring Physician, Study Date,
Accession Number, Patient Age, Patient Weight
```

Study, Series, and SOP Instance UIDs are replaced with newly generated anonymous UIDs. `PatientIdentityRemoved = YES` is set per DICOM PS3.15 Basic Profile. Non-PHI technical metadata (modality, KVP, pixel spacing, manufacturer) is preserved and shown in the UI.

### PDF report

Generated with ReportLab. Each report includes:
- File metadata and generation timestamp
- Alert banner (red if top confidence ≥ 60%)
- Original X-ray, Grad-CAM heatmap, and segmentation overlay (if run)
- Processing timings (preprocess / inference / total)
- Full table of all 18 pathology predictions sorted by confidence
- Anatomical coverage table (if segmentation was run)
- DICOM technical metadata (if DICOM file)

---

## API

| Method | Endpoint | What it does |
|---|---|---|
| POST | `/api/upload` | Single image analysis. Fields: `file`, `model_id` |
| POST | `/api/segment` | Anatomical segmentation. Fields: `file`, `threshold`, `structures` |
| POST | `/api/compare` | Run all 4 models on one image. Field: `file` |
| POST | `/api/batch` | Batch up to 10 files. Fields: `files[]`, `model_id` |
| POST | `/api/report` | PDF download. Body: JSON from `/api/upload` |
| GET | `/api/history` | Last 10 analyses |
| POST | `/api/history/clear` | Clear session history |
| GET | `/api/models` | Available classification models |
| GET | `/api/seg_structures` | Segmentation structures and colours |
| GET | `/api/health` | Server status and loaded model list |
| GET | `/api/docs` | Full endpoint listing |

---

## Stack

| | |
|---|---|
| Web framework | Flask 2.3.2 |
| Classification | TorchXRayVision 1.4.0 — DenseNet121 |
| Explainability | grad-cam 1.4.8 |
| Segmentation | TorchXRayVision PSPNet — ChestX-Det |
| Deep learning | PyTorch 2.0.1 · TorchVision 0.15.2 |
| DICOM | pydicom 2.4.0 |
| Image processing | OpenCV 4.8.0 · Pillow 10.0.0 · scikit-image 0.21.0 |
| PDF | ReportLab 4.0.4 |
| Frontend | Vanilla JS · CSS custom properties · Google Fonts (Syne, Space Mono, Inter) |
| Python | 3.9 / 3.10 |

---

## Disclaimer

For research and educational purposes only. Not a substitute for clinical diagnosis. The models were trained on public datasets and have not been validated for clinical deployment. Results must not be used for medical decision-making without review by a qualified radiologist.

---

Built by [Shubham](https://github.com/byte-Shubham) · IIT Patna · 2025
