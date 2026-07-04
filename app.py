import os, sys, time, logging, base64, io, uuid, json, datetime
import numpy as np, cv2, torch, pydicom
from pydicom.uid import generate_uid
from collections import deque
from flask import Flask, render_template, request, jsonify, send_file
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import torchxrayvision as xrv
from torchxrayvision import models as xrv_models
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, HRFlowable
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

app = Flask(__name__)
app.secret_key = os.urandom(24)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ── AVAILABLE CLASSIFICATION MODELS ──────────────────────────────────────────
# torchxrayvision provides several DenseNet121 models, each trained on a
# different dataset or combination. They all share the same architecture but
# produce different predictions because they learned from different label sets.
#
#   all       – trained jointly on NIH ChestX-ray14 + CheXpert + MIMIC-CXR
#               + PadChest. Broadest coverage, best general use.
#   chex      – trained on Stanford CheXpert (224k frontal CXRs, 14 labels).
#               Strong on Cardiomegaly, Pleural Effusion, Atelectasis.
#   nih       – trained on NIH ChestX-ray14 (112k images, 14 pathologies).
#               Classic benchmark model.
#   mimic_nb  – trained on MIMIC-CXR using NegBio labeller. Good for
#               Consolidation, Lung Opacity, Pleural Effusion.
AVAILABLE_MODELS = {
    'all':      {'key': 'densenet121-res224-all',      'label': 'All Datasets',   'desc': 'NIH + CheXpert + MIMIC + PadChest'},
    'chex':     {'key': 'densenet121-res224-chex',     'label': 'CheXpert',       'desc': 'Stanford CheXpert dataset'},
    'nih':      {'key': 'densenet121-res224-nih',      'label': 'NIH ChestX-ray', 'desc': 'NIH 14-class dataset'},
    'mimic_nb': {'key': 'densenet121-res224-mimic_nb', 'label': 'MIMIC NB',       'desc': 'MIMIC-CXR NegBio labels'},
}

# ── SEGMENTATION MODEL INFO ───────────────────────────────────────────────────
# torchxrayvision.baseline_models.chestx_det.PSPNet
# Architecture : PSPNet (Pyramid Scene Parsing Network) on a ResNet-50 backbone
# Trained on   : ChestX-Det dataset (3,578 annotated CXRs, 13 structures)
# Input        : (1,1,224,224) tensor in [-1024,1024] — same as DenseNet above
# Output       : (1,14,H,W) sigmoid probability maps, one channel per structure
# Structures   : Left/Right Lung, Heart, Aorta, Left/Right Clavicle,
#                Left/Right Scapula, Left/Right Hilus Pulmonis,
#                Facies Diaphragmatica, Mediastinum, Weasand, Spine
#
# Why PSPNet?  PSPNet uses a "pyramid pooling module" that aggregates context
# at multiple scales (1x1, 2x2, 3x3, 6x6 pooling), making it well-suited for
# segmenting large, irregular regions like lungs and the mediastinum.
#
# The model auto-downloads its weights (~80 MB) from GitHub on first use.
SEG_STRUCTURES = [
    'Left Clavicle','Right Clavicle','Left Scapula','Right Scapula',
    'Left Lung','Right Lung','Left Hilus Pulmonis','Right Hilus Pulmonis',
    'Heart','Aorta','Facies Diaphragmatica','Mediastinum','Weasand','Spine'
]

# Colour palette for segmentation overlay (BGR for OpenCV)
# Chosen to be visually distinct on a dark X-ray background
SEG_COLORS = {
    'Left Lung':              (50,  205, 50),   # lime green
    'Right Lung':             (0,   180, 0),    # green
    'Heart':                  (0,   100, 255),  # orange-red
    'Aorta':                  (0,   0,   220),  # red
    'Left Clavicle':          (255, 180, 0),    # cyan-blue
    'Right Clavicle':         (200, 150, 0),    # steel blue
    'Left Scapula':           (180, 105, 255),  # pink
    'Right Scapula':          (130, 0,   75),   # purple
    'Left Hilus Pulmonis':    (0,   255, 255),  # yellow
    'Right Hilus Pulmonis':   (0,   200, 200),  # gold
    'Facies Diaphragmatica':  (255, 0,   150),  # magenta
    'Mediastinum':            (0,   165, 255),  # orange
    'Weasand':                (200, 200, 0),    # teal
    'Spine':                  (100, 100, 255),  # coral
}

model_cache     = {}
gradcam_cache   = {}
seg_model_cache = None          # single PSPNet instance shared across requests
analysis_history = deque(maxlen=10)
primary_model   = None
primary_gradcam = None
model_initialized = False

# ── DICOM DE-IDENTIFICATION ───────────────────────────────────────────────────
def deidentify_dicom(dicom_path):
    try:
        ds = pydicom.dcmread(dicom_path)
        meta = extract_dicom_metadata(ds)
        phi_tags = [
            (0x0010,0x0010),(0x0010,0x0020),(0x0010,0x0030),(0x0010,0x0040),
            (0x0008,0x0080),(0x0008,0x0090),(0x0008,0x1010),(0x0008,0x0020),
            (0x0008,0x0030),(0x0008,0x0050),(0x0008,0x1060),(0x0008,0x1070),
            (0x0008,0x1080),(0x0010,0x1010),(0x0010,0x1030)
        ]
        for tag in phi_tags:
            if tag in ds:
                try: ds[tag].value = ""
                except: pass
        anon_id = str(uuid.uuid4())[:12]
        ds.PatientID = f"ANON-{anon_id}"; ds.PatientName = "ANONYMOUS"
        ds.PatientBirthDate = ""; ds.PatientSex = ""
        ds.StudyInstanceUID = str(generate_uid())
        ds.SeriesInstanceUID = str(generate_uid())
        ds.SOPInstanceUID = str(generate_uid())
        ds.PatientIdentityRemoved = "YES"
        ds.DeidentificationMethod = "Per DICOM PS3.15 Basic Profile"
        if not hasattr(ds, 'pixel_array'): return None, meta
        pixel_array = ds.pixel_array.astype('float32')
        if pixel_array.ndim > 2: pixel_array = pixel_array[0]
        pmin, pmax = pixel_array.min(), pixel_array.max()
        if pmax > pmin: pixel_array = (pixel_array-pmin)/(pmax-pmin)
        elif pmax > 1.0: pixel_array = pixel_array/pmax
        return pixel_array, meta
    except Exception as e:
        logger.error(f"DICOM error: {e}", exc_info=True); return None, {}

def extract_dicom_metadata(ds):
    def safe(tag, default='—'):
        try: val=ds[tag].value; return str(val) if val else default
        except: return default
    return {
        'Modality':          safe((0x0008,0x0060)),
        'Manufacturer':      safe((0x0008,0x0070)),
        'KVP':               safe((0x0018,0x0060)),
        'Exposure':          safe((0x0018,0x1152)),
        'PixelSpacing':      safe((0x0028,0x0030)),
        'Rows':              safe((0x0028,0x0010)),
        'Columns':           safe((0x0028,0x0011)),
        'BitsAllocated':     safe((0x0028,0x0100)),
        'PhotometricInterp': safe((0x0028,0x0004)),
        'StudyDescription':  safe((0x0008,0x1030)),
        'SeriesDescription': safe((0x0008,0x103E)),
        'BodyPartExamined':  safe((0x0018,0x0015)),
        'ViewPosition':      safe((0x0018,0x5101)),
        'ImageType':         safe((0x0008,0x0008)),
    }

# ── NORMALIZATION ─────────────────────────────────────────────────────────────
def normalize_image(image_array):
    """
    Convert any input image to the tensor format expected by torchxrayvision
    DenseNet models: shape (1,1,224,224), dtype float32, range [-1024,1024].

    Steps:
    1. Convert RGB → grayscale if needed (CXRs are grayscale by nature)
    2. Scale pixel values from [0,1] → [0,255]
    3. Add channel dim → (1,H,W)
    4. xrv.datasets.normalize maps [0,255] → [-1024,1024]
    5. XRayResizer crops/resizes to exactly 224×224
    6. unsqueeze(0) adds batch dim → (1,1,224,224)
    """
    try:
        img = image_array.astype('float32')
        if img.ndim == 3 and img.shape[2] == 3:
            if img.max() > 1.0: img = img/255.0
            img_uint8 = np.uint8(img*255)
            img = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY).astype('float32')/255.0
        elif img.ndim == 3 and img.shape[2] == 1:
            img = img[:,:,0]
        img_chw  = (img*255.0).astype('float32')[None,...]
        img_norm = xrv.datasets.normalize(img_chw, 255)
        img_res  = xrv.datasets.XRayResizer(224)(img_norm)
        return torch.from_numpy(img_res).unsqueeze(0).float()
    except Exception as e:
        logger.error(f"Normalize error: {e}", exc_info=True); return None

# ── CLASSIFICATION MODEL LOADING ──────────────────────────────────────────────
def _build_gradcam(mdl):
    """
    Grad-CAM (Gradient-weighted Class Activation Mapping) highlights which
    regions of the image most influenced the top prediction.

    We attach hooks to the LAST convolutional layer of the DenseNet's feature
    extractor (features[-1], a BatchNorm layer after the final DenseBlock).
    During a forward+backward pass the gradients flowing through that layer
    tell us which spatial locations were most important for the prediction.

    Important: we always pass the OUTER xrv model wrapper (not model.model)
    so the full computation graph is captured.
    """
    try:
        if hasattr(mdl,'model') and hasattr(mdl.model,'features'):
            layers = [mdl.model.features[-1]]
        elif hasattr(mdl,'features'):
            layers = [mdl.features[-1]]
        else:
            layers = [list(mdl.children())[-2]]
        return GradCAM(model=mdl, target_layers=layers, use_cuda=False)
    except Exception as e:
        logger.warning(f"Grad-CAM build: {e}"); return None

def load_model(model_id='all'):
    global primary_model, primary_gradcam, model_initialized
    if model_id in model_cache:
        return model_cache[model_id], gradcam_cache.get(model_id)
    cfg = AVAILABLE_MODELS.get(model_id)
    if not cfg: raise ValueError(f"Unknown model: {model_id}")
    logger.info(f"Loading {cfg['key']}...")
    mdl = xrv_models.get_model(cfg['key']); mdl.eval()
    gc  = _build_gradcam(mdl)
    with torch.no_grad(): _ = mdl(torch.zeros(1,1,224,224))
    model_cache[model_id]   = mdl
    gradcam_cache[model_id] = gc
    if not model_initialized:
        primary_model   = mdl
        primary_gradcam = gc
        model_initialized = True
    logger.info(f"✅ {model_id} ready")
    return mdl, gc

def initialize_model(): load_model('all')

# ── SEGMENTATION MODEL LOADING ────────────────────────────────────────────────
def load_seg_model():
    """
    Load PSPNet segmentation model (lazy — only on first segmentation request).

    The model weights (~80 MB) are downloaded automatically from GitHub on
    first call and cached in torchxrayvision's cache directory.
    Subsequent calls use the cached weights.

    Returns the PSPNet instance or None if loading fails.
    """
    global seg_model_cache
    if seg_model_cache is not None:
        return seg_model_cache
    try:
        logger.info("Loading PSPNet segmentation model (may download weights)...")
        import torchxrayvision.baseline_models.chestx_det as chestx_det
        seg = chestx_det.PSPNet()
        seg.eval()
        seg_model_cache = seg
        logger.info("✅ Segmentation model ready")
        return seg
    except Exception as e:
        logger.error(f"Segmentation model load error: {e}", exc_info=True)
        return None

# ── INFERENCE ─────────────────────────────────────────────────────────────────
def get_predictions(tensor, mdl):
    """
    Run the DenseNet classifier and convert raw logits to probabilities.

    The model outputs one logit per pathology. We apply torch.sigmoid()
    (NOT softmax) because this is a multi-label problem — a patient can
    have multiple pathologies simultaneously and each is independent.

    sigmoid(x) = 1 / (1 + e^(-x)) maps each logit independently to [0,1].
    """
    try:
        with torch.no_grad(): logits = mdl(tensor)
        probs      = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        pathologies = list(mdl.pathologies)
        preds = {name: float(probs[i]) for i,name in enumerate(pathologies) if i<len(probs)}
        return dict(sorted(preds.items(), key=lambda x:x[1], reverse=True))
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True); return None

def generate_gradcam_heatmap(tensor, img_224, class_idx, gc):
    """
    Generate Grad-CAM heatmap and blend it onto the original X-ray.

    Process:
    1. Forward pass through the model
    2. Backpropagate gradient for the target class only
    3. Average gradients spatially → per-channel weights
    4. Weighted sum of feature maps → raw CAM
    5. ReLU (keep only positive activations)
    6. Resize to 224×224, apply JET colormap
    7. Blend 50/50 with original grayscale image
    """
    try:
        if gc is None:
            g = np.uint8(img_224*255); return np.stack([g,g,g], axis=2)
        targets  = [ClassifierOutputTarget(class_idx)]
        cam_map  = gc(input_tensor=tensor, targets=targets)[0]
        cam_map  = cam_map - cam_map.min()
        if cam_map.max() > 1e-8: cam_map = cam_map / cam_map.max()
        else: cam_map = np.zeros_like(cam_map)
        heat = cv2.applyColorMap(np.uint8(cam_map*255), cv2.COLORMAP_JET)
        g    = np.uint8(img_224*255)
        g3   = np.stack([g,g,g], axis=2)
        return cv2.addWeighted(g3, 0.5, heat, 0.5, 0)
    except Exception as e:
        logger.error(f"Grad-CAM error: {e}", exc_info=True)
        g = np.uint8(img_224*255); return np.stack([g,g,g], axis=2)

# ── SEGMENTATION ──────────────────────────────────────────────────────────────
def generate_segmentation_overlay(tensor, img_224, threshold=0.5, selected=None):
    """
    Run PSPNet segmentation and draw anatomical structure outlines on the X-ray.

    Parameters
    ----------
    tensor    : (1,1,224,224) float32 tensor in [-1024,1024]
    img_224   : (224,224) float32 array in [0,1] — used as background
    threshold : probability threshold for treating a pixel as part of structure
    selected  : list of structure names to show (None = show all)

    How it works
    ------------
    PSPNet outputs a (1,14,H,W) tensor. Each of the 14 channels is a
    probability map for one anatomical structure. We threshold each map
    to get a binary mask, find contours using OpenCV, and draw them
    as coloured outlines on the grayscale X-ray.

    We draw CONTOURS (not filled masks) so the underlying X-ray texture
    remains visible underneath — this is standard for clinical overlays.

    Returns
    -------
    overlay_img   : (224,224,3) uint8 numpy array — X-ray + contours
    seg_data      : dict of {structure_name: coverage_%} for UI display
    """
    seg = load_seg_model()
    if seg is None:
        g = np.uint8(img_224*255)
        return np.stack([g,g,g], axis=2), {}

    try:
        with torch.no_grad():
            seg_out = seg(tensor)          # (1,14,H,W) logits
            seg_probs = torch.sigmoid(seg_out).squeeze(0).cpu().numpy()  # (14,H,W)

        # Build RGB background from grayscale X-ray
        g  = np.uint8(img_224 * 255)
        overlay = np.stack([g, g, g], axis=2).copy()   # (224,224,3)

        seg_data  = {}
        structures_drawn = 0

        for i, name in enumerate(SEG_STRUCTURES):
            if selected and name not in selected:
                continue
            if i >= seg_probs.shape[0]:
                continue

            prob_map = seg_probs[i]                         # (H,W)
            # Resize prob map to match display size
            prob_resized = cv2.resize(prob_map, (224,224), interpolation=cv2.INTER_LINEAR)
            mask = (prob_resized >= threshold).astype(np.uint8) * 255

            # Coverage: what % of the image this structure occupies
            coverage = float(mask.sum()) / (224*224) * 100
            seg_data[name] = round(coverage, 2)

            if mask.sum() == 0:
                continue

            # Find and draw contours (not filled regions)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            color = SEG_COLORS.get(name, (255,255,255))
            cv2.drawContours(overlay, contours, -1, color, 2)

            # Optional: very light fill (alpha=0.08) for main lung/heart structures
            if name in ('Left Lung','Right Lung','Heart'):
                filled = np.zeros_like(overlay)
                cv2.drawContours(filled, contours, -1, color, -1)
                overlay = cv2.addWeighted(overlay, 1.0, filled, 0.08, 0)

            structures_drawn += 1

        logger.info(f"Segmentation: drew {structures_drawn} structures")
        return overlay, seg_data

    except Exception as e:
        logger.error(f"Segmentation error: {e}", exc_info=True)
        g = np.uint8(img_224*255)
        return np.stack([g,g,g], axis=2), {}

# ── COMBINED ANALYSIS ─────────────────────────────────────────────────────────
def run_analysis(arr, model_id='all'):
    mdl, gc = load_model(model_id)
    tensor  = normalize_image(arr)
    if tensor is None: return None, 'Preprocessing failed'
    t0    = time.time()
    preds = get_predictions(tensor, mdl)
    inf_ms = (time.time()-t0)*1000
    if preds is None: return None, 'Inference failed'
    top_class   = list(preds.keys())[0]
    top_prob    = preds[top_class]
    pathologies = list(mdl.pathologies)
    try:    top_idx = pathologies.index(top_class)
    except: top_idx = 0
    img_224 = cv2.resize(arr, (224,224))
    heat    = generate_gradcam_heatmap(tensor, img_224, top_idx, gc)
    return {
        'predictions': preds, 'top_class': top_class, 'top_confidence': float(top_prob),
        'top_idx': top_idx, 'img_224': img_224, 'heat': heat, 'tensor': tensor,
        'inf_ms': inf_ms, 'model_label': AVAILABLE_MODELS[model_id]['label']
    }, None

# ── PDF REPORT ────────────────────────────────────────────────────────────────
def generate_pdf_report(data):
    buf  = io.BytesIO()
    doc  = SimpleDocTemplate(buf, pagesize=A4,
                              leftMargin=20*mm, rightMargin=20*mm,
                              topMargin=20*mm, bottomMargin=20*mm)
    TEAL  = colors.HexColor('#00d2c8'); DARK  = colors.HexColor('#0e1318')
    GRAY  = colors.HexColor('#8a9bb0'); WARN  = colors.HexColor('#ff6b6b')
    WHITE = colors.white;               LGRAY = colors.HexColor('#f0f4f8')
    BORDER= colors.HexColor('#d0dce8')

    def S(name, **kw): return ParagraphStyle(name, **kw)
    mono = S('M', fontName='Courier',           fontSize=8,  textColor=DARK, leading=12)
    body = S('B', fontName='Helvetica',          fontSize=9,  textColor=DARK, leading=14)
    disc = S('D', fontName='Helvetica-Oblique',  fontSize=8,  textColor=GRAY, leading=12)
    story = []

    # Header bar
    ht = Table([[
        Paragraph('<b>ClinicalX</b>', S('HL', fontName='Helvetica-Bold', fontSize=20, textColor=WHITE)),
        Paragraph('AI X-Ray Analysis Report', S('HR', fontName='Helvetica', fontSize=10, textColor=WHITE, alignment=TA_RIGHT))
    ]], colWidths=[90*mm, 80*mm])
    ht.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,-1),TEAL),('VALIGN',(0,0),(-1,-1),'MIDDLE'),
        ('LEFTPADDING',(0,0),(-1,-1),12),('RIGHTPADDING',(0,0),(-1,-1),12),
        ('TOPPADDING',(0,0),(-1,-1),12),('BOTTOMPADDING',(0,0),(-1,-1),12)
    ]))
    story.append(ht); story.append(Spacer(1,8*mm))

    # Meta table
    ts = data.get('timestamp', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    mt = Table([
        ['File', data.get('filename','—'), 'Generated', ts],
        ['Model', data.get('model_label','DenseNet121'), 'File Type', data.get('file_type','—').upper()]
    ], colWidths=[28*mm,62*mm,28*mm,52*mm])
    mt.setStyle(TableStyle([
        ('FONTNAME',(0,0),(-1,-1),'Helvetica'),('FONTSIZE',(0,0),(-1,-1),8),
        ('FONTNAME',(0,0),(0,-1),'Helvetica-Bold'),('FONTNAME',(2,0),(2,-1),'Helvetica-Bold'),
        ('TEXTCOLOR',(0,0),(0,-1),GRAY),('TEXTCOLOR',(2,0),(2,-1),GRAY),
        ('ROWBACKGROUNDS',(0,0),(-1,-1),[LGRAY,WHITE]),
        ('GRID',(0,0),(-1,-1),0.5,BORDER),
        ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
        ('LEFTPADDING',(0,0),(-1,-1),8)
    ]))
    story.append(mt); story.append(Spacer(1,6*mm))

    # Alert
    top_class = data.get('top_class','—'); top_conf = data.get('top_confidence',0)
    top_pct   = f"{top_conf*100:.2f}%"
    alert_color = WARN if top_conf >= 0.5 else TEAL
    alert_label = '⚠ HIGH CONFIDENCE FINDING' if top_conf >= 0.5 else 'TOP PREDICTION'
    at = Table([[
        Paragraph(f'<b>{alert_label}</b>', S('AL', fontName='Helvetica-Bold', fontSize=9, textColor=WHITE)),
        Paragraph(f'<b>{top_class}</b>',   S('AC', fontName='Helvetica-Bold', fontSize=14, textColor=WHITE)),
        Paragraph(f'<b>{top_pct}</b>',     S('AR', fontName='Helvetica-Bold', fontSize=18, textColor=WHITE, alignment=TA_RIGHT))
    ]], colWidths=[52*mm,80*mm,38*mm])
    at.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,-1),alert_color),('VALIGN',(0,0),(-1,-1),'MIDDLE'),
        ('LEFTPADDING',(0,0),(-1,-1),10),('RIGHTPADDING',(0,0),(-1,-1),10),
        ('TOPPADDING',(0,0),(-1,-1),10),('BOTTOMPADDING',(0,0),(-1,-1),10)
    ]))
    story.append(at); story.append(Spacer(1,6*mm))

    # Images (original + heatmap + segmentation if present)
    img_b64_list = [
        (data.get('original_image',''),  'Original X-Ray'),
        (data.get('heatmap',''),         'Grad-CAM Heatmap'),
    ]
    if data.get('segmentation_image'):
        img_b64_list.append((data['segmentation_image'], 'Segmentation Overlay'))

    img_cells = []
    for b64str, label in img_b64_list:
        if b64str and ',' in b64str:
            raw = base64.b64decode(b64str.split(',')[1])
            img_cells.append([
                Paragraph(f'<b>{label}</b>', S('IL', fontName='Helvetica-Bold', fontSize=9, textColor=GRAY, alignment=TA_CENTER)),
                RLImage(io.BytesIO(raw), width=55*mm, height=55*mm)
            ])

    if img_cells:
        story.append(Paragraph('Image Analysis', S('H2', fontName='Helvetica-Bold', fontSize=13, textColor=DARK, spaceBefore=8, spaceAfter=6)))
        it = Table([img_cells], colWidths=[60*mm]*len(img_cells))
        it.setStyle(TableStyle([
            ('VALIGN',(0,0),(-1,-1),'TOP'),('ALIGN',(0,0),(-1,-1),'CENTER'),
            ('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4)
        ]))
        story.append(it); story.append(Spacer(1,6*mm))

    # Segmentation table (if present)
    seg_data = data.get('seg_data',{})
    if seg_data:
        story.append(Paragraph('Anatomical Segmentation', S('H2', fontName='Helvetica-Bold', fontSize=13, textColor=DARK, spaceBefore=8, spaceAfter=6)))
        seg_rows = [[
            Paragraph('<b>Structure</b>', S('SH', fontName='Helvetica-Bold', fontSize=8, textColor=WHITE)),
            Paragraph('<b>Coverage</b>',  S('SH', fontName='Helvetica-Bold', fontSize=8, textColor=WHITE, alignment=TA_RIGHT))
        ]]
        for name, cov in sorted(seg_data.items(), key=lambda x: x[1], reverse=True):
            if cov > 0:
                seg_rows.append([Paragraph(name, mono), Paragraph(f'{cov:.1f}%', mono)])
        st = Table(seg_rows, colWidths=[110*mm,60*mm])
        st.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),TEAL),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[LGRAY,WHITE]*10),
            ('GRID',(0,0),(-1,-1),0.5,BORDER),
            ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
            ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
            ('ALIGN',(1,0),(1,-1),'RIGHT')
        ]))
        story.append(st); story.append(Spacer(1,6*mm))

    # Timings
    timings = data.get('timings',{})
    tt = Table([[
        'Preprocessing', f"{timings.get('preprocess_ms','—')} ms",
        'Inference',     f"{timings.get('inference_ms','—')} ms",
        'Total',         f"{timings.get('total_ms','—')} ms"
    ]], colWidths=[30*mm,25*mm,25*mm,25*mm,20*mm,25*mm])
    tt.setStyle(TableStyle([
        ('FONTNAME',(0,0),(-1,-1),'Helvetica'),('FONTSIZE',(0,0),(-1,-1),8),
        ('FONTNAME',(0,0),(0,-1),'Helvetica-Bold'),('FONTNAME',(2,0),(2,-1),'Helvetica-Bold'),
        ('FONTNAME',(4,0),(4,-1),'Helvetica-Bold'),
        ('TEXTCOLOR',(0,0),(0,-1),GRAY),('TEXTCOLOR',(2,0),(2,-1),GRAY),('TEXTCOLOR',(4,0),(4,-1),GRAY),
        ('BACKGROUND',(0,0),(-1,-1),LGRAY),('GRID',(0,0),(-1,-1),0.5,BORDER),
        ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
        ('LEFTPADDING',(0,0),(-1,-1),8)
    ]))
    story.append(Paragraph('Processing Timings', S('H2', fontName='Helvetica-Bold', fontSize=13, textColor=DARK, spaceBefore=8, spaceAfter=6)))
    story.append(tt); story.append(Spacer(1,6*mm))

    # Pathology predictions table
    predictions   = data.get('predictions',{})
    sorted_preds  = sorted(predictions.items(), key=lambda x:x[1], reverse=True)
    pred_hdr = [
        Paragraph(f'<b>{t}</b>', S('PH', fontName='Helvetica-Bold', fontSize=8, textColor=WHITE,
                                   alignment=TA_RIGHT if i>1 else TA_LEFT))
        for i,t in enumerate(['#','Pathology','Probability','Confidence'])
    ]
    pred_rows = [pred_hdr]
    for i,(name,prob) in enumerate(sorted_preds):
        pred_rows.append([
            Paragraph(str(i+1).zfill(2), mono),
            Paragraph(f'<b>{name}</b>' if i==0 else name,
                      S('PN', fontName='Helvetica-Bold' if i==0 else 'Helvetica', fontSize=9,
                        textColor=TEAL if i==0 else DARK)),
            Paragraph(f'{prob:.4f}', mono),
            Paragraph(f'<b>{(prob*100):.2f}%</b>' if i==0 else f'{(prob*100):.2f}%',
                      S('PC', fontName='Helvetica-Bold' if i==0 else 'Helvetica', fontSize=9,
                        textColor=DARK, alignment=TA_RIGHT)),
        ])
    pt = Table(pred_rows, colWidths=[15*mm,80*mm,35*mm,40*mm])
    pt.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),TEAL),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#e6fffe'),LGRAY,WHITE]*20),
        ('GRID',(0,0),(-1,-1),0.5,BORDER),
        ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
        ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE')
    ]))
    story.append(Paragraph('All Pathology Predictions', S('H2', fontName='Helvetica-Bold', fontSize=13, textColor=DARK, spaceBefore=8, spaceAfter=6)))
    story.append(pt); story.append(Spacer(1,6*mm))

    # DICOM metadata
    dicom_meta = data.get('dicom_metadata',{})
    if dicom_meta and any(v!='—' for v in dicom_meta.values()):
        items = [(k,v) for k,v in dicom_meta.items() if v and v!='—']
        meta_rows = []
        for j in range(0,len(items),2):
            row = []
            for k,v in items[j:j+2]: row += [Paragraph(k, S('MK', fontName='Helvetica-Bold', fontSize=8, textColor=GRAY)), Paragraph(str(v), mono)]
            if len(row) < 4: row += ['','']
            meta_rows.append(row)
        if meta_rows:
            dmt = Table(meta_rows, colWidths=[35*mm,55*mm,35*mm,45*mm])
            dmt.setStyle(TableStyle([
                ('FONTSIZE',(0,0),(-1,-1),8),('ROWBACKGROUNDS',(0,0),(-1,-1),[LGRAY,WHITE]),
                ('GRID',(0,0),(-1,-1),0.5,BORDER),
                ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
                ('LEFTPADDING',(0,0),(-1,-1),6)
            ]))
            story.append(Paragraph('DICOM Technical Metadata', S('H2', fontName='Helvetica-Bold', fontSize=13, textColor=DARK, spaceBefore=8, spaceAfter=6)))
            story.append(dmt); story.append(Spacer(1,6*mm))

    # Disclaimer
    story.append(HRFlowable(width='100%', thickness=0.5, color=BORDER))
    story.append(Spacer(1,3*mm))
    story.append(Paragraph(
        '⚠ DISCLAIMER: For research and educational purposes only. Not a substitute for '
        'clinical diagnosis. Results must not be used for clinical decision-making without '
        'expert review. Classification: TorchXRayVision DenseNet121 · Explainability: Grad-CAM · '
        'Segmentation: PSPNet (ChestX-Det) · ClinicalX v2 © 2025', disc))

    doc.build(story)
    buf.seek(0)
    return buf

# ── HELPERS ───────────────────────────────────────────────────────────────────
def image_to_base64(image_array):
    try:
        arr = image_array.copy()
        if arr.dtype != np.uint8:
            arr = (arr*255).astype('uint8') if arr.max()<=1.0 else arr.astype('uint8')
        img = Image.fromarray(arr, 'L' if arr.ndim==2 else 'RGB')
        buf = io.BytesIO(); img.save(buf, format='PNG'); buf.seek(0)
        return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"
    except Exception as e:
        logger.error(f"Base64 error: {e}"); return None

def save_uploaded_file(file):
    try:
        filename = f"{int(time.time())}_{file.filename}"
        path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(path); return path
    except Exception as e:
        logger.error(f"Save error: {e}"); return None

# ── ROUTES ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    global model_initialized
    if not model_initialized:
        try: initialize_model()
        except: pass
    return render_template('index.html', models=AVAILABLE_MODELS, seg_structures=SEG_STRUCTURES)

@app.route('/api/upload', methods=['POST'])
def upload():
    if not model_initialized: return jsonify({'error':'Model not ready'}),500
    file     = request.files.get('file')
    model_id = request.form.get('model_id','all')
    if not file or file.filename=='': return jsonify({'error':'No file'}),400
    file.seek(0,os.SEEK_END); size=file.tell(); file.seek(0)
    if size > 50*1024*1024: return jsonify({'error':'File too large'}),400
    ext = os.path.splitext(file.filename.lower())[1]
    if ext not in {'.jpg','.jpeg','.png','.dcm'}: return jsonify({'error':f'Invalid type: {ext}'}),400
    if model_id not in AVAILABLE_MODELS: model_id='all'
    path = save_uploaded_file(file)
    if not path: return jsonify({'error':'Save failed'}),500
    t_start = time.time(); dicom_meta={}
    try:
        if ext == '.dcm':
            arr, dicom_meta = deidentify_dicom(path)
            if arr is None: return jsonify({'error':'Failed to process DICOM'}),500
        else:
            img = Image.open(path).convert('L')
            arr = np.array(img, dtype='float32')/255.0
        t_pre_ms = (time.time()-t_start)*1000
        result, err = run_analysis(arr, model_id)
        if err: return jsonify({'error':err}),500
        t_total_ms = (time.time()-t_start)*1000
        orig_b64 = image_to_base64(result['img_224'])
        heat_b64 = image_to_base64(result['heat'])
        ts   = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        conf = result['top_confidence']
        alert = None
        if conf >= 0.60: alert = {'level':'high',   'message':f"High confidence detection: {result['top_class']} at {conf*100:.1f}%"}
        elif conf >= 0.40: alert = {'level':'medium','message':f"Moderate confidence: {result['top_class']} at {conf*100:.1f}%"}
        response = {
            'success':True, 'filename':file.filename, 'file_type':ext,
            'model_id':model_id, 'model_label':result['model_label'],
            'predictions':result['predictions'], 'top_class':result['top_class'],
            'top_confidence':result['top_confidence'], 'alert':alert,
            'timings':{'preprocess_ms':round(t_pre_ms,2),'inference_ms':round(result['inf_ms'],2),'total_ms':round(t_total_ms,2)},
            'original_image':orig_b64, 'heatmap':heat_b64,
            'dicom_metadata':dicom_meta, 'timestamp':ts,
            'segmentation_image':None, 'seg_data':{}
        }
        analysis_history.appendleft(response)
        return jsonify(response)
    except Exception as e:
        logger.error(f"Upload error: {e}", exc_info=True); return jsonify({'error':str(e)}),500

@app.route('/api/segment', methods=['POST'])
def segment():
    """
    Segmentation endpoint — called separately from /api/upload so that:
    1. The main analysis result appears immediately (fast, ~1-2s)
    2. Segmentation loads lazily in the background (~3-5s first time,
       weights download only once)

    Accepts the same file + model_id as /api/upload, plus:
    - threshold (float 0-1, default 0.5): confidence cutoff per pixel
    - structures (comma-separated list, optional): which structures to draw

    Returns:
    - segmentation_image : base64 PNG of X-ray + anatomical contours
    - seg_data           : {structure_name: coverage_%} dict
    - seg_structures     : full list of available structures with colours
    """
    if not model_initialized: return jsonify({'error':'Model not ready'}),500
    file      = request.files.get('file')
    model_id  = request.form.get('model_id','all')
    threshold = float(request.form.get('threshold','0.5'))
    selected  = request.form.get('structures','')
    selected_list = [s.strip() for s in selected.split(',')] if selected else None

    if not file or file.filename=='': return jsonify({'error':'No file'}),400
    ext = os.path.splitext(file.filename.lower())[1]
    path = save_uploaded_file(file)
    if not path: return jsonify({'error':'Save failed'}),500

    try:
        if ext == '.dcm':
            arr, _ = deidentify_dicom(path)
            if arr is None: return jsonify({'error':'DICOM load failed'}),500
        else:
            img = Image.open(path).convert('L')
            arr = np.array(img, dtype='float32')/255.0

        tensor  = normalize_image(arr)
        if tensor is None: return jsonify({'error':'Preprocessing failed'}),500
        img_224 = cv2.resize(arr, (224,224))

        t0 = time.time()
        seg_overlay, seg_data = generate_segmentation_overlay(tensor, img_224, threshold, selected_list)
        seg_ms = (time.time()-t0)*1000

        seg_b64 = image_to_base64(seg_overlay)

        # Build colour map for UI legend
        color_map = {}
        for name, bgr in SEG_COLORS.items():
            color_map[name] = f"rgb({bgr[2]},{bgr[1]},{bgr[0]})"  # BGR→RGB

        return jsonify({
            'success':True,
            'segmentation_image': seg_b64,
            'seg_data': seg_data,
            'seg_ms': round(seg_ms,2),
            'threshold': threshold,
            'color_map': color_map,
            'structures': SEG_STRUCTURES
        })
    except Exception as e:
        logger.error(f"Segment error: {e}", exc_info=True)
        return jsonify({'error':str(e)}),500

@app.route('/api/batch', methods=['POST'])
def batch_upload():
    if not model_initialized: return jsonify({'error':'Model not ready'}),500
    files    = request.files.getlist('files')
    model_id = request.form.get('model_id','all')
    if not files: return jsonify({'error':'No files'}),400
    if len(files) > 10: return jsonify({'error':'Max 10 files'}),400
    if model_id not in AVAILABLE_MODELS: model_id='all'
    results = []
    for file in files:
        if not file or file.filename=='': continue
        ext = os.path.splitext(file.filename.lower())[1]
        if ext not in {'.jpg','.jpeg','.png','.dcm'}:
            results.append({'filename':file.filename,'error':'Invalid type'}); continue
        path = save_uploaded_file(file)
        if not path: results.append({'filename':file.filename,'error':'Save failed'}); continue
        try:
            if ext=='.dcm': arr,_ = deidentify_dicom(path)
            else:
                img = Image.open(path).convert('L'); arr = np.array(img,dtype='float32')/255.0
            if arr is None: results.append({'filename':file.filename,'error':'Load failed'}); continue
            result, err = run_analysis(arr, model_id)
            if err: results.append({'filename':file.filename,'error':err}); continue
            conf = result['top_confidence']
            results.append({
                'filename':file.filename, 'top_class':result['top_class'],
                'top_confidence':conf, 'predictions':result['predictions'],
                'original_image':image_to_base64(result['img_224']),
                'heatmap':image_to_base64(result['heat']),
                'model_label':result['model_label'],
                'alert':{'level':'high' if conf>=0.6 else 'medium' if conf>=0.4 else 'low',
                         'message':f"{result['top_class']} — {conf*100:.1f}%"}
            })
        except Exception as e:
            results.append({'filename':file.filename,'error':str(e)})
    return jsonify({'success':True,'results':results,'count':len(results)})

@app.route('/api/compare', methods=['POST'])
def compare():
    if not model_initialized: return jsonify({'error':'Model not ready'}),500
    file      = request.files.get('file')
    model_ids = request.form.getlist('model_ids')
    if not file or file.filename=='': return jsonify({'error':'No file'}),400
    if not model_ids: model_ids = list(AVAILABLE_MODELS.keys())
    ext  = os.path.splitext(file.filename.lower())[1]
    path = save_uploaded_file(file)
    if not path: return jsonify({'error':'Save failed'}),500
    try:
        if ext=='.dcm': arr,_ = deidentify_dicom(path)
        else:
            img = Image.open(path).convert('L'); arr = np.array(img,dtype='float32')/255.0
        if arr is None: return jsonify({'error':'Load failed'}),500
        compare_results = {}
        for mid in model_ids:
            if mid not in AVAILABLE_MODELS: continue
            res, err = run_analysis(arr, mid)
            if err: compare_results[mid] = {'error':err}
            else:   compare_results[mid] = {
                'model_label':res['model_label'], 'top_class':res['top_class'],
                'top_confidence':res['top_confidence'], 'predictions':res['predictions'],
                'heatmap':image_to_base64(res['heat'])
            }
        return jsonify({'success':True,'filename':file.filename,
                        'original_image':image_to_base64(cv2.resize(arr,(224,224))),
                        'compare_results':compare_results})
    except Exception as e:
        logger.error(f"Compare error: {e}", exc_info=True); return jsonify({'error':str(e)}),500

@app.route('/api/report', methods=['POST'])
def download_report():
    try:
        data = request.get_json()
        if not data: return jsonify({'error':'No data'}),400
        pdf_buf = generate_pdf_report(data)
        ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        return send_file(pdf_buf, mimetype='application/pdf', as_attachment=True,
                         download_name=f"ClinicalX_Report_{ts}.pdf")
    except Exception as e:
        logger.error(f"PDF error: {e}", exc_info=True); return jsonify({'error':str(e)}),500

@app.route('/api/history',       methods=['GET'])  
def get_history():    return jsonify({'history':list(analysis_history)})
@app.route('/api/history/clear', methods=['POST']) 
def clear_history():  analysis_history.clear(); return jsonify({'success':True})
@app.route('/api/models',        methods=['GET'])  
def get_models():     return jsonify({'models':AVAILABLE_MODELS})
@app.route('/api/seg_structures',methods=['GET'])  
def get_seg_structures(): return jsonify({'structures':SEG_STRUCTURES,'colors':{n:f"rgb({c[2]},{c[1]},{c[0]})" for n,c in SEG_COLORS.items()}})

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status':'ok','model_initialized':model_initialized,
        'loaded_models':list(model_cache.keys()),
        'seg_model_loaded': seg_model_cache is not None,
        'history_count':len(analysis_history),
        'timestamp':datetime.datetime.now().isoformat()
    })

@app.route('/api/docs', methods=['GET'])
def api_docs():
    return jsonify({'title':'ClinicalX API','version':'2.1','endpoints':{
        'POST /api/upload':       'Single image. Fields: file, model_id',
        'POST /api/segment':      'Lung segmentation. Fields: file, model_id, threshold (0-1), structures (comma-sep)',
        'POST /api/batch':        'Batch max 10. Fields: files[], model_id',
        'POST /api/compare':      'Multi-model. Fields: file, model_ids[]',
        'POST /api/report':       'PDF download. Body: JSON analysis result',
        'GET  /api/history':      'Last 10 analyses',
        'GET  /api/history/clear':'Clear history',
        'GET  /api/models':       'Available classification models',
        'GET  /api/seg_structures':'Available segmentation structures + colours',
        'GET  /api/health':       'Health + loaded model status'
    }})

if __name__ == '__main__':
    print("\n"+"="*70)
    print("🏥  ClinicalX v2.1 — AI X-Ray Analysis + Segmentation")
    print("="*70)
    print("  Classification : DenseNet121 (all / chex / nih / mimic_nb)")
    print("  Explainability : Grad-CAM (last conv layer, outer model)")
    print("  Segmentation   : PSPNet — ChestX-Det (14 anatomical structures)")
    print("  PDF Reports    : ReportLab (images + table + metadata)")
    print("  History        : In-memory deque (last 10 analyses)")
    print("  Batch          : Up to 10 files per request")
    print("="*70+"\n🔄 Loading primary classification model...\n")
    try:
        initialize_model()
        print("✅ Ready  →  http://127.0.0.1:5000\n")
        app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)
    except Exception as e:
        logger.error(f"Fatal: {e}"); sys.exit(1)
