/* ============================================================
   ClinicalX — script.js
   ============================================================ */

'use strict';

// ── DOM refs ────────────────────────────────────────────
const uploadZone     = document.getElementById('uploadZone');
const fileInput      = document.getElementById('fileInput');
const selectFileBtn  = document.getElementById('selectFileBtn');
const loaderWrap     = document.getElementById('loaderWrap');
const resultsSection = document.getElementById('resultsSection');
const uploadHint     = document.getElementById('uploadHint');

// Loader steps
const loaderStep = document.getElementById('loaderStep');
const ls = [null,
    document.getElementById('ls1'),
    document.getElementById('ls2'),
    document.getElementById('ls3'),
    document.getElementById('ls4')
];

// Results
const filenameEl     = document.getElementById('filename');
const preprocessEl   = document.getElementById('preprocessTime');
const inferenceEl    = document.getElementById('inferenceTime');
const totalEl        = document.getElementById('totalTime');
const topPathEl      = document.getElementById('topPathology');
const topBarEl       = document.getElementById('topBar');
const topConfEl      = document.getElementById('topConfidence');
const originalImg    = document.getElementById('originalImg');
const heatmapImg     = document.getElementById('heatmapImg');
const overlayOriginal = document.getElementById('overlayOriginal');
const overlayHeatmap  = document.getElementById('overlayHeatmap');
const opacitySlider   = document.getElementById('opacitySlider');
const viewerGrid      = document.getElementById('viewerGrid');
const overlayView     = document.getElementById('overlayView');
const predTbody       = document.getElementById('predTbody');
const resetBtn        = document.getElementById('resetBtn');
const threshSlider    = document.getElementById('threshSlider');
const threshVal       = document.getElementById('threshVal');

// Stored predictions for threshold filtering
let storedPredictions = {};

// ── UPLOAD ZONE INTERACTIONS ─────────────────────────────
selectFileBtn.addEventListener('click', e => {
    e.stopPropagation();
    fileInput.click();
});

uploadZone.addEventListener('click', () => fileInput.click());

uploadZone.addEventListener('dragover', e => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
});

uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('drag-over');
});

uploadZone.addEventListener('drop', e => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    const files = e.dataTransfer.files;
    if (files.length > 0) processFile(files[0]);
});

fileInput.addEventListener('change', e => {
    if (e.target.files.length > 0) processFile(e.target.files[0]);
});

// ── FILE VALIDATION ─────────────────────────────────────
function processFile(file) {
    const maxMB = 50;
    const allowed = ['.jpg', '.jpeg', '.png', '.dcm'];
    const ext = '.' + file.name.split('.').pop().toLowerCase();

    if (!allowed.includes(ext)) {
        showHint(`❌ Invalid type "${ext}". Use JPG, PNG or DICOM.`, 'error');
        return;
    }

    if (file.size > maxMB * 1024 * 1024) {
        showHint(`❌ File too large (${(file.size/1024/1024).toFixed(1)} MB). Max ${maxMB} MB.`, 'error');
        return;
    }

    showHint(`✓ ${file.name} · ${(file.size/1024).toFixed(1)} KB`, 'ok');
    uploadFile(file);
}

function showHint(msg, type) {
    uploadHint.textContent = msg;
    uploadHint.style.color = type === 'error' ? '#ff6b6b' : 'var(--accent)';
}

// ── UPLOAD ───────────────────────────────────────────────
function uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);

    // Show loader, hide results
    uploadZone.style.opacity = '0.4';
    uploadZone.style.pointerEvents = 'none';
    loaderWrap.style.display = 'flex';
    resultsSection.style.display = 'none';

    // Animate loader steps
    animateLoader();

    fetch('/api/upload', { method: 'POST', body: formData })
        .then(res => {
            if (!res.ok) return res.json().then(d => { throw new Error(d.error || `HTTP ${res.status}`); });
            return res.json();
        })
        .then(data => {
            stopLoader();
            if (data.success) {
                displayResults(data);
            } else {
                throw new Error(data.error || 'Analysis failed');
            }
        })
        .catch(err => {
            stopLoader();
            showGlobalError(err.message);
        });
}

// ── LOADER ANIMATION ────────────────────────────────────
let loaderTimer = null;
const stepMessages = [
    'De-identifying DICOM metadata…',
    'Normalizing for DenseNet121…',
    'Running inference…',
    'Generating Grad-CAM heatmap…'
];

function animateLoader() {
    let step = 1;
    setLoaderStep(step);

    loaderTimer = setInterval(() => {
        step++;
        if (step > 4) { clearInterval(loaderTimer); return; }
        setLoaderStep(step);
    }, 900);
}

function setLoaderStep(n) {
    ls.forEach((el, i) => {
        if (!el) return;
        el.classList.remove('active', 'done');
        if (i < n)  el.classList.add('done');
        if (i === n) el.classList.add('active');
    });
    if (loaderStep) loaderStep.textContent = stepMessages[n - 1] || 'Processing…';
}

function stopLoader() {
    clearInterval(loaderTimer);
    loaderWrap.style.display = 'none';
    uploadZone.style.opacity = '1';
    uploadZone.style.pointerEvents = '';
    // reset step visuals
    ls.forEach(el => el && el.classList.remove('active', 'done'));
}

// ── DISPLAY RESULTS ──────────────────────────────────────
function displayResults(data) {
    resultsSection.style.display = 'block';

    // Meta
    filenameEl.textContent  = data.filename;
    preprocessEl.textContent = data.timings.preprocess_ms + ' ms';
    inferenceEl.textContent  = data.timings.inference_ms  + ' ms';
    totalEl.textContent      = data.timings.total_ms      + ' ms';

    // Top prediction
    topPathEl.textContent = data.top_class;
    const pct = (data.top_confidence * 100).toFixed(2);
    topConfEl.textContent = pct + '%';
    // animate bar after a tick
    setTimeout(() => { topBarEl.style.width = Math.min(pct, 100) + '%'; }, 80);

    // Images
    if (data.original_image) {
        originalImg.src    = data.original_image;
        overlayOriginal.src = data.original_image;
    }
    if (data.heatmap) {
        heatmapImg.src    = data.heatmap;
        overlayHeatmap.src = data.heatmap;
    }

    // Predictions table
    storedPredictions = data.predictions;
    renderTable(storedPredictions, 0);

    // Scroll to results
    setTimeout(() => resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' }), 100);
}

// ── TABLE RENDERING ──────────────────────────────────────
function renderTable(predictions, threshold) {
    predTbody.innerHTML = '';
    const sorted = Object.entries(predictions).sort((a, b) => b[1] - a[1]);
    const threshFrac = threshold / 100;

    sorted.forEach(([name, prob], i) => {
        const pct = (prob * 100).toFixed(2);
        const barW = Math.min(prob * 100 * 5, 100).toFixed(1); // scale ×5 for visibility
        const isTop = i === 0;
        const hidden = prob < threshFrac;

        const tr = document.createElement('tr');
        tr.className = [
            isTop  ? 'top-row' : '',
            hidden ? 'hidden-row' : ''
        ].join(' ').trim();

        tr.innerHTML = `
            <td class="td-rank">${String(i + 1).padStart(2, '0')}</td>
            <td class="td-name ${isTop ? 'is-top' : ''}">${name}</td>
            <td class="td-prob">${prob.toFixed(4)}</td>
            <td class="td-pct">${pct}%</td>
            <td>
                <div class="bar-wrap">
                    <div class="bar-fill ${isTop ? 'warn' : ''}" style="width:0%" data-width="${barW}%"></div>
                </div>
            </td>
        `;

        predTbody.appendChild(tr);
    });

    // Animate bars
    requestAnimationFrame(() => {
        predTbody.querySelectorAll('.bar-fill').forEach(bar => {
            bar.style.width = bar.dataset.width;
        });
    });
}

// ── THRESHOLD SLIDER ─────────────────────────────────────
threshSlider.addEventListener('input', () => {
    const v = parseInt(threshSlider.value);
    threshVal.textContent = v + '%';
    renderTable(storedPredictions, v);
});

// ── VIEWER TOGGLE ─────────────────────────────────────────
document.querySelectorAll('.toggle-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        document.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');

        if (btn.dataset.mode === 'overlay') {
            viewerGrid.style.display  = 'none';
            overlayView.style.display = 'block';
        } else {
            viewerGrid.style.display  = '';
            overlayView.style.display = 'none';
        }
    });
});

// ── OPACITY SLIDER ───────────────────────────────────────
opacitySlider.addEventListener('input', () => {
    overlayHeatmap.style.opacity = opacitySlider.value / 100;
});

// ── RESET ────────────────────────────────────────────────
resetBtn.addEventListener('click', () => {
    resultsSection.style.display = 'none';
    fileInput.value = '';
    uploadHint.textContent = '';
    topBarEl.style.width = '0%';
    threshSlider.value = 0;
    threshVal.textContent = '0%';
    storedPredictions = {};
    // Reset viewer to side-by-side
    viewerGrid.style.display  = '';
    overlayView.style.display = 'none';
    document.querySelectorAll('.toggle-btn').forEach((b, i) => {
        b.classList.toggle('active', i === 0);
    });
    window.scrollTo({ top: 0, behavior: 'smooth' });
});

// ── GLOBAL ERROR ─────────────────────────────────────────
function showGlobalError(msg) {
    const div = document.createElement('div');
    div.style.cssText = `
        position: fixed;
        top: 80px; right: 24px;
        background: #1a0a0a;
        border: 1px solid #ff6b6b;
        border-left: 4px solid #ff6b6b;
        border-radius: 10px;
        padding: 14px 18px;
        color: #ff9999;
        font-family: 'Space Mono', monospace;
        font-size: 12px;
        max-width: 340px;
        z-index: 9999;
        box-shadow: 0 8px 32px rgba(255,107,107,0.2);
        animation: fadeUp 300ms ease both;
    `;
    div.textContent = '⚠ ' + msg;
    document.body.appendChild(div);
    setTimeout(() => div.remove(), 5000);
}

/* ============================================================
   ClinicalX v2.1 — Segmentation JS
   ============================================================ */

let currentFile      = null;   // keep reference for re-segmentation
let currentModelId   = 'all';
let segColorMap      = {};
let segActiveStructs = new Set();
let currentAnalysisData = null;

// ── OVERRIDE: capture file + model on upload ──────────────────────────────
const _origProcessFile = window._origProcessFile || null;
// Wrap the existing upload logic to also store file reference
const _origFileInput = document.getElementById('fileInput');
if (_origFileInput) {
    _origFileInput.addEventListener('change', e => {
        if (e.target.files[0]) currentFile = e.target.files[0];
    });
}
const _uploadZone2 = document.getElementById('uploadZone');
if (_uploadZone2) {
    _uploadZone2.addEventListener('drop', e => {
        if (e.dataTransfer && e.dataTransfer.files[0]) currentFile = e.dataTransfer.files[0];
    }, true);
}

// ── PATCH: store analysis data + show seg panel after upload ──────────────
// We intercept the fetch response by monkey-patching displayResults
const _origDisplayResults = window.displayResults;
function displayResultsV2(data) {
    currentAnalysisData = data;
    // call original if it exists, otherwise inline
    if (typeof _origDisplayResults === 'function') {
        _origDisplayResults(data);
    } else {
        // Inline fallback (matches original script.js displayResults)
        const pct = (data.top_confidence * 100).toFixed(2);
        document.getElementById('filename').textContent   = data.filename;
        document.getElementById('preprocessTime').textContent = data.timings.preprocess_ms + ' ms';
        document.getElementById('inferenceTime').textContent  = data.timings.inference_ms  + ' ms';
        document.getElementById('totalTime').textContent      = data.timings.total_ms      + ' ms';
        document.getElementById('topPathology').textContent   = data.top_class;
        document.getElementById('topConfidence').textContent  = pct + '%';
        setTimeout(() => { document.getElementById('topBar').style.width = Math.min(pct,100)+'%'; }, 80);
        if (data.original_image) {
            document.getElementById('originalImg').src     = data.original_image;
            document.getElementById('overlayOriginal').src = data.original_image;
            document.getElementById('segOriginalImg').src  = data.original_image;
        }
        if (data.heatmap) {
            document.getElementById('heatmapImg').src    = data.heatmap;
            document.getElementById('overlayHeatmap').src = data.heatmap;
        }
        renderTableV2(data.predictions, 0);
        document.getElementById('resultsSection').style.display = 'block';
        setTimeout(() => document.getElementById('resultsSection').scrollIntoView({behavior:'smooth',block:'start'}), 100);
    }

    // Alert banner
    const banner = document.getElementById('alertBanner');
    if (banner && data.alert) {
        banner.className = 'alert-banner ' + data.alert.level;
        banner.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none"><path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z" stroke="currentColor" stroke-width="1.5"/><line x1="12" y1="9" x2="12" y2="13" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><line x1="12" y1="17" x2="12.01" y2="17" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg> ${data.alert.message}`;
        banner.style.display = 'flex';
    } else if (banner) {
        banner.style.display = 'none';
    }

    // Show segmentation panel and reset it
    const segSection = document.getElementById('segSection');
    if (segSection) {
        segSection.style.display = 'block';
        document.getElementById('segControls').style.display    = 'none';
        document.getElementById('segResultsWrap').style.display = 'none';
        document.getElementById('segLoader').style.display      = 'none';
        document.getElementById('segRunBtn').textContent        = 'Run Segmentation';
        document.getElementById('pathNumLabel').textContent     = '03';
    }

    // Set original image for seg panel
    if (data.original_image) {
        const si = document.getElementById('segOriginalImg');
        if (si) si.src = data.original_image;
    }
}
window.displayResults = displayResultsV2;

function renderTableV2(predictions, threshold) {
    const tbody = document.getElementById('predTbody');
    if (!tbody) return;
    tbody.innerHTML = '';
    const sorted = Object.entries(predictions).sort((a,b) => b[1]-a[1]);
    const thresh = threshold/100;
    sorted.forEach(([name,prob],i) => {
        const pct  = (prob*100).toFixed(2);
        const barW = Math.min(prob*100*5,100).toFixed(1);
        const tr   = document.createElement('tr');
        if (i===0) tr.classList.add('top-row');
        if (prob<thresh) tr.classList.add('hidden-row');
        tr.innerHTML = `
            <td style="font-family:var(--mono);font-size:11px;color:var(--text-3)">${String(i+1).padStart(2,'0')}</td>
            <td style="font-family:var(--sans);font-weight:${i===0?'700':'500'};color:${i===0?'var(--accent)':'var(--text)'}">${name}</td>
            <td style="font-family:var(--mono);font-size:12px;color:var(--text-2)">${prob.toFixed(4)}</td>
            <td style="font-family:var(--mono);font-size:12px;font-weight:700;color:var(--text)">${pct}%</td>
            <td><div class="bar-wrap"><div class="bar-fill ${i===0?'warn':''}" style="width:0%" data-width="${barW}%"></div></div></td>`;
        tbody.appendChild(tr);
    });
    requestAnimationFrame(() => {
        tbody.querySelectorAll('.bar-fill').forEach(b => { b.style.width = b.dataset.width; });
    });
}

// Threshold slider
const threshSlider2 = document.getElementById('threshSlider');
if (threshSlider2) {
    threshSlider2.addEventListener('input', function() {
        const v = parseInt(this.value);
        const tv = document.getElementById('threshVal');
        if (tv) tv.textContent = v + '%';
        if (currentAnalysisData) renderTableV2(currentAnalysisData.predictions, v);
    });
}

// Viewer toggle
document.querySelectorAll('.toggle-wrap .toggle-btn[data-mode]').forEach(btn => {
    btn.addEventListener('click', () => {
        btn.closest('.toggle-wrap').querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        const g = document.getElementById('viewerGrid');
        const o = document.getElementById('overlayView');
        if (btn.dataset.mode === 'overlay') { if(g)g.style.display='none'; if(o)o.style.display='block'; }
        else { if(g)g.style.display=''; if(o)o.style.display='none'; }
    });
});

const opSlider = document.getElementById('opacitySlider');
if (opSlider) opSlider.addEventListener('input', function() {
    const oh = document.getElementById('overlayHeatmap');
    if (oh) oh.style.opacity = this.value/100;
});

// PDF download
const dlBtn = document.getElementById('downloadReportBtn');
if (dlBtn) {
    dlBtn.addEventListener('click', () => {
        if (!currentAnalysisData) return;
        // Include segmentation data in report if available
        const segImg = document.getElementById('segOverlayImg');
        const payload = Object.assign({}, currentAnalysisData);
        if (segImg && segImg.src && segImg.src.startsWith('data:')) {
            payload.segmentation_image = segImg.src;
        }
        if (window._lastSegData) payload.seg_data = window._lastSegData;
        showToastV2('Generating PDF…','info');
        fetch('/api/report', {
            method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify(payload)
        })
        .then(r => r.ok ? r.blob() : r.json().then(d => { throw new Error(d.error||'PDF failed'); }))
        .then(blob => {
            const a = document.createElement('a');
            a.href = URL.createObjectURL(blob);
            a.download = `ClinicalX_Report_${Date.now()}.pdf`;
            a.click(); URL.revokeObjectURL(a.href);
            showToastV2('PDF downloaded!','ok');
        })
        .catch(err => showToastV2(err.message,'error'));
    });
}

// Reset
const resetBtn2 = document.getElementById('resetBtn');
if (resetBtn2) {
    resetBtn2.addEventListener('click', () => {
        currentAnalysisData = null; currentFile = null; window._lastSegData = null;
        document.getElementById('resultsSection').style.display = 'none';
        const fi = document.getElementById('fileInput'); if(fi) fi.value='';
        const uh = document.getElementById('uploadHint'); if(uh) uh.textContent='';
        const tb = document.getElementById('topBar');     if(tb) tb.style.width='0%';
        const ts = document.getElementById('threshSlider'); if(ts) ts.value=0;
        const tv = document.getElementById('threshVal');    if(tv) tv.textContent='0%';
        window.scrollTo({top:0,behavior:'smooth'});
    });
}

// ── SEGMENTATION ──────────────────────────────────────────────────────────
const segRunBtn  = document.getElementById('segRunBtn');
const rerunSegBtn= document.getElementById('rerunSegBtn');

async function fetchSegStructures() {
    try {
        const r = await fetch('/api/seg_structures');
        const d = await r.json();
        segColorMap = d.colors || {};
        buildStructureToggles(d.structures || []);
    } catch(e) {
        console.warn('Could not fetch seg structures', e);
    }
}

function buildStructureToggles(structures) {
    const grid = document.getElementById('segStructGrid');
    if (!grid) return;
    grid.innerHTML = '';
    segActiveStructs = new Set(structures);
    structures.forEach(name => {
        const color = segColorMap[name] || 'var(--accent)';
        const btn   = document.createElement('button');
        btn.className = 'seg-struct-btn active';
        btn.dataset.name = name;
        btn.innerHTML = `<span class="seg-struct-dot" style="background:${color}"></span>${name}`;
        btn.addEventListener('click', () => {
            btn.classList.toggle('active');
            if (btn.classList.contains('active')) segActiveStructs.add(name);
            else segActiveStructs.delete(name);
        });
        grid.appendChild(btn);
    });
}

function runSegmentation() {
    if (!currentFile) { showToastV2('Upload an image first','error'); return; }
    const segLoader      = document.getElementById('segLoader');
    const segResultsWrap = document.getElementById('segResultsWrap');
    const segControls    = document.getElementById('segControls');
    const segLegendWrap  = document.getElementById('segLegendWrap');

    segLoader.style.display      = 'flex';
    segResultsWrap.style.display = 'none';
    segControls.style.display    = 'none';

    const threshold = (parseInt(document.getElementById('segThreshSlider')?.value||'50')/100).toFixed(2);
    const selected  = segActiveStructs.size > 0 ? Array.from(segActiveStructs).join(',') : '';

    const fd = new FormData();
    fd.append('file', currentFile);
    fd.append('model_id', currentModelId);
    fd.append('threshold', threshold);
    fd.append('structures', selected);

    // Estimate download message for first run
    let elapsed = 0;
    const ticker = setInterval(() => {
        elapsed++;
        const el = document.getElementById('segLoaderText');
        if (el) el.textContent = elapsed < 10
            ? `Loading PSPNet weights (first run ~80 MB)… ${elapsed}s`
            : `Running segmentation… ${elapsed}s`;
    }, 1000);

    fetch('/api/segment', { method:'POST', body:fd })
        .then(r => r.ok ? r.json() : r.json().then(d => { throw new Error(d.error||'Seg failed'); }))
        .then(data => {
            clearInterval(ticker);
            segLoader.style.display      = 'none';
            segControls.style.display    = 'block';
            segResultsWrap.style.display = 'block';
            document.getElementById('segRunBtn').textContent = 'Re-run';

            if (data.segmentation_image) {
                document.getElementById('segOverlayImg').src = data.segmentation_image;
            }

            // Store for PDF
            window._lastSegData = data.seg_data;
            if (data.color_map) segColorMap = data.color_map;

            // Rebuild structure toggles with actual colours
            if (data.structures && data.structures.length && !document.getElementById('segStructGrid').children.length) {
                buildStructureToggles(data.structures);
            }

            // Render legend
            renderSegLegend(data.seg_data, data.color_map || segColorMap);

            showToastV2(`Segmentation done in ${data.seg_ms}ms`,'ok');
        })
        .catch(err => {
            clearInterval(ticker);
            segLoader.style.display = 'none';
            showToastV2(err.message,'error');
        });
}

function renderSegLegend(segData, colorMap) {
    const wrap = document.getElementById('segLegendWrap');
    if (!wrap) return;
    wrap.innerHTML = '';
    const sorted = Object.entries(segData).sort((a,b) => b[1]-a[1]);
    sorted.forEach(([name,cov]) => {
        const color = colorMap[name] || 'var(--accent)';
        const item  = document.createElement('div');
        item.className = `seg-legend-item${cov===0?' zero':''}`;
        item.innerHTML = `
            <span class="seg-legend-dot" style="background:${color}"></span>
            <span class="seg-legend-name">${name}</span>
            <span class="seg-legend-cov">${cov > 0 ? cov.toFixed(1)+'%' : '—'}</span>`;
        wrap.appendChild(item);
    });
}

if (segRunBtn)   segRunBtn.addEventListener('click',   runSegmentation);
if (rerunSegBtn) rerunSegBtn.addEventListener('click', runSegmentation);

// Seg threshold display
const segThreshSlider = document.getElementById('segThreshSlider');
if (segThreshSlider) {
    segThreshSlider.addEventListener('input', function() {
        const tv = document.getElementById('segThreshVal');
        if (tv) tv.textContent = this.value + '%';
    });
}

// Load structure list on page load
fetchSegStructures();

function showToastV2(msg, type) {
    const c = {error:'#ff6b6b', ok:'var(--accent)', info:'#80aaff'};
    const div = document.createElement('div');
    div.style.cssText = `position:fixed;top:80px;right:24px;z-index:9999;
        background:var(--surface);border:1px solid ${c[type]||c.info};
        border-left:4px solid ${c[type]||c.info};border-radius:10px;
        padding:12px 18px;color:var(--text);font-family:var(--mono);
        font-size:12px;max-width:320px;box-shadow:0 8px 32px rgba(0,0,0,0.4);
        animation:fadeUp 300ms ease both;`;
    div.textContent = msg;
    document.body.appendChild(div);
    setTimeout(() => div.remove(), 4000);
}

/* ============================================================
   ClinicalX v2.1 — Tab routing + Batch + History
   ============================================================ */

// ── TAB SWITCHING ─────────────────────────────────────────
document.querySelectorAll('.tab').forEach(tab => {
    tab.addEventListener('click', () => {
        document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
        document.querySelectorAll('.tab-page').forEach(p => p.classList.remove('active'));
        tab.classList.add('active');
        document.getElementById('tab-' + tab.dataset.tab).classList.add('active');
        if (tab.dataset.tab === 'history') loadHistory();
    });
});

// ── MODEL SELECTOR (Analyse tab) ──────────────────────────
let selectedModelId = 'all';
document.querySelectorAll('#modelCards .ms-card').forEach(card => {
    card.addEventListener('click', () => {
        document.querySelectorAll('#modelCards .ms-card').forEach(c => c.classList.remove('active'));
        card.classList.add('active');
        selectedModelId = card.dataset.model;
    });
});

// Patch upload to send model_id
const _origFetch = window._clinicalxUpload;
document.getElementById('fileInput')?.addEventListener('change', e => {
    if (e.target.files[0]) currentFile = e.target.files[0];
});

// ── BATCH ─────────────────────────────────────────────────
let batchFiles    = [];
let batchResults  = [];
let batchModelId  = 'all';

// Batch model selector
document.querySelectorAll('#batchModelCards .ms-card').forEach(card => {
    card.addEventListener('click', () => {
        document.querySelectorAll('#batchModelCards .ms-card').forEach(c => c.classList.remove('active'));
        card.classList.add('active');
        batchModelId = card.dataset.model;
    });
});

// Batch upload zone
const batchZone  = document.getElementById('batchUploadZone');
const batchInput = document.getElementById('batchFileInput');

document.getElementById('batchSelectBtn')?.addEventListener('click', e => { e.stopPropagation(); batchInput?.click(); });
batchZone?.addEventListener('click', () => batchInput?.click());
batchZone?.addEventListener('dragover', e => { e.preventDefault(); batchZone.classList.add('drag-over'); });
batchZone?.addEventListener('dragleave', () => batchZone.classList.remove('drag-over'));
batchZone?.addEventListener('drop', e => {
    e.preventDefault(); batchZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length) setBatchFiles(Array.from(e.dataTransfer.files));
});
batchInput?.addEventListener('change', e => {
    if (e.target.files.length) setBatchFiles(Array.from(e.target.files));
});

function setBatchFiles(files) {
    batchFiles = files.slice(0, 10);
    const hint = document.getElementById('batchHint');
    if (hint) {
        if (files.length > 10) { hint.textContent = `⚠ Only first 10 of ${files.length} files will be processed.`; hint.style.color = '#ffcc80'; }
        else { hint.textContent = `✓ ${batchFiles.length} file(s) queued`; hint.style.color = 'var(--accent)'; }
    }

    // Build queue list
    const list = document.getElementById('batchFileList');
    if (list) {
        list.innerHTML = '';
        batchFiles.forEach((f, i) => {
            list.innerHTML += `
                <div class="batch-file-item" id="bfi-${i}">
                    <span class="bfi-idx">${String(i+1).padStart(2,'0')}</span>
                    <span class="bfi-name">${f.name}</span>
                    <span class="bfi-size">${(f.size/1024).toFixed(0)} KB</span>
                    <span class="bfi-status pending" id="bfi-status-${i}">Pending</span>
                </div>`;
        });
    }

    document.getElementById('batchQueueWrap').style.display = 'block';
    document.getElementById('batchResults').style.display   = 'none';

    // Update tab badge
    const badge = document.getElementById('batchBadge');
    if (badge) { badge.textContent = batchFiles.length; badge.style.display = 'inline-flex'; }
}

document.getElementById('runBatchBtn')?.addEventListener('click', runBatch);

function runBatch() {
    if (!batchFiles.length) return;

    const fd = new FormData();
    batchFiles.forEach(f => fd.append('files', f));
    fd.append('model_id', batchModelId);

    document.getElementById('batchLoader').style.display  = 'flex';
    document.getElementById('batchResults').style.display = 'none';

    let elapsed = 0;
    const ticker = setInterval(() => {
        elapsed++;
        const el = document.getElementById('batchLoaderText');
        if (el) el.textContent = `Processing ${batchFiles.length} file(s)… ${elapsed}s`;
    }, 1000);

    fetch('/api/batch', { method: 'POST', body: fd })
        .then(r => r.ok ? r.json() : r.json().then(d => { throw new Error(d.error || 'Batch failed'); }))
        .then(data => {
            clearInterval(ticker);
            document.getElementById('batchLoader').style.display = 'none';
            if (data.success) renderBatchResults(data.results);
            else throw new Error(data.error || 'Batch failed');
        })
        .catch(err => {
            clearInterval(ticker);
            document.getElementById('batchLoader').style.display = 'none';
            showToast(err.message, 'error');
        });
}

function renderBatchResults(results) {
    batchResults = results;
    document.getElementById('batchResults').style.display = 'block';
    const tbody = document.getElementById('batchTbody');
    if (!tbody) return;
    tbody.innerHTML = '';

    results.forEach((r, i) => {
        // Update queue status
        const statusEl = document.getElementById('bfi-status-' + i);
        if (statusEl) { statusEl.className = 'bfi-status ' + (r.error ? 'error' : 'done'); statusEl.textContent = r.error ? 'Error' : 'Done'; }

        if (r.error) {
            tbody.innerHTML += `
                <tr>
                    <td style="font-family:var(--mono);font-size:11px;color:var(--text-3)">${String(i+1).padStart(2,'0')}</td>
                    <td style="font-family:var(--mono);font-size:12px;color:var(--text)">${r.filename}</td>
                    <td colspan="4" style="font-family:var(--mono);font-size:11px;color:#ff9999">Error: ${r.error}</td>
                </tr>`;
            return;
        }

        const pct   = (r.top_confidence * 100).toFixed(1);
        const level = r.alert ? r.alert.level : 'low';
        const thumb = r.original_image ? `<img src="${r.original_image}" class="preview-thumb" alt="preview">` : '—';
        tbody.innerHTML += `
            <tr>
                <td style="font-family:var(--mono);font-size:11px;color:var(--text-3)">${String(i+1).padStart(2,'0')}</td>
                <td style="font-family:var(--mono);font-size:12px;color:var(--text);max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${r.filename}">${r.filename}</td>
                <td style="font-family:var(--sans);font-weight:600;color:var(--text)">${r.top_class}</td>
                <td style="font-family:var(--mono);font-weight:700;color:var(--text)">${pct}%</td>
                <td><span class="alert-pill ${level}">${level.toUpperCase()}</span></td>
                <td>${thumb}</td>
            </tr>`;
    });

    setTimeout(() => document.getElementById('batchResults').scrollIntoView({ behavior: 'smooth', block: 'start' }), 100);
}

// CSV Export
document.getElementById('exportCsvBtn')?.addEventListener('click', () => {
    if (!batchResults.length) return;
    const rows = [['#', 'Filename', 'Top Pathology', 'Confidence', 'Alert Level', 'Model']];
    batchResults.forEach((r, i) => {
        if (r.error) rows.push([i+1, r.filename, 'ERROR', '', '', r.error]);
        else rows.push([i+1, r.filename, r.top_class, (r.top_confidence*100).toFixed(2)+'%', r.alert?.level||'', r.model_label||'']);
    });
    const csv  = rows.map(row => row.map(c => `"${String(c).replace(/"/g,'""')}"`).join(',')).join('\n');
    const blob = new Blob([csv], { type: 'text/csv' });
    const a    = document.createElement('a');
    a.href     = URL.createObjectURL(blob);
    a.download = `ClinicalX_Batch_${Date.now()}.csv`;
    a.click();
    URL.revokeObjectURL(a.href);
    showToast('CSV exported!', 'ok');
});

// Batch reset
document.getElementById('batchResetBtn')?.addEventListener('click', () => {
    batchFiles = []; batchResults = [];
    document.getElementById('batchQueueWrap').style.display = 'none';
    document.getElementById('batchResults').style.display   = 'none';
    if (batchInput) batchInput.value = '';
    const hint = document.getElementById('batchHint');
    if (hint) hint.textContent = '';
    const badge = document.getElementById('batchBadge');
    if (badge) badge.style.display = 'none';
    window.scrollTo({ top: 0, behavior: 'smooth' });
});

// ── HISTORY ───────────────────────────────────────────────
function loadHistory() {
    fetch('/api/history')
        .then(r => r.json())
        .then(data => renderHistory(data.history || []))
        .catch(() => showToast('Could not load history', 'error'));
}

function renderHistory(history) {
    const el = document.getElementById('historyContent');
    if (!el) return;

    // Update badge
    const badge = document.getElementById('historyBadge');
    if (badge) {
        if (history.length > 0) { badge.textContent = history.length; badge.style.display = 'inline-flex'; }
        else badge.style.display = 'none';
    }

    if (!history.length) {
        el.innerHTML = `<div class="empty-state">
            <svg width="44" height="44" viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="10" stroke="currentColor" stroke-width="1.5" opacity=".25"/><polyline points="12 6 12 12 16 14" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" opacity=".25"/></svg>
            <p>No analyses yet. Go to the Analyse tab and upload an X-ray.</p>
        </div>`;
        return;
    }

    el.innerHTML = '<div class="history-list">' + history.map((item, i) => {
        const pct   = item.top_confidence ? (item.top_confidence * 100).toFixed(1) : '—';
        const thumb = item.original_image
            ? `<img src="${item.original_image}" class="history-thumb" alt="thumb">`
            : `<div class="history-thumb"></div>`;
        return `
            <div class="history-item">
                ${thumb}
                <div class="history-info">
                    <div class="history-name">${item.filename || '—'}</div>
                    <div class="history-meta">${item.timestamp || ''} &nbsp;·&nbsp; ${item.model_label || 'DenseNet121'} &nbsp;·&nbsp; ${(item.file_type||'').toUpperCase()}</div>
                </div>
                <div class="history-right">
                    <div class="history-pred">${item.top_class || '—'}</div>
                    <div class="history-conf">${pct}%</div>
                </div>
            </div>`;
    }).join('') + '</div>';
}

document.getElementById('refreshHistoryBtn')?.addEventListener('click', loadHistory);

document.getElementById('clearHistoryBtn')?.addEventListener('click', () => {
    fetch('/api/history/clear', { method: 'POST' })
        .then(() => {
            loadHistory();
            const badge = document.getElementById('historyBadge');
            if (badge) badge.style.display = 'none';
            showToast('History cleared', 'ok');
        })
        .catch(() => showToast('Could not clear history', 'error'));
});

// ── TOAST ─────────────────────────────────────────────────
function showToast(msg, type) {
    const c = { error: '#ff6b6b', ok: 'var(--accent)', info: '#80aaff' };
    const div = document.createElement('div');
    div.style.cssText = `
        position:fixed;top:80px;right:24px;z-index:9999;
        background:var(--surface);
        border:1px solid ${c[type]||c.info};
        border-left:4px solid ${c[type]||c.info};
        border-radius:10px;padding:12px 18px;
        color:var(--text);font-family:var(--mono);font-size:12px;
        max-width:320px;box-shadow:0 8px 32px rgba(0,0,0,0.4);
        animation:fadeUp 300ms ease both;`;
    div.textContent = msg;
    document.body.appendChild(div);
    setTimeout(() => div.remove(), 4000);
}

/* ============================================================
   COMPARE TAB
   ============================================================ */

const MODEL_INFO = {
    all:      { label: 'All Datasets',   desc: 'NIH + CheXpert + MIMIC + PadChest' },
    chex:     { label: 'CheXpert',       desc: 'Stanford CheXpert dataset' },
    nih:      { label: 'NIH ChestX-ray', desc: 'NIH 14-class dataset' },
    mimic_nb: { label: 'MIMIC NB',       desc: 'MIMIC-CXR NegBio labels' },
};

const compareZone   = document.getElementById('compareUploadZone');
const compareInput  = document.getElementById('compareFileInput');
const compareLoader = document.getElementById('compareLoader');
const compareResults= document.getElementById('compareResults');

document.getElementById('compareSelectBtn')?.addEventListener('click', e => {
    e.stopPropagation(); compareInput?.click();
});
compareZone?.addEventListener('click', () => compareInput?.click());
compareZone?.addEventListener('dragover', e => { e.preventDefault(); compareZone.classList.add('drag-over'); });
compareZone?.addEventListener('dragleave', () => compareZone.classList.remove('drag-over'));
compareZone?.addEventListener('drop', e => {
    e.preventDefault(); compareZone.classList.remove('drag-over');
    if (e.dataTransfer.files[0]) runCompare(e.dataTransfer.files[0]);
});
compareInput?.addEventListener('change', e => {
    if (e.target.files[0]) runCompare(e.target.files[0]);
});

function runCompare(file) {
    const ext = '.' + file.name.split('.').pop().toLowerCase();
    const hint = document.getElementById('compareHint');
    if (!['.jpg','.jpeg','.png','.dcm'].includes(ext)) {
        if (hint) { hint.textContent = '❌ Invalid file type'; hint.style.color = '#ff6b6b'; }
        return;
    }
    if (hint) { hint.textContent = `✓ ${file.name}`; hint.style.color = 'var(--accent)'; }

    compareLoader.style.display  = 'flex';
    compareResults.style.display = 'none';
    compareZone.style.opacity    = '0.4';
    compareZone.style.pointerEvents = 'none';

    // Animate loader steps
    let step = 1;
    const stepEls = ['cls1','cls2','cls3','cls4'];
    stepEls.forEach((id, i) => {
        const el = document.getElementById(id);
        if (el) { el.classList.remove('active','done'); if (i===0) el.classList.add('active'); }
    });
    const stepTicker = setInterval(() => {
        step++;
        if (step > 4) { clearInterval(stepTicker); return; }
        stepEls.forEach((id, i) => {
            const el = document.getElementById(id);
            if (!el) return;
            el.classList.remove('active','done');
            if (i < step-1) el.classList.add('done');
            if (i === step-1) el.classList.add('active');
        });
        const lt = document.getElementById('compareLoaderText');
        const labels = ['All Datasets','CheXpert','NIH ChestX-ray','MIMIC NB'];
        if (lt) lt.textContent = `Running ${labels[step-1] || ''}…`;
    }, 1800);

    const fd = new FormData();
    fd.append('file', file);

    fetch('/api/compare', { method: 'POST', body: fd })
        .then(r => r.ok ? r.json() : r.json().then(d => { throw new Error(d.error || 'Compare failed'); }))
        .then(data => {
            clearInterval(stepTicker);
            compareLoader.style.display     = 'none';
            compareZone.style.opacity       = '1';
            compareZone.style.pointerEvents = '';
            if (data.success) renderCompare(data);
            else throw new Error(data.error);
        })
        .catch(err => {
            clearInterval(stepTicker);
            compareLoader.style.display     = 'none';
            compareZone.style.opacity       = '1';
            compareZone.style.pointerEvents = '';
            showToast(err.message, 'error');
        });
}

function renderCompare(data) {
    compareResults.style.display = 'block';

    // Original image
    const origImg = document.getElementById('compareOriginalImg');
    if (origImg && data.original_image) origImg.src = data.original_image;

    const grid  = document.getElementById('compareGrid');
    const tbody = document.getElementById('compareSummaryTbody');
    if (!grid || !tbody) return;
    grid.innerHTML  = '';
    tbody.innerHTML = '';

    const results = data.compare_results || {};

    // Find the highest confidence across all models to highlight winner
    let topConf = 0;
    let topModelId = null;
    Object.entries(results).forEach(([mid, res]) => {
        if (!res.error && res.top_confidence > topConf) {
            topConf = res.top_confidence;
            topModelId = mid;
        }
    });

    Object.entries(results).forEach(([mid, res]) => {
        const info  = MODEL_INFO[mid] || { label: mid, desc: '' };
        const isTop = mid === topModelId;

        if (res.error) {
            grid.innerHTML += `
                <div class="compare-card">
                    <div>
                        <div class="compare-card-model">${info.label}</div>
                        <div class="compare-card-desc">${info.desc}</div>
                    </div>
                    <div class="compare-error">⚠ ${res.error}</div>
                </div>`;
            return;
        }

        const pct  = (res.top_confidence * 100).toFixed(1);
        const barW = Math.min(res.top_confidence * 100 * 5, 100).toFixed(1);

        // Card
        grid.innerHTML += `
            <div class="compare-card ${isTop ? 'is-top' : ''}">
                <div>
                    <div class="compare-card-model">${info.label} ${isTop ? '★' : ''}</div>
                    <div class="compare-card-desc">${info.desc}</div>
                </div>
                <div class="compare-img-frame">
                    <img src="${res.heatmap || ''}" alt="Heatmap ${mid}">
                </div>
                <div>
                    <div class="compare-pathology">${res.top_class}</div>
                    <div class="compare-conf">${pct}%</div>
                    <div class="compare-mini-bar-wrap" style="margin-top:8px">
                        <div class="compare-mini-bar" style="width:0%" data-width="${barW}%"></div>
                    </div>
                </div>
            </div>`;

        // Summary table row
        tbody.innerHTML += `
            <tr ${isTop ? 'class="top-row"' : ''}>
                <td style="font-family:var(--sans);font-weight:700;color:${isTop?'var(--accent)':'var(--text)'}">${info.label} ${isTop?'★':''}</td>
                <td style="font-family:var(--mono);font-size:11px;color:var(--text-3)">${info.desc}</td>
                <td style="font-family:var(--sans);font-weight:600;color:var(--text)">${res.top_class}</td>
                <td style="font-family:var(--mono);font-weight:700;color:var(--text)">${pct}%</td>
                <td><div class="bar-wrap"><div class="bar-fill" style="width:0%" data-width="${barW}%"></div></div></td>
            </tr>`;
    });

    // Animate bars
    requestAnimationFrame(() => {
        document.querySelectorAll('.compare-mini-bar[data-width], #compareSummaryTbody .bar-fill[data-width]').forEach(el => {
            el.style.width = el.dataset.width;
        });
    });

    setTimeout(() => compareResults.scrollIntoView({ behavior: 'smooth', block: 'start' }), 100);
}

// Compare reset
document.getElementById('compareResetBtn')?.addEventListener('click', () => {
    compareResults.style.display = 'none';
    if (compareInput) compareInput.value = '';
    const hint = document.getElementById('compareHint');
    if (hint) hint.textContent = '';
    window.scrollTo({ top: 0, behavior: 'smooth' });
});
