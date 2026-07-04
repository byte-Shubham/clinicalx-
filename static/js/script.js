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
