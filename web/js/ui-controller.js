// ui-controller.js
// VideoBGRemover application controller. Connects the custom UI to the RVM
// engine wrapper, sequential video processor, compositor, and local exporter.
// The original RVM model implementation in RobustVideoMatting/ is never modified.

import { RvmEngine, detectHardwareCapabilities } from './rvm-engine.js';
import { VideoProcessor, STATE, probeContainerMeta } from './video-processor.js';
import { Compositor } from './compositor.js';
import { exportVideo, probeExportCapabilities } from './export-manager.js';
import { ModelManager } from './model-manager.js';
import { DEFAULTS, STORAGE_KEYS } from './config.js';

const $ = (id) => document.getElementById(id);

const elSourceVideo = $('sourceVideo');
const elResultCanvas = $('resultCanvas');
const elSourcePreviewWrap = $('sourcePreviewWrap');
const elResultPreviewWrap = $('resultPreviewWrap');
const elResultStage = $('resultStage');
const elResultEmpty = $('resultEmpty');
const elDropzone = $('dropzone');
const elPanelSource = $('panelSource');
const elFileInput = $('fileInput');
const elSrcPlay = $('btnSrcPlay');
const elScrubber = $('scrubber');
const elTxtTime = $('txtTime');
const elSourceMeta = $('sourceMeta');
const elResultMeta = $('resultMeta');

const elBgType = $('bgType');
const elFieldSolid = $('fieldSolid');
const elFieldBlur = $('fieldBlur');
const elFieldImage = $('fieldImage');
const elFieldVideo = $('fieldVideo');
const elBgColor = $('bgColor');
const elBgBlur = $('bgBlur');
const elTxtBlurVal = $('txtBlurVal');
const elBgImageInput = $('bgImageInput');
const elBgVideoInput = $('bgVideoInput');
const elOutRes = $('outRes');
const elDsRatio = $('dsRatio');
const elProgressBar = $('progressBar');

const elBtnRemove = $('btnRemove');
const elBtnPause = $('btnPause');
const elBtnCancel = $('btnCancel');
const elBtnExport = $('btnExport');
const elBtnReopen = $('btnReopen');
const elBtnModel = $('btnModel');
const elDotModel = $('dotModel');
const elChkCompare = $('chkCompare');
const elCompareDivider = $('compareDivider');
const elCompareSplit = $('compareSplit');

const elTxtStatus = $('txtStatus');
const elTxtProgress = $('txtProgress');
const elTxtFps = $('txtFps');
const elTxtEta = $('txtEta');
const elChipBackend = $('chipBackend');
const elChipModel = $('chipModel');
const elOffline = $('txtOffline');

const elExportFormat = $('exportFormat');
const elExportAudio = $('exportAudio');
const elNoteExport = $('noteExport');

const elDlgModel = $('dlgModel');
const elMdlStatus = $('mdlStatus');
const elMdlSize = $('mdlSize');
const elMdlHardware = $('mdlHardware');
const elBtnMdlDownload = $('btnMdlDownload');
const elBtnMdlClear = $('btnMdlClear');
const elMdlProgress = $('mdlProgress');
const elMdlProgressTxt = $('mdlProgressTxt');
const elSelBackend = $('selBackend');

function loadSetting(key, def) {
  try {
    const v = localStorage.getItem(key);
    return v != null ? v : def;
  } catch (_) {
    return def;
  }
}

function saveSetting(key, value) {
  try { localStorage.setItem(key, value); } catch (_) {}
}

// ---------- Core instances ----------

const modelManager = new ModelManager();
const engine = new RvmEngine(modelManager);
const compositor = new Compositor();
const processor = new VideoProcessor({ engine, compositor });

let modelReady = false;
let busyMode = null; // null | 'preview' | 'export'
let cancelController = null;
let currentVideoUrl = null;
let currentBgImgUrl = null;
let currentBgVidUrl = null;
let hasProcessedFrame = false;

let processingStart = 0;
let processedFrames = 0;
let emaFps = 0;
let exportCaps = null;

function formatClock(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00';
  const total = Math.floor(seconds);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

function formatBytes(bytes) {
  if (!bytes) return '—';
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function setStatus(text) { elTxtStatus.textContent = text; }

function setProgress(pct, text) {
  const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
  elProgressBar.value = clamped;
  elTxtProgress.textContent = text || `${clamped}%`;
}

function setFps(fps) {
  elTxtFps.textContent = fps > 0 ? `${fps.toFixed(1)} FPS` : '— FPS';
}

function setEta(seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0) {
    elTxtEta.textContent = '—';
    return;
  }
  elTxtEta.textContent = formatClock(seconds);
}

function resetMetrics() {
  processingStart = performance.now();
  processedFrames = 0;
  emaFps = 0;
  setFps(0);
  setEta(0);
}

function recordFrameTiming(inferenceMs, currentIndex, totalFrames) {
  processedFrames++;
  if (inferenceMs > 0) {
    const instFps = 1000 / inferenceMs;
    emaFps = emaFps === 0 ? instFps : emaFps * 0.75 + instFps * 0.25;
  } else {
    const elapsed = (performance.now() - processingStart) / 1000;
    emaFps = elapsed > 0 ? processedFrames / elapsed : 0;
  }
  setFps(emaFps);
  const remaining = Math.max(0, totalFrames - (currentIndex + 1));
  if (emaFps > 0 && remaining > 0) {
    setEta(remaining / emaFps);
  } else {
    setEta(0);
  }
}

function syncButtonStates() {
  const hasVideo = !!(processor.video && processor.totalFrames > 0);
  const active = busyMode !== null;

  elBtnRemove.disabled = active || !modelReady || !hasVideo;
  elBtnExport.disabled = active || !modelReady || !hasVideo;
  elBtnPause.disabled = busyMode !== 'preview' && !(busyMode === 'export');
  elBtnCancel.disabled = !active;
  elBtnReopen.disabled = active;
  elOutRes.disabled = active;
  elDsRatio.disabled = active;
  elExportFormat.disabled = active;
  elExportAudio.disabled = active;
  elSelBackend.disabled = active;

  elBtnRemove.textContent = busyMode === 'preview' ? 'Processing...' : 'Remove background';
  elBtnExport.textContent = busyMode === 'export' ? 'Exporting...' : 'Export video';
}

// ---------- Canvas display + Before / After split rendering ----------

function paintResultDisplay(processedCanvas) {
  const srcCanvas = processor.srcCanvas;
  const width = processedCanvas ? processedCanvas.width : compositor.lastWidth;
  const height = processedCanvas ? processedCanvas.height : compositor.lastHeight;
  if (!width || !height) return;

  if (elResultCanvas.width !== width || elResultCanvas.height !== height) {
    elResultCanvas.width = width;
    elResultCanvas.height = height;
  }
  elResultStage.hidden = false;
  elResultEmpty.hidden = true;
  hasProcessedFrame = true;

  const ctx = elResultCanvas.getContext('2d');
  ctx.clearRect(0, 0, width, height);

  const comparing = elChkCompare.checked && srcCanvas && srcCanvas.width === width;
  elCompareDivider.hidden = !comparing;
  elCompareSplit.hidden = !comparing;

  if (comparing) {
    const splitPct = Math.max(0, Math.min(100, Number(elCompareSplit.value) || 50));
    elCompareDivider.style.setProperty('--split-pos', `${splitPct}%`);
    const splitX = Math.round((width * splitPct) / 100);

    if (splitX > 0) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, splitX, height);
      ctx.clip();
      ctx.drawImage(srcCanvas, 0, 0, width, height);
      ctx.restore();
    }
    if (splitX < width) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(splitX, 0, width - splitX, height);
      ctx.clip();
      ctx.drawImage(processedCanvas || processor.dstCanvas, 0, 0, width, height);
      ctx.restore();
    }
  } else {
    ctx.drawImage(processedCanvas || processor.dstCanvas, 0, 0, width, height);
  }
}

function refreshLiveBackgroundView() {
  elResultPreviewWrap.classList.toggle('checker', elBgType.value === 'transparent');
  elResultMeta.textContent = elBgType.value === 'transparent'
    ? 'Checkerboard indicates transparency'
    : `Background preview: ${elBgType.options[elBgType.selectedIndex].text}`;

  processor.setSettings({
    bgType: elBgType.value,
    bgColor: elBgColor.value,
    bgBlur: Number(elBgBlur.value) || 20,
    outRes: elOutRes.value,
    dsRatio: elDsRatio.value
  });

  if (hasProcessedFrame && processor.recompositeLast()) {
    paintResultDisplay(processor.dstCanvas);
  }
}

elChkCompare.addEventListener('change', () => {
  if (hasProcessedFrame) paintResultDisplay(processor.dstCanvas);
});
elCompareSplit.addEventListener('input', () => {
  if (hasProcessedFrame) paintResultDisplay(processor.dstCanvas);
});

// ---------- Model & Engine initialization ----------

function updateHardwareLabel(caps) {
  if (!caps) return;
  const parts = [];
  if (caps.webgl.supported) {
    parts.push(`WebGL${caps.webgl.version}${caps.webgl.renderer ? ` (${caps.webgl.renderer})` : ''}`);
  }
  if (caps.webgpu.supported) {
    parts.push(`WebGPU (${caps.webgpu.adapter})`);
  }
  if (caps.wasm.supported) {
    parts.push(caps.wasm.simd ? 'WASM+SIMD' : 'WASM');
  }
  elMdlHardware.textContent = parts.join(' · ') || 'CPU only';
}

async function refreshModelStatusUI() {
  const cached = await modelManager.getCached();
  if (cached) {
    elChipModel.textContent = `Model: cached (${formatBytes(cached.sizeBytes)})`;
    elDotModel.style.color = 'var(--success)';
    elMdlStatus.textContent = 'Cached in IndexedDB';
    elMdlSize.textContent = formatBytes(cached.sizeBytes);
    elBtnMdlDownload.textContent = 'Re-download model';
    elBtnMdlClear.disabled = false;
  } else if (modelManager.model) {
    elChipModel.textContent = `Model: in memory (${formatBytes(modelManager.sizeBytes)})`;
    elDotModel.style.color = 'var(--success)';
    elMdlStatus.textContent = 'Loaded in memory only';
    elMdlSize.textContent = formatBytes(modelManager.sizeBytes);
    elBtnMdlDownload.textContent = 'Download model (~4.2 MB)';
    elBtnMdlClear.disabled = true;
  } else {
    elChipModel.textContent = 'Model: not downloaded';
    elDotModel.style.color = 'var(--danger)';
    elMdlStatus.textContent = 'Not downloaded';
    elMdlSize.textContent = '—';
    elBtnMdlDownload.textContent = 'Download model (~4.2 MB)';
    elBtnMdlClear.disabled = true;
  }
}

async function initEngine() {
  const preferred = loadSetting(STORAGE_KEYS.backend, DEFAULTS.backend);
  elSelBackend.value = preferred;
  elChipBackend.textContent = `Backend: ${preferred.toUpperCase()}`;

  try {
    const res = await engine.initialize(preferred);
    modelReady = true;
    elChipBackend.textContent = `Backend: ${res.backend.toUpperCase()}`;
    updateHardwareLabel(res.capabilities);
    await refreshModelStatusUI();
    setStatus(
      res.fellBack
        ? `Ready (${res.backend.toUpperCase()} fallback active).`
        : 'Ready. Load a video to remove its background.'
    );
    setProgress(0);
  } catch (err) {
    modelReady = false;
    const caps = await detectHardwareCapabilities().catch(() => null);
    updateHardwareLabel(caps);
    if (caps) {
      elChipBackend.textContent = `Backend: ${caps.recommended.toUpperCase()} (pending model)`;
    }
    await refreshModelStatusUI();
    if (err.message && err.message.includes('not downloaded')) {
      setStatus('Download the official RVM model (~4.2 MB) via Model Manager to begin.');
    } else {
      setStatus(`Engine init error: ${err.message}`);
    }
  } finally {
    syncButtonStates();
  }
}

// Model dialog listeners (registered once)
modelManager.onProgress = (pct, text) => {
  elMdlProgress.value = pct;
  elMdlProgressTxt.textContent = text;
  setProgress(pct, `${pct}%`);
};
modelManager.onStatus = (text) => setStatus(text);

elBtnModel.addEventListener('click', async () => {
  if (!downloadInFlight) elMdlProgressTxt.textContent = '';
  await refreshModelStatusUI();
  if (!engine.capabilities) {
    detectHardwareCapabilities().then(updateHardwareLabel).catch(() => {});
  } else {
    updateHardwareLabel(engine.capabilities);
  }
  elDlgModel.showModal();
});

$('btnDlgClose').addEventListener('click', () => elDlgModel.close());
$('btnHelp').addEventListener('click', () => $('dlgHelp').showModal());
$('btnHelpClose').addEventListener('click', () => $('dlgHelp').close());
$('btnLicense').addEventListener('click', () => $('dlgLicense').showModal());
$('btnLicenseClose').addEventListener('click', () => $('dlgLicense').close());

let downloadInFlight = false;
elBtnMdlDownload.addEventListener('click', async () => {
  if (downloadInFlight || busyMode !== null) return;
  downloadInFlight = true;
  elBtnMdlDownload.disabled = true;
  elBtnMdlClear.disabled = true;
  elMdlProgress.hidden = false;
  elMdlProgress.value = 0;

  try {
    const preferred = elSelBackend.value || DEFAULTS.backend;
    await engine.activateBackend(preferred);
    await modelManager.downloadAndLoad();
    await initEngine();
    await refreshModelStatusUI();
    elMdlProgressTxt.textContent = 'Model downloaded, cached, and ready.';
  } catch (err) {
    setStatus(`Model download failed: ${err.message}`);
    elMdlProgressTxt.textContent = `Download failed: ${err.message}`;
  } finally {
    downloadInFlight = false;
    elBtnMdlDownload.disabled = false;
    elMdlProgress.hidden = true;
    await refreshModelStatusUI();
    syncButtonStates();
  }
});

elBtnMdlClear.addEventListener('click', async () => {
  if (busyMode !== null || downloadInFlight) return;
  engine.dispose();
  await modelManager.clearCache();
  modelReady = false;
  elMdlProgressTxt.textContent = '';
  await refreshModelStatusUI();
  syncButtonStates();
  setStatus('Model cache cleared. Download the model again when ready.');
});

elSelBackend.addEventListener('change', async (e) => {
  if (busyMode !== null) return;
  saveSetting(STORAGE_KEYS.backend, e.target.value);
  setStatus(`Switching backend to ${e.target.value.toUpperCase()}...`);
  await initEngine();
});

// ---------- Video upload & source preview ----------

function isVideoFile(file) {
  if (!file) return false;
  if (file.type && file.type.startsWith('video/')) return true;
  return /\.(mp4|webm|mov|m4v|mkv|avi|ogv)$/i.test(file.name);
}

elDropzone.addEventListener('click', () => elFileInput.click());
elDropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    elFileInput.click();
  }
});

['dragenter', 'dragover'].forEach((ev) => {
  elPanelSource.addEventListener(ev, (e) => {
    e.preventDefault();
    elDropzone.classList.add('drag-over');
  });
});
['dragleave', 'drop'].forEach((ev) => {
  elPanelSource.addEventListener(ev, (e) => {
    e.preventDefault();
    elDropzone.classList.remove('drag-over');
  });
});
elPanelSource.addEventListener('drop', (e) => {
  if (busyMode !== null) return;
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  if (!isVideoFile(file)) {
    setStatus('Unsupported file. Please choose a video file (MP4, WebM, MOV).');
    return;
  }
  loadFile(file);
});

elFileInput.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (file) loadFile(file);
});

elBtnReopen.addEventListener('click', () => {
  if (busyMode !== null) return;
  elFileInput.value = '';
  elFileInput.click();
});

window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('drop', (e) => e.preventDefault());

async function loadFile(file) {
  if (busyMode !== null) return;
  setStatus(`Opening ${file.name}...`);
  processor.totalFrames = 0;
  elSourceMeta.textContent = '';
  syncButtonStates();

  if (currentVideoUrl) {
    URL.revokeObjectURL(currentVideoUrl);
    currentVideoUrl = null;
  }
  currentVideoUrl = URL.createObjectURL(file);
  elSourceVideo.src = currentVideoUrl;
  elSourceVideo.load();

  try {
    await new Promise((resolve, reject) => {
      elSourceVideo.addEventListener('loadedmetadata', resolve, { once: true });
      elSourceVideo.addEventListener('error', () => reject(new Error('Unsupported video codec or corrupted file.')), { once: true });
    });
  } catch (err) {
    setStatus(err.message);
    return;
  }

  const meta = await probeContainerMeta(file);
  const vw = elSourceVideo.videoWidth;
  const vh = elSourceVideo.videoHeight;
  const fps = meta.fps || 30;
  const duration = elSourceVideo.duration || 0;

  processor.setSource(elSourceVideo, { file, fps, duration, hasAudio: meta.hasAudio });

  const audioBadge = meta.hasAudio === true ? ' · Audio' : (meta.hasAudio === false ? ' · No audio' : '');
  elSourceMeta.textContent = `${file.name} · ${vw}×${vh} · ${fps} fps · ${formatClock(duration)}${audioBadge}`;
  elTxtTime.textContent = `0:00 / ${formatClock(duration)}`;
  elScrubber.value = '0';

  elDropzone.hidden = true;
  elSourcePreviewWrap.hidden = false;
  elBtnReopen.hidden = false;

  hasProcessedFrame = false;
  elResultStage.hidden = true;
  elResultEmpty.hidden = false;
  elCompareDivider.hidden = true;
  elCompareSplit.hidden = true;
  elChkCompare.checked = false;

  resetMetrics();
  setProgress(0, '0%');
  syncButtonStates();
  setStatus(modelReady ? 'Video loaded. Ready to remove background or export.' : 'Video loaded. Download RVM model first.');
}

elSrcPlay.addEventListener('click', () => {
  if (!elSourceVideo.src) return;
  if (elSourceVideo.paused) elSourceVideo.play().catch(() => {});
  else elSourceVideo.pause();
});
elSourceVideo.addEventListener('play', () => { elSrcPlay.textContent = '⏸'; });
elSourceVideo.addEventListener('pause', () => { elSrcPlay.textContent = '▶'; });
elSourceVideo.addEventListener('ended', () => { elSrcPlay.textContent = '▶'; });

elScrubber.addEventListener('input', () => {
  if (!processor.duration) return;
  const pct = Number(elScrubber.value) / 1000;
  elSourceVideo.currentTime = pct * processor.duration;
});
elSourceVideo.addEventListener('timeupdate', () => {
  if (!processor.duration) return;
  elScrubber.value = String(Math.round((elSourceVideo.currentTime / processor.duration) * 1000));
  elTxtTime.textContent = `${formatClock(elSourceVideo.currentTime)} / ${formatClock(processor.duration)}`;
});

// ---------- Background & Settings ----------

function updateBgFieldVisibility() {
  const v = elBgType.value;
  elFieldSolid.classList.toggle('hidden', v !== 'solid');
  elFieldBlur.classList.toggle('hidden', v !== 'blur');
  elFieldImage.classList.toggle('hidden', v !== 'image');
  elFieldVideo.classList.toggle('hidden', v !== 'video');
  refreshLiveBackgroundView();
}

elBgType.addEventListener('change', () => {
  saveSetting(STORAGE_KEYS.bgType, elBgType.value);
  updateBgFieldVisibility();
});
elBgColor.addEventListener('input', () => {
  saveSetting(STORAGE_KEYS.bgColor, elBgColor.value);
  refreshLiveBackgroundView();
});
elBgBlur.addEventListener('input', () => {
  elTxtBlurVal.textContent = `${elBgBlur.value}px`;
  saveSetting(STORAGE_KEYS.bgBlur, elBgBlur.value);
  refreshLiveBackgroundView();
});
elOutRes.addEventListener('change', () => {
  saveSetting(STORAGE_KEYS.outRes, elOutRes.value);
  processor.setSettings({ outRes: elOutRes.value });
});
elDsRatio.addEventListener('change', () => {
  saveSetting(STORAGE_KEYS.dsRatio, elDsRatio.value);
  processor.setSettings({ dsRatio: elDsRatio.value });
});
elExportFormat.addEventListener('change', () => {
  saveSetting(STORAGE_KEYS.exportFormat, elExportFormat.value);
  updateExportNote();
});
elExportAudio.addEventListener('change', () => saveSetting(STORAGE_KEYS.exportAudio, elExportAudio.value));

elBgImageInput.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  if (currentBgImgUrl) URL.revokeObjectURL(currentBgImgUrl);
  currentBgImgUrl = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    processor.setBgImage(img);
    setStatus(`Background image loaded (${img.naturalWidth}×${img.naturalHeight}).`);
    refreshLiveBackgroundView();
  };
  img.onerror = () => setStatus('Failed to load background image.');
  img.src = currentBgImgUrl;
});

elBgVideoInput.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  if (currentBgVidUrl) URL.revokeObjectURL(currentBgVidUrl);
  currentBgVidUrl = URL.createObjectURL(file);
  const vid = document.createElement('video');
  vid.preload = 'auto';
  vid.muted = true;
  vid.playsInline = true;
  vid.loop = true;
  let bgReady = false;
  const onBgReady = () => {
    if (bgReady || vid.readyState < 2) return;
    bgReady = true;
    processor.setBgVideo(vid);
    if (busyMode === 'preview' && !processor.paused) {
      vid.play().catch(() => {});
    }
    setStatus(`Background video loaded (${vid.videoWidth}×${vid.videoHeight}).`);
    refreshLiveBackgroundView();
  };
  vid.addEventListener('loadeddata', onBgReady);
  vid.addEventListener('canplay', onBgReady);
  vid.onerror = () => setStatus('Failed to load background video.');
  vid.src = currentBgVidUrl;
  vid.load();
});

// Restore persisted settings
elBgType.value = loadSetting(STORAGE_KEYS.bgType, DEFAULTS.bgType);
elBgColor.value = loadSetting(STORAGE_KEYS.bgColor, DEFAULTS.bgColor);
elBgBlur.value = loadSetting(STORAGE_KEYS.bgBlur, String(DEFAULTS.bgBlur));
elTxtBlurVal.textContent = `${elBgBlur.value}px`;
elOutRes.value = loadSetting(STORAGE_KEYS.outRes, DEFAULTS.outRes);
elDsRatio.value = loadSetting(STORAGE_KEYS.dsRatio, DEFAULTS.dsRatio);
elExportFormat.value = loadSetting(STORAGE_KEYS.exportFormat, DEFAULTS.exportFormat);
elExportAudio.value = loadSetting(STORAGE_KEYS.exportAudio, DEFAULTS.exportAudio);
updateBgFieldVisibility();

// ---------- Preview Processing ----------

processor.onProgress = (pct, text) => setProgress(pct, text);
processor.onStatus = (text) => setStatus(text);
processor.onFrame = ({ canvas, index, totalFrames, time, inferenceMs }) => {
  paintResultDisplay(canvas);
  if (processor.duration > 0) {
    elScrubber.value = String(Math.round((time / processor.duration) * 1000));
    elTxtTime.textContent = `${formatClock(time)} / ${formatClock(processor.duration)}`;
  }
  recordFrameTiming(inferenceMs, index, totalFrames);
};

elBtnRemove.addEventListener('click', async () => {
  if (!modelReady || !processor.video || busyMode !== null) return;

  processor.setSettings({
    bgType: elBgType.value,
    bgColor: elBgColor.value,
    bgBlur: Number(elBgBlur.value) || 20,
    outRes: elOutRes.value,
    dsRatio: elDsRatio.value
  });

  busyMode = 'preview';
  elBtnPause.textContent = 'Pause';
  resetMetrics();
  setProgress(0, '0%');
  cancelController = new AbortController();
  syncButtonStates();

  try {
    await processor.runPreview({ signal: cancelController.signal });
  } catch (err) {
    if (err.name === 'AbortError') {
      setStatus('Processing canceled.');
    } else {
      setStatus(`Processing error: ${err.message}`);
      console.error(err);
    }
  } finally {
    busyMode = null;
    cancelController = null;
    elBtnPause.textContent = 'Pause';
    syncButtonStates();
  }
});

elBtnPause.addEventListener('click', () => {
  if (busyMode === null) return;
  if (processor.paused) {
    processor.resume();
    elBtnPause.textContent = 'Pause';
  } else {
    processor.pause();
    elBtnPause.textContent = 'Resume';
  }
});

elBtnCancel.addEventListener('click', () => {
  if (busyMode === null) return;
  processor.cancel();
  cancelController?.abort();
});

// ---------- Export ----------

function updateExportNote() {
  if (!exportCaps) return;
  const fmt = elExportFormat.value;
  if (fmt === 'mp4') {
    elNoteExport.textContent = exportCaps.mp4.supported
      ? `MP4 H.264 ready (${exportCaps.mp4.method}). Transparent preview pixels composite onto black in MP4.`
      : 'MP4 encoding is unavailable in this browser; select WebM or PNG sequence.';
  } else if (fmt === 'webm-alpha') {
    elNoteExport.textContent = exportCaps.webmAlpha.supported
      ? `WebM VP9 alpha ready (${exportCaps.webmAlpha.method}). Preserves transparency with Transparent background.`
      : 'WebM VP9 encoding is unavailable in this browser; select PNG sequence.';
  } else {
    elNoteExport.textContent = 'PNG sequence (.zip) preserves full RGBA alpha transparency on every browser.';
  }
}

async function initExportCapabilities() {
  exportCaps = await probeExportCapabilities();
  for (const opt of elExportFormat.options) {
    const ok = opt.value === 'png'
      ? exportCaps.png.supported
      : opt.value === 'mp4'
        ? exportCaps.mp4.supported
        : exportCaps.webmAlpha.supported;
    opt.disabled = !ok;
    if (!ok && !opt.text.includes('(unsupported)')) {
      opt.text += ' (unsupported)';
    }
  }
  if (elExportFormat.selectedOptions[0]?.disabled) {
    const firstValid = Array.from(elExportFormat.options).find((o) => !o.disabled);
    if (firstValid) elExportFormat.value = firstValid.value;
  }
  updateExportNote();
}

elBtnExport.addEventListener('click', async () => {
  if (!modelReady || !processor.video || processor.totalFrames === 0 || busyMode !== null) return;

  const format = elExportFormat.value;
  const keepAudio = elExportAudio.value === 'keep';

  processor.setSettings({
    bgType: elBgType.value,
    bgColor: elBgColor.value,
    bgBlur: Number(elBgBlur.value) || 20,
    outRes: elOutRes.value,
    dsRatio: elDsRatio.value
  });

  busyMode = 'export';
  elBtnPause.textContent = 'Pause';
  resetMetrics();
  setProgress(0, '0%');
  cancelController = new AbortController();
  syncButtonStates();

  // Temporarily observe frames during export to update live preview & FPS/ETA.
  const prevOnFrame = processor.onFrame;
  processor.onFrame = ({ canvas, index, totalFrames, inferenceMs }) => {
    paintResultDisplay(canvas);
    recordFrameTiming(inferenceMs, index, totalFrames);
  };

  try {
    await exportVideo({
      processor,
      format,
      keepAudio,
      onProgress: (pct, text) => {
        setProgress(pct, text);
        if (Number(pct) >= 100) {
          setEta(0);
          return;
        }
        // Fallback FPS/ETA when exporter does not emit processor.onFrame timing.
        if (processedFrames === 0 && text) {
          const m = text.match(/(\d+) \/ (\d+)/);
          if (m) {
            const idx = parseInt(m[1], 10);
            const total = parseInt(m[2], 10);
            const elapsed = (performance.now() - processingStart) / 1000;
            if (idx > 0 && elapsed > 0) {
              const instFps = idx / elapsed;
              emaFps = emaFps === 0 ? instFps : emaFps * 0.75 + instFps * 0.25;
              setFps(emaFps);
              const remaining = Math.max(0, total - idx);
              setEta(emaFps > 0 && remaining > 0 ? remaining / emaFps : 0);
            }
          }
        }
      },
      onStatus: setStatus,
      signal: cancelController.signal
    });
  } catch (err) {
    if (err.name === 'AbortError') {
      setStatus('Export canceled.');
    } else {
      setStatus(`Export failed: ${err.message}`);
      console.error(err);
    }
  } finally {
    processor.onFrame = prevOnFrame;
    busyMode = null;
    cancelController = null;
    elBtnPause.textContent = 'Pause';
    syncButtonStates();
  }
});

// ---------- Boot & Offline status ----------

function updateOfflineBadge() {
  const swReady = !!(navigator.serviceWorker && navigator.serviceWorker.controller);
  if (!navigator.onLine) {
    elOffline.textContent = modelReady
      ? 'Offline mode (app + RVM model cached locally)'
      : 'Offline (model not cached yet)';
  } else {
    elOffline.textContent = modelReady && swReady
      ? 'Online · Offline-ready (app + model cached)'
      : modelReady
        ? 'Online · Model cached locally'
        : 'Online · Local browser processing';
  }
}

async function boot() {
  processor.init();
  await initExportCapabilities();
  await initEngine();
  updateOfflineBadge();
  window.addEventListener('online', updateOfflineBadge);
  window.addEventListener('offline', updateOfflineBadge);
  if (navigator.serviceWorker) {
    navigator.serviceWorker.addEventListener('controllerchange', updateOfflineBadge);
  }
}

boot().catch((err) => {
  setStatus(`Startup failed: ${err.message}`);
  console.error(err);
});
