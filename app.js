// Cutout: main thread. UI, image decoding, previews and full-resolution export.
// The AI model lives in worker.js; pure maths lives in core.js.

import * as core from './core.js';

const TAG = '[cutout]';
const SAMPLE_URL =
  'https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/portrait-of-woman_small.jpg';
const SETTINGS_KEY = 'cutout:settings:v1';
const CACHE_NAME = 'transformers-cache'; // transformers.js default (env.cacheKey)
const IS_IOS =
  /iPad|iPhone|iPod/.test(navigator.userAgent) ||
  (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
// Canvas size limits: iOS Safari refuses canvases above ~16.7 megapixels.
const MAX_OUTPUT_PIXELS = IS_IOS ? 16_000_000 : 50_000_000;
const MAX_OUTPUT_EDGE = 16_384;
const BLUR_EDGE = 200; // the blurred background is made from a copy this small, then scaled up
const REDUCED_MOTION = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;

/* =====================================================================
 * Engine: owns the worker and the GPU -> CPU fallback.
 * ===================================================================== */

class Engine {
  constructor(onEvent) {
    this.onEvent = onEvent;
    this.worker = null;
    this.status = 'idle'; // idle | loading | ready | error
    this.runtime = null; // what the current worker is actually using
    this.gpuBroken = false; // set after a WebGPU failure; stays on CPU for this session
    this.desired = { mode: 'general', forceCPU: false };
    this._pending = null;
    this._readyPromise = null;
    this._prewarmOnly = false;
    this._seq = 0;
  }

  /** Change model or device. Returns true if something changed (in-flight work is re-queued). */
  configure(next) {
    const merged = { ...this.desired, ...next };
    if (merged.mode === this.desired.mode && merged.forceCPU === this.desired.forceCPU) return false;
    this.desired = merged;
    if (this.worker) {
      console.info(TAG, 'settings changed, restarting the model worker');
      this._kill('superseded');
    }
    this.runtime = null;
    return true;
  }

  ensureReady({ prewarm = false } = {}) {
    if (this.status === 'ready' && this.worker) return Promise.resolve();
    if (!this._readyPromise) {
      this._prewarmOnly = prewarm;
      this._readyPromise = this._loadWithFallback().finally(() => {
        this._readyPromise = null;
      });
    } else if (!prewarm) {
      this._prewarmOnly = false; // a real image is now waiting on this load
    }
    return this._readyPromise;
  }

  async run(job) {
    await this.ensureReady();
    try {
      return await this._run(job);
    } catch (err) {
      if (err.superseded) throw err;
      if (err.device === 'webgpu' && !this.gpuBroken) {
        this._fallback(err);
        await this.ensureReady();
        return await this._run(job); // retry once on the CPU
      }
      if (err.phase === 'worker') this._kill(); // a crashed CPU worker: start fresh next time
      throw err;
    }
  }

  async _loadWithFallback() {
    const forceCPU = this.desired.forceCPU || this.gpuBroken;
    try {
      await this._load(forceCPU);
    } catch (err) {
      if (err.superseded) throw err;
      if (!forceCPU && err.device === 'webgpu') {
        if (this._prewarmOnly) {
          // Don't start a different (uncached) download nobody asked for yet.
          this.gpuBroken = true;
          this._kill();
          this.runtime = null;
          this.onEvent('fallback', { message: err.message, quiet: true });
          throw err;
        }
        this._fallback(err);
        try {
          await this._load(true);
        } catch (err2) {
          if (!err2.superseded) this.status = 'error';
          throw err2;
        }
        return;
      }
      this.status = 'error';
      throw err;
    }
  }

  async _load(forceCPU) {
    this._kill();
    this._spawn();
    this.status = 'loading';
    this.onEvent('loading', { forceCPU, mode: this.desired.mode });
    const msg = await this._request({ type: 'init', mode: this.desired.mode, forceCPU });
    this.status = 'ready';
    this.runtime = msg.runtime;
    this.onEvent('ready', msg);
  }

  _run(job) {
    const id = ++this._seq;
    return this._request({ type: 'run', id, width: job.width, height: job.height, pixels: job.pixels });
  }

  _fallback(err) {
    console.warn(TAG, 'WebGPU failed, switching to CPU (wasm) in a fresh worker:', err.message);
    this.gpuBroken = true;
    this._kill();
    this.runtime = null; // the badge now shows the CPU plan until the new worker reports
    this.onEvent('fallback', { message: err.message });
  }

  _spawn() {
    this.runtime = null;
    const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    worker.addEventListener('message', (e) => this._onMessage(worker, e.data));
    worker.addEventListener('error', (e) => {
      e.preventDefault?.();
      this._onCrash(worker, e.message || 'The AI worker stopped unexpectedly');
    });
    worker.addEventListener('messageerror', () => this._onCrash(worker, 'The AI worker sent a message we could not read'));
    this.worker = worker;
  }

  _kill(reason) {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.status = 'idle';
    if (this._pending) {
      const p = this._pending;
      this._pending = null;
      const err = new Error(reason === 'superseded' ? 'Settings changed' : 'Worker stopped');
      err.superseded = reason === 'superseded';
      p.reject(err);
    }
  }

  _request(msg) {
    return new Promise((resolve, reject) => {
      if (!this.worker) {
        reject(new Error('No worker'));
        return;
      }
      this._pending = { resolve, reject };
      this.worker.postMessage(msg);
    });
  }

  _settle(ok, value) {
    const p = this._pending;
    if (!p) return;
    this._pending = null;
    if (ok) p.resolve(value);
    else p.reject(value);
  }

  _onMessage(worker, m) {
    if (worker !== this.worker || !m) return; // message from a worker we already replaced
    switch (m.type) {
      case 'config':
        this.runtime = m.runtime;
        this.onEvent('config', m);
        break;
      case 'phase':
      case 'progress':
        this.onEvent(m.type, m);
        break;
      case 'ready':
      case 'result':
        this._settle(true, m);
        break;
      case 'load-error':
      case 'run-error': {
        const err = new Error(m.message || 'Unknown error');
        err.phase = m.type === 'load-error' ? 'load' : 'run';
        err.device = m.runtime?.device ?? null;
        this._settle(false, err);
        break;
      }
      default:
        console.warn(TAG, 'unknown worker message', m.type);
    }
  }

  _onCrash(worker, message) {
    if (worker !== this.worker) return;
    console.error(TAG, 'worker error:', message);
    const err = new Error(this.runtime ? message : 'Could not load the AI library. Check your connection and try again.');
    err.phase = 'worker';
    err.device = this.runtime?.device ?? null;
    if (this._pending) {
      this._settle(false, err);
    } else {
      // Crashed while idle: start fresh next time (on the CPU if it was the GPU that failed).
      const wasGPU = err.device === 'webgpu' && !this.gpuBroken;
      this._kill();
      if (wasGPU) this._fallback(err);
    }
  }
}

/* =====================================================================
 * State
 * ===================================================================== */

const $ = (id) => document.getElementById(id);
const el = {
  modeBadge: $('modeBadge'),
  modeLong: $('modeLong'),
  modeShort: $('modeShort'),
  settingsBtn: $('settingsBtn'),
  settings: $('settings'),
  gpuStatus: $('gpuStatus'),
  clearCacheBtn: $('clearCacheBtn'),
  dropzone: $('dropzone'),
  fileInput: $('fileInput'),
  pickBtn: $('pickBtn'),
  sampleBtn: $('sampleBtn'),
  modelNote: $('modelNote'),
  pasteKey: $('pasteKey'),
  engine: $('engine'),
  engineTitle: $('engineTitle'),
  engineSub: $('engineSub'),
  engineBar: $('engineBar'),
  engineFill: $('engineFill'),
  engineBytes: $('engineBytes'),
  enginePct: $('enginePct'),
  engineActions: $('engineActions'),
  engineRetry: $('engineRetry'),
  engineCpu: $('engineCpu'),
  workspace: $('workspace'),
  queue: $('queue'),
  queueCount: $('queueCount'),
  addMoreBtn: $('addMoreBtn'),
  downloadAllBtn: $('downloadAllBtn'),
  clearAllBtn: $('clearAllBtn'),
  stageBox: $('stageBox'),
  bgCanvas: $('bgCanvas'),
  afterCanvas: $('afterCanvas'),
  beforeCanvas: $('beforeCanvas'),
  handle: $('handle'),
  overlay: $('stageOverlay'),
  overlayTitle: $('overlayTitle'),
  overlaySub: $('overlaySub'),
  overlayRetry: $('overlayRetry'),
  stageMeta: $('stageMeta'),
  stageHint: $('stageHint'),
  swatches: $('swatches'),
  bgName: $('bgName'),
  customColor: $('customColor'),
  customChip: $('customChip'),
  customRadio: $('customRadio'),
  refine: $('refine'),
  refineState: $('refineState'),
  crisp: $('crisp'),
  crispOut: $('crispOut'),
  cutoff: $('cutoff'),
  cutoffOut: $('cutoffOut'),
  refineReset: $('refineReset'),
  downloadPng: $('downloadPng'),
  downloadPngLabel: $('downloadPngLabel'),
  downloadJpg: $('downloadJpg'),
  copyBtn: $('copyBtn'),
  rerunBtn: $('rerunBtn'),
  jpgHint: $('jpgHint'),
  exportSize: $('exportSize'),
  dropOverlay: $('dropOverlay'),
  toasts: $('toasts'),
};

const settings = loadSettings();
const state = {
  items: [],
  selectedId: null,
  stageItemId: null,
  pumping: false,
  engineBlocked: false,
  engineError: null,
  engineView: { phase: 'idle', loaded: 0, total: 0 },
  gpuMain: null, // WebGPU support as seen from the page (the worker re-checks)
  modelCached: false,
  pos: 50,
  introAnim: 0,
  redrawQueued: false,
  ticker: 0,
  savingAll: false,
};
let nextId = 1;

const engine = new Engine(onEngineEvent);
engine.desired = { mode: settings.model, forceCPU: settings.device === 'cpu' };

/* =====================================================================
 * Settings
 * ===================================================================== */

function loadSettings() {
  const defaults = { device: 'auto', model: 'general', bg: 'transparent', custom: '#ffcc4d' };
  try {
    const raw = JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}') || {};
    return {
      device: raw.device === 'cpu' ? 'cpu' : 'auto',
      model: raw.model === 'people' ? 'people' : 'general',
      bg: typeof raw.bg === 'string' && raw.bg ? raw.bg : defaults.bg,
      custom: core.parseHexColor(raw.custom) ? raw.custom : defaults.custom,
    };
  } catch {
    return defaults;
  }
}

function saveSettings() {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    /* private mode or storage blocked: settings just won't persist */
  }
}

function bgFromSwatch(value) {
  if (value === 'transparent' || value === 'blur') return { type: value, swatch: value, color: null };
  if (value === 'custom') return { type: 'color', swatch: 'custom', color: settings.custom };
  if (core.parseHexColor(value)) return { type: 'color', swatch: value, color: value };
  return { type: 'transparent', swatch: 'transparent', color: null };
}

function bgLabel(bg) {
  if (bg.swatch === 'custom') return `Custom ${bg.color}`;
  const input = el.swatches.querySelector(`input[value="${CSS.escape(bg.swatch)}"]`);
  return input?.closest('label')?.title || 'Transparent';
}

/* =====================================================================
 * Small DOM helpers
 * ===================================================================== */

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
}

function freeCanvas(c) {
  if (c) {
    c.width = 0;
    c.height = 0;
  }
}

function ctx2d(canvas, read = false) {
  const ctx = canvas.getContext('2d', read ? { willReadFrequently: true } : undefined);
  if (!ctx) throw new Error('Your browser could not create a canvas this large.');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  return ctx;
}

function canvasToBlob(canvas, type, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('Could not encode the image'))), type, quality);
  });
}

function saveBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.rel = 'noopener';
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30_000);
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function toast(message, kind = 'info', ms = 4200) {
  const t = document.createElement('div');
  t.className = 'toast';
  t.dataset.kind = kind;
  t.textContent = message;
  el.toasts.appendChild(t);
  while (el.toasts.children.length > 3) el.toasts.firstElementChild.remove();
  setTimeout(() => {
    t.classList.add('leaving');
    setTimeout(() => t.remove(), 250);
  }, ms);
}

function setBusy(button, busy) {
  button.classList.toggle('is-busy', busy);
  button.disabled = busy || button.dataset.disabled === 'true';
  button.setAttribute('aria-busy', String(busy));
}

/* =====================================================================
 * Device detection, badge and settings popover
 * ===================================================================== */

async function detectGPU() {
  try {
    if (!('gpu' in navigator) || !navigator.gpu) return { ok: false, f16: false };
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { ok: false, f16: false };
    return { ok: true, f16: adapter.features.has('shader-f16') };
  } catch {
    return { ok: false, f16: false };
  }
}

/** The runtime we expect to use (the worker has the final say). */
function plannedRuntime() {
  const live = engine.runtime;
  const cpuOnly = engine.desired.forceCPU || engine.gpuBroken;
  if (live && live.mode === engine.desired.mode && (!cpuOnly || live.device === 'wasm')) return live;
  if (!state.gpuMain) return null;
  return core.chooseRuntime({
    mode: settings.model,
    forceCPU: settings.device === 'cpu' || engine.gpuBroken,
    gpu: state.gpuMain,
  });
}

function updateBadge() {
  const rt = plannedRuntime();
  let kind = 'checking';
  let long = 'Checking your device…';
  let short = 'Checking…';
  if (rt && rt.device === 'webgpu') {
    kind = 'gpu';
    long = 'Fast mode · GPU';
    short = 'GPU';
  } else if (rt) {
    kind = 'cpu';
    long = 'Compatibility mode · CPU';
    short = 'CPU';
  }
  el.modeBadge.dataset.kind = kind;
  el.modeLong.textContent = long;
  el.modeShort.textContent = short;
  el.modeBadge.setAttribute('aria-label', `${long}. Open settings`);
  el.modeBadge.title = statusLine(rt);
  el.gpuStatus.textContent = statusLine(rt);
}

function statusLine(rt) {
  if (!rt) return 'Checking whether your browser can use the GPU…';
  if (rt.mode === 'people') {
    return 'The People model is small and always runs on the CPU (about 6 s an image).';
  }
  if (engine.gpuBroken && settings.device !== 'cpu') {
    return 'The GPU failed earlier, so Cutout switched to the CPU for this visit. Reload the page to try the GPU again.';
  }
  if (settings.device === 'cpu') return 'You chose CPU mode. Each image takes around 13 s.';
  if (rt.device === 'webgpu') {
    return rt.dtype === 'fp16'
      ? 'Your browser can use the GPU (WebGPU). Images take about 1–3 s.'
      : 'Your browser can use the GPU (WebGPU) without half precision, so the model is larger (about 176 MB).';
  }
  return "WebGPU isn't available in this browser, so Cutout uses the CPU. Each image takes around 13 s.";
}

async function isModelCached(rt) {
  if (!rt || !('caches' in window)) return false;
  try {
    const cache = await caches.open(CACHE_NAME);
    return !!(await cache.match(core.modelFileURL(rt.modelId, rt.dtype)));
  } catch {
    return false;
  }
}

async function updateModelNote() {
  const rt = plannedRuntime();
  if (!rt) return;
  state.modelCached = await isModelCached(rt);
  const size = core.formatBytes(core.expectedModelBytes(rt));
  el.modelNote.classList.toggle('is-cached', state.modelCached || engine.status === 'ready');
  if (engine.status === 'ready') {
    el.modelNote.textContent = '✓ The AI model is loaded. Everything runs on this device.';
  } else if (state.modelCached) {
    el.modelNote.textContent = '✓ The AI model is already saved on this device, so Cutout starts quickly and works offline.';
  } else {
    el.modelNote.textContent = `The first image downloads the AI model once (about ${size}). After that it's cached on your device and works offline.`;
  }
}

function openSettings(open) {
  const willOpen = open ?? el.settings.hidden;
  el.settings.hidden = !willOpen;
  el.settingsBtn.setAttribute('aria-expanded', String(willOpen));
  el.modeBadge.setAttribute('aria-expanded', String(willOpen));
  if (willOpen) {
    const first = el.settings.querySelector('input:checked') || el.settings.querySelector('input');
    first?.focus();
  }
}

function syncSettingsInputs() {
  for (const input of el.settings.querySelectorAll('input[name="device"]')) input.checked = input.value === settings.device;
  for (const input of el.settings.querySelectorAll('input[name="model"]')) input.checked = input.value === settings.model;
}

function applyEngineSettings() {
  const changed = engine.configure({ mode: settings.model, forceCPU: settings.device === 'cpu' });
  updateBadge();
  updateModelNote();
  if (changed) {
    state.engineBlocked = false;
    state.engineError = null;
    state.engineView = { phase: 'idle', loaded: 0, total: 0 };
    renderEngine();
    pump();
  }
}

/* =====================================================================
 * Engine events -> engine card
 * ===================================================================== */

function onEngineEvent(type, d) {
  switch (type) {
    case 'loading':
      state.engineView = { phase: 'download', loaded: 0, total: 0 };
      state.engineError = null;
      break;
    case 'config':
      updateBadge();
      break;
    case 'phase':
      state.engineView.phase = d.phase;
      break;
    case 'progress':
      state.engineView.loaded = d.loaded;
      state.engineView.total = d.total;
      break;
    case 'ready':
      state.engineView = { phase: 'ready', loaded: 0, total: 0 };
      updateBadge();
      updateModelNote();
      break;
    case 'fallback':
      updateBadge();
      if (!d.quiet) {
        toast(
          "Your GPU couldn't run the model, so Cutout switched to Compatibility mode (CPU). It's slower but gives the same result.",
          'warn',
          7000,
        );
      }
      break;
    default:
      break;
  }
  renderEngine();
  renderStage();
}

function renderEngine() {
  const hasWork = state.items.some((i) => i.status !== 'error' || i.retryable);
  const loading = engine.status === 'loading';
  const show = state.items.length > 0 && (loading || (state.engineBlocked && state.engineError)) && hasWork;
  el.engine.hidden = !show;
  if (!show) return;

  const v = state.engineView;
  const rt = plannedRuntime();
  el.engineActions.hidden = true;
  el.engineBar.classList.remove('indeterminate');

  if (state.engineBlocked && state.engineError) {
    el.engine.dataset.state = 'error';
    el.engineTitle.textContent = "Couldn't load the AI model";
    el.engineSub.textContent = friendlyLoadError(state.engineError);
    el.engineActions.hidden = false;
    el.engineCpu.hidden = settings.device === 'cpu' || rt?.device !== 'webgpu';
    return;
  }

  const total = v.total || 0;
  const downloading = v.phase === 'download' && total > 0 && v.loaded < total;
  if (v.phase === 'warmup' || (v.phase === 'download' && total > 0 && v.loaded >= total)) {
    el.engine.dataset.state = 'warmup';
    el.engineTitle.textContent = 'Starting the AI engine…';
    el.engineSub.textContent =
      rt?.device === 'webgpu'
        ? 'Preparing your GPU. This takes a few seconds the first time.'
        : 'Preparing the CPU runtime. Nearly there.';
    el.engineBar.classList.add('indeterminate');
    el.engineBar.removeAttribute('aria-valuenow');
    el.engineBytes.textContent = total ? `${core.formatBytes(total)} ready` : '';
    el.enginePct.textContent = '';
    return;
  }

  el.engine.dataset.state = 'download';
  const size = core.formatBytes(total || core.expectedModelBytes(rt));
  if (state.modelCached) {
    el.engineTitle.textContent = 'Loading the AI model from this device';
    el.engineSub.textContent = 'It was saved on your last visit, so nothing big needs downloading. Everything runs on your device.';
  } else {
    el.engineTitle.textContent = `Downloading the AI model (${size}, one time only)`;
    el.engineSub.textContent =
      "After this it's cached in your browser, so Cutout starts at once next time and even works offline. Everything runs on your device: your images are never uploaded.";
  }
  if (downloading) {
    const p = core.formatProgress(v.loaded, total);
    el.engineFill.style.width = `${p.pct}%`;
    el.engineBar.setAttribute('aria-valuenow', String(p.pct));
    el.engineBytes.textContent = p.label;
    el.enginePct.textContent = `${p.pct}%`;
  } else {
    el.engineBar.classList.add('indeterminate');
    el.engineBar.removeAttribute('aria-valuenow');
    el.engineBytes.textContent = 'Connecting…';
    el.enginePct.textContent = '';
  }
}

function friendlyLoadError(err) {
  const msg = String(err?.message || err || '');
  if (!navigator.onLine) {
    return "You seem to be offline. The model has to download once (while you're online) before Cutout can work offline.";
  }
  if (/fetch|network|load failed|connection|CDN|library/i.test(msg)) {
    return "The download was interrupted or blocked. Check your connection (or any content blocker) and try again.";
  }
  if (/quota|storage/i.test(msg)) {
    return 'Your browser ran out of storage space for the model. Free some space and try again.';
  }
  return `Something went wrong while starting the model: ${msg}`;
}

/* =====================================================================
 * Adding and decoding images
 * ===================================================================== */

function addFiles(fileList) {
  const files = Array.from(fileList || []);
  const images = files.filter(core.looksLikeImage);
  const skipped = files.length - images.length;
  if (skipped) toast(`Skipped ${skipped} file${skipped > 1 ? 's' : ''} that ${skipped > 1 ? "aren't images" : "isn't an image"}.`, 'warn');
  if (!images.length) return;

  let first = null;
  for (const file of images) {
    const item = {
      id: nextId++,
      file,
      name: file.name || 'image.png',
      status: 'queued',
      decoded: false,
      error: null,
      retryable: true,
      source: null,
      srcURL: null,
      fullW: 0,
      fullH: 0,
      natW: 0,
      natH: 0,
      work: null,
      workW: 0,
      workH: 0,
      pixels: null,
      mask: null,
      coverage: null,
      ms: 0,
      device: null,
      model: null,
      bg: bgFromSwatch(settings.bg),
      refine: { crisp: 0, cutoff: 0 },
      blurSmall: null,
      li: null,
      thumb: null,
      removed: false,
      startedAt: 0,
    };
    item.ready = decodeItem(item);
    item.ready.catch(() => {}); // handled in processItem
    state.items.push(item);
    renderQueueItem(item);
    first ??= item;
  }
  console.info(TAG, `added ${images.length} image(s)`);
  const wasEmpty = el.workspace.hidden;
  showWorkspace(true);
  select(first.id);
  if (wasEmpty) {
    // Bring the progress card and the result area into view.
    requestAnimationFrame(() => el.dropzone.scrollIntoView({ block: 'start', behavior: REDUCED_MOTION ? 'auto' : 'smooth' }));
  }
  pump();
}

async function decodeFile(file) {
  let bitmap = null;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
  } catch {
    try {
      bitmap = await createImageBitmap(file);
    } catch {
      bitmap = null;
    }
  }
  if (bitmap && bitmap.width && bitmap.height) return { source: bitmap, width: bitmap.width, height: bitmap.height };

  // Fallback: let an <img> decode it (Safari can open HEIC this way).
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.decoding = 'async';
    img.src = url;
    await img.decode();
    if (!img.naturalWidth || !img.naturalHeight) throw new Error('empty image');
    return { source: img, width: img.naturalWidth, height: img.naturalHeight, url };
  } catch {
    URL.revokeObjectURL(url);
    const err = new Error(
      core.isHeic(file)
        ? "This browser can't open HEIC photos. Safari can, or convert it to JPG first."
        : "This file couldn't be opened as an image.",
    );
    err.friendly = true;
    throw err;
  }
}

async function decodeItem(item) {
  const d = await decodeFile(item.file);
  if (item.removed) {
    d.source.close?.();
    if (d.url) URL.revokeObjectURL(d.url);
    return;
  }
  const full = core.fitWithin(d.width, d.height, MAX_OUTPUT_EDGE, MAX_OUTPUT_PIXELS);
  const work = core.fitWithin(full.width, full.height, core.MAX_MODEL_EDGE);
  item.source = d.source;
  item.srcURL = d.url || null;
  item.natW = d.width;
  item.natH = d.height;
  item.fullW = full.width;
  item.fullH = full.height;
  item.work = makeCanvas(work.width, work.height);
  item.workW = work.width;
  item.workH = work.height;
  ctx2d(item.work, true).drawImage(d.source, 0, 0, work.width, work.height);
  item.decoded = true;
  drawThumb(item);
  renderQueueItem(item);
  if (item.id === state.selectedId) renderStage();
}

function getWorkPixels(item) {
  if (!item.pixels) item.pixels = ctx2d(item.work, true).getImageData(0, 0, item.workW, item.workH);
  return item.pixels;
}

/* =====================================================================
 * Queue processing
 * ===================================================================== */

async function pump() {
  if (state.pumping) return;
  state.pumping = true;
  startTicker();
  try {
    for (;;) {
      if (state.engineBlocked) break;
      const item = state.items.find((i) => i.status === 'queued' || i.status === 'waiting');
      if (!item) break;
      await processItem(item);
    }
  } finally {
    state.pumping = false;
    stopTicker();
    renderGlobal();
  }
}

function setStatus(item, status, error = null) {
  item.status = status;
  item.error = error;
  renderQueueItem(item);
  if (item.id === state.selectedId) renderStage();
  renderGlobal();
}

async function processItem(item) {
  try {
    await item.ready;
  } catch (err) {
    item.retryable = false;
    setStatus(item, 'error', err.friendly ? err.message : "This file couldn't be opened as an image.");
    return;
  }
  if (item.removed) return;

  if (engine.status !== 'ready') setStatus(item, 'waiting');
  renderEngine();
  try {
    await engine.ensureReady();
  } catch (err) {
    if (err.superseded) {
      if (!item.removed) setStatus(item, 'queued');
      return;
    }
    console.error(TAG, 'model failed to load:', err);
    state.engineBlocked = true;
    state.engineError = err;
    setStatus(item, 'waiting');
    renderEngine();
    return;
  }
  if (item.removed) return;

  item.startedAt = performance.now();
  setStatus(item, 'processing');
  renderEngine();
  try {
    const pixels = getWorkPixels(item);
    const res = await engine.run({ width: item.workW, height: item.workH, pixels: pixels.data });
    if (item.removed) return;
    let mask = res.mask;
    if (res.width !== item.workW || res.height !== item.workH) {
      console.warn(TAG, `mask size ${res.width}x${res.height} differs from input, resampling`);
      mask = resampleMask(mask, res.width, res.height, item.workW, item.workH);
    }
    item.mask = mask;
    item.afterDrawn = false; // redraw the preview from the new mask
    item.coverage = res.coverage ?? core.maskStats(mask).coverage;
    item.ms = res.ms;
    item.device = res.runtime?.device ?? engine.runtime?.device ?? null;
    item.model = res.runtime?.mode ?? settings.model;
    item.retryable = true;
    if (item.id !== state.selectedId) item.pixels = null; // free memory; recreated on demand
    setStatus(item, 'done');
    drawThumb(item);
    if (item.id === state.selectedId) playIntro();
  } catch (err) {
    if (err.superseded) {
      if (!item.removed) setStatus(item, 'queued');
      return;
    }
    console.error(TAG, `image "${item.name}" failed:`, err);
    item.retryable = true;
    setStatus(item, 'error', friendlyRunError(err));
  }
}

function friendlyRunError(err) {
  const msg = String(err?.message || err || '');
  if (/memory|allocation|OOM|RangeError/i.test(msg)) {
    return 'Your device ran out of memory on this image. Close other tabs and try again.';
  }
  return `The model couldn't process this image (${msg.slice(0, 140)}).`;
}

function resampleMask(mask, sw, sh, dw, dh) {
  const src = makeCanvas(sw, sh);
  ctx2d(src).putImageData(new ImageData(core.maskToGrayRGBA(mask), sw, sh), 0, 0);
  const dst = makeCanvas(dw, dh);
  const dctx = ctx2d(dst, true);
  dctx.drawImage(src, 0, 0, dw, dh);
  const out = core.grayRGBAToMask(dctx.getImageData(0, 0, dw, dh).data);
  freeCanvas(src);
  freeCanvas(dst);
  return out;
}

function rerun(item) {
  if (!item || !item.decoded) return;
  item.mask = null;
  item.coverage = null;
  item.error = null;
  setStatus(item, 'queued');
  state.engineBlocked = false;
  pump();
}

function startTicker() {
  if (state.ticker) return;
  state.ticker = setInterval(() => {
    const item = selectedItem();
    if (item && item.status === 'processing') renderOverlay(item);
  }, 500);
}

function stopTicker() {
  clearInterval(state.ticker);
  state.ticker = 0;
}

/* =====================================================================
 * Queue UI
 * ===================================================================== */

const ICON_CHECK =
  '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" d="m5 12.5 4.5 4.5L19 7.5"/></svg>';
const ICON_ALERT =
  '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" d="M12 6v8m0 4h.01"/></svg>';
const ICON_CLOCK =
  '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><circle cx="12" cy="12" r="8" fill="none" stroke="currentColor" stroke-width="2.2"/><path fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" d="M12 8v4l2.5 2"/></svg>';

function statusText(item) {
  switch (item.status) {
    case 'queued':
      return item.decoded ? 'Queued' : 'Opening…';
    case 'waiting':
      return state.engineBlocked ? 'Model unavailable' : 'Waiting for model';
    case 'processing':
      return 'Removing…';
    case 'done':
      return `Done · ${core.formatDuration(item.ms)}`;
    case 'error':
      return item.retryable ? 'Failed' : "Can't open";
    default:
      return '';
  }
}

function renderQueueItem(item) {
  if (item.removed) return;
  if (!item.li) {
    const li = document.createElement('li');
    li.className = 'q-item';
    li.innerHTML = `
      <button type="button" class="q-select">
        <span class="q-thumb"><span class="q-badge"></span></span>
        <span class="q-name"></span>
        <span class="q-status"></span>
      </button>
      <button type="button" class="q-remove">
        <svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" d="M6 6l12 12M18 6 6 18"/></svg>
      </button>`;
    li.querySelector('.q-select').addEventListener('click', () => select(item.id));
    li.querySelector('.q-remove').addEventListener('click', () => removeItem(item));
    li.querySelector('.q-name').textContent = item.name;
    li.querySelector('.q-remove').setAttribute('aria-label', `Remove ${item.name}`);
    item.li = li;
    el.queue.appendChild(li);
  }
  const li = item.li;
  const text = statusText(item);
  li.dataset.status = item.status;
  li.querySelector('.q-status').textContent = text;
  const btn = li.querySelector('.q-select');
  btn.setAttribute('aria-label', `${item.name}: ${text}`);
  if (item.id === state.selectedId) btn.setAttribute('aria-current', 'true');
  else btn.removeAttribute('aria-current');
  const badge = li.querySelector('.q-badge');
  const icon =
    item.status === 'done'
      ? ICON_CHECK
      : item.status === 'error'
        ? ICON_ALERT
        : item.status === 'queued' || item.status === 'waiting'
          ? ICON_CLOCK
          : '';
  if (badge.dataset.icon !== item.status) {
    badge.innerHTML = icon;
    badge.dataset.icon = item.status;
  }
  li.querySelector('.q-thumb').classList.toggle('checker', item.status === 'done');
}

function drawThumb(item) {
  if (!item.decoded || !item.li) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const box = Math.round(88 * dpr);
  const { width, height } = core.fitWithin(item.workW, item.workH, box);
  let canvas = item.thumb;
  if (!canvas) {
    canvas = item.thumb = makeCanvas(width, height);
    canvas.setAttribute('aria-hidden', 'true');
    canvas.style.width = `${width / dpr}px`;
    canvas.style.height = `${height / dpr}px`;
    item.li.querySelector('.q-thumb').prepend(canvas);
  }
  const ctx = ctx2d(canvas);
  ctx.clearRect(0, 0, width, height);
  if (item.status === 'done' && item.mask) {
    const img = cutoutAt(item, width, height, item.work);
    ctx.putImageData(img, 0, 0);
  } else {
    ctx.drawImage(item.work, 0, 0, width, height);
  }
}

function selectedItem() {
  return state.items.find((i) => i.id === state.selectedId) || null;
}

function select(id) {
  const prev = selectedItem();
  if (prev && prev.id !== id && prev.status !== 'processing') prev.pixels = null;
  state.selectedId = id;
  for (const item of state.items) renderQueueItem(item);
  renderStage();
  selectedItem()?.li?.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: REDUCED_MOTION ? 'auto' : 'smooth' });
}

function removeItem(item) {
  const idx = state.items.indexOf(item);
  if (idx < 0) return;
  item.removed = true;
  item.li?.remove();
  item.source?.close?.();
  if (item.srcURL) URL.revokeObjectURL(item.srcURL);
  freeCanvas(item.work);
  freeCanvas(item.blurSmall);
  freeCanvas(item.thumb);
  item.pixels = null;
  item.mask = null;
  state.items.splice(idx, 1);
  if (state.selectedId === item.id) {
    const next = state.items[idx] || state.items[idx - 1] || null;
    state.selectedId = null;
    state.stageItemId = null;
    if (next) select(next.id);
  }
  if (!state.items.length) {
    showWorkspace(false);
    state.engineBlocked = false;
  }
  renderGlobal();
  renderEngine();
}

function clearAll() {
  const n = state.items.length;
  for (const item of [...state.items]) removeItem(item);
  if (n) toast(`Cleared ${n} image${n > 1 ? 's' : ''}.`);
  el.pickBtn.focus();
}

function showWorkspace(show) {
  el.workspace.hidden = !show;
  el.dropzone.classList.toggle('compact', show);
  el.dropzone.querySelector('.drop-title').textContent = show ? 'Add more images' : 'Drop images here';
}

function renderGlobal() {
  const n = state.items.length;
  const done = state.items.filter((i) => i.status === 'done').length;
  el.queueCount.textContent = n ? `(${n})` : '';
  if (!state.savingAll) {
    el.downloadAllBtn.disabled = done < 2;
    el.downloadAllBtn.textContent = done >= 2 ? `Download all (${done})` : 'Download all';
  }
}

/* =====================================================================
 * Stage: before/after comparison
 * ===================================================================== */

function renderStage() {
  const item = selectedItem();
  if (!item) return;
  const box = el.stageBox;

  if (item.decoded && state.stageItemId !== item.id) {
    state.stageItemId = item.id;
    box.style.setProperty('--ar', String(item.workW / item.workH));
    for (const c of [el.beforeCanvas, el.afterCanvas, el.bgCanvas]) {
      c.width = item.workW;
      c.height = item.workH;
    }
    ctx2d(el.beforeCanvas).drawImage(item.work, 0, 0);
    item.afterDrawn = false;
    syncPanel(item);
    setPos(50);
  } else if (!item.decoded) {
    state.stageItemId = null;
    box.style.setProperty('--ar', '1.333');
    for (const c of [el.beforeCanvas, el.afterCanvas, el.bgCanvas]) ctx2d(c).clearRect(0, 0, c.width, c.height);
  }

  const st = item.status;
  box.dataset.state =
    st === 'done'
      ? 'done'
      : st === 'error'
        ? 'error'
        : (st === 'queued' && item.decoded) || st === 'waiting'
          ? 'queued'
          : 'busy';

  if (st === 'done') {
    el.overlay.hidden = true;
    if (!item.afterDrawn) drawAfter(item);
    applyStageBackground(item);
  } else {
    renderOverlay(item);
  }
  renderMeta(item);
  renderExportUI(item);
}

function renderOverlay(item) {
  el.overlay.hidden = false;
  el.overlayRetry.hidden = true;
  let title = '';
  let sub = '';
  switch (item.status) {
    case 'queued': {
      if (!item.decoded) {
        title = 'Opening image…';
      } else {
        const ahead = state.items.filter(
          (i) => i !== item && state.items.indexOf(i) < state.items.indexOf(item) && ['queued', 'waiting', 'processing'].includes(i.status),
        ).length;
        title = 'In the queue';
        sub = ahead ? `${ahead} image${ahead > 1 ? 's' : ''} ahead of this one` : 'Starting shortly';
      }
      break;
    }
    case 'waiting':
      title = state.engineBlocked ? 'The AI model is unavailable' : 'Getting the AI model ready…';
      sub = state.engineBlocked ? 'See the message above to try again.' : 'Progress is shown above. This only happens once.';
      break;
    case 'processing': {
      title = 'Removing background…';
      const secs = Math.floor((performance.now() - item.startedAt) / 1000);
      const rt = engine.runtime;
      const hint =
        rt?.device === 'webgpu'
          ? 'Fast mode (GPU)'
          : rt?.mode === 'people'
            ? 'People model, usually about 6 s'
            : 'Compatibility mode (CPU), usually 10–20 s';
      sub = `${secs} s · ${hint}`;
      break;
    }
    case 'error':
      title = item.retryable ? "Couldn't process this image" : "Couldn't open this file";
      sub = item.error || '';
      el.overlayRetry.hidden = !item.retryable;
      break;
    default:
      break;
  }
  el.overlayTitle.textContent = title;
  el.overlaySub.textContent = sub;
}

function renderMeta(item) {
  const parts = [];
  const name = document.createElement('strong');
  name.textContent = item.name;
  el.stageMeta.replaceChildren(name);
  if (item.decoded) parts.push(`${item.natW} × ${item.natH}`);
  if (item.status === 'done') {
    const where = item.device === 'webgpu' ? 'on the GPU' : 'on the CPU';
    const model = item.model === 'people' ? ' with the People model' : '';
    parts.push(`done in ${core.formatDuration(item.ms)} ${where}${model}`);
  }
  if (parts.length) el.stageMeta.append(` · ${parts.join(' · ')}`);

  let hint = '';
  if (item.status === 'done' && item.coverage != null) {
    if (item.coverage < 0.004) {
      hint =
        "The model didn't find a clear subject here. For portraits, try the People model in settings; otherwise try a photo where the subject stands out.";
    } else if (item.coverage > 0.995) {
      hint = 'Almost nothing was removed. Try moving “Faint areas” towards Remove more, or use a photo with a clearer background.';
    }
  }
  el.stageHint.hidden = !hint;
  el.stageHint.textContent = hint;
}

function setPos(p) {
  state.pos = core.clamp(p, 0, 100);
  const v = Math.round(state.pos);
  el.stageBox.style.setProperty('--pos', `${state.pos}%`);
  el.handle.setAttribute('aria-valuenow', String(v));
  el.handle.setAttribute('aria-valuetext', `${v}% original, ${100 - v}% cutout`);
  el.stageBox.classList.toggle('pos-low', state.pos < 20);
  el.stageBox.classList.toggle('pos-high', state.pos > 80);
}

function stopIntro() {
  if (state.introAnim) cancelAnimationFrame(state.introAnim);
  state.introAnim = 0;
}

/** After a result arrives, sweep the divider across so the change is obvious. */
function playIntro() {
  stopIntro();
  if (REDUCED_MOTION) {
    setPos(50);
    return;
  }
  const start = performance.now();
  const dur = 900;
  const from = 100;
  const to = 50;
  const step = (now) => {
    const t = Math.min(1, (now - start) / dur);
    const e = 1 - Math.pow(1 - t, 3);
    setPos(from + (to - from) * e);
    state.introAnim = t < 1 ? requestAnimationFrame(step) : 0;
  };
  setPos(from);
  state.introAnim = requestAnimationFrame(step);
}

function posFromEvent(e) {
  const r = el.stageBox.getBoundingClientRect();
  return ((e.clientX - r.left) / r.width) * 100;
}

function initComparison() {
  let dragging = false;
  el.stageBox.addEventListener('pointerdown', (e) => {
    if (el.stageBox.dataset.state !== 'done' || (e.pointerType === 'mouse' && e.button !== 0)) return;
    if (e.target.closest('button:not(.handle)')) return;
    dragging = true;
    stopIntro();
    el.stageBox.setPointerCapture(e.pointerId);
    setPos(posFromEvent(e));
    if (e.pointerType === 'mouse') e.preventDefault();
  });
  el.stageBox.addEventListener('pointermove', (e) => {
    if (dragging) setPos(posFromEvent(e));
  });
  const end = () => {
    dragging = false;
  };
  el.stageBox.addEventListener('pointerup', end);
  el.stageBox.addEventListener('pointercancel', end);
  el.handle.addEventListener('keydown', (e) => {
    const v = core.sliderKey(e.key, state.pos, { step: e.shiftKey ? 10 : 2, page: 10 });
    if (v === null) return;
    e.preventDefault();
    stopIntro();
    setPos(v);
  });
}

/* =====================================================================
 * Rendering cutouts (preview, thumbnails, export)
 * ===================================================================== */

function currentLUT(item) {
  const lut = core.refineLUT(item.refine);
  return core.isIdentityLUT(lut) ? null : lut;
}

/** Mask scaled to (w, h) as grey RGBA, using the canvas's smooth resampling. */
function scaledMaskRGBA(item, w, h) {
  const src = makeCanvas(item.workW, item.workH);
  ctx2d(src).putImageData(new ImageData(core.maskToGrayRGBA(item.mask), item.workW, item.workH), 0, 0);
  const dst = makeCanvas(w, h);
  const dctx = ctx2d(dst, true);
  dctx.drawImage(src, 0, 0, w, h);
  const data = dctx.getImageData(0, 0, w, h).data;
  freeCanvas(src);
  freeCanvas(dst);
  return data;
}

/** Cutout (RGBA with the refined mask as alpha) of `source` drawn at w x h. */
function cutoutAt(item, w, h, source) {
  const c = makeCanvas(w, h);
  const ctx = ctx2d(c, true);
  ctx.drawImage(source, 0, 0, w, h);
  const img = ctx.getImageData(0, 0, w, h);
  freeCanvas(c);
  const lut = currentLUT(item);
  if (w === item.workW && h === item.workH) {
    core.applyAlpha(img.data, item.mask, { lut, out: img.data });
  } else {
    const gray = scaledMaskRGBA(item, w, h);
    core.applyAlpha(img.data, gray, { lut, maskStride: 4, out: img.data });
  }
  return img;
}

let afterBuffer = null;
function drawAfter(item) {
  const pixels = getWorkPixels(item);
  if (!afterBuffer || afterBuffer.length !== pixels.data.length) afterBuffer = new Uint8ClampedArray(pixels.data.length);
  core.applyAlpha(pixels.data, item.mask, { lut: currentLUT(item), out: afterBuffer });
  ctx2d(el.afterCanvas).putImageData(new ImageData(afterBuffer, item.workW, item.workH), 0, 0);
  item.afterDrawn = true;
}

function scheduleRedraw() {
  if (state.redrawQueued) return;
  state.redrawQueued = true;
  requestAnimationFrame(() => {
    state.redrawQueued = false;
    const item = selectedItem();
    if (item && item.status === 'done' && item.mask) drawAfter(item);
  });
}

function ensureBlurSmall(item) {
  if (item.blurSmall) return item.blurSmall;
  const { width, height } = core.fitWithin(item.workW, item.workH, BLUR_EDGE);
  const c = makeCanvas(width, height);
  const ctx = ctx2d(c, true);
  ctx.drawImage(item.work, 0, 0, width, height);
  const img = ctx.getImageData(0, 0, width, height);
  const radius = Math.max(2, Math.round(Math.max(width, height) / 40));
  const blurred = core.boxBlurRGBA(img.data, width, height, radius, 3);
  ctx.putImageData(new ImageData(blurred, width, height), 0, 0);
  item.blurSmall = c;
  return c;
}

function applyStageBackground(item) {
  const box = el.stageBox;
  const bg = item.bg;
  if (bg.type === 'color') {
    box.dataset.bg = 'color';
    box.style.setProperty('--bgc', bg.color);
  } else if (bg.type === 'blur') {
    box.dataset.bg = 'blur';
    const ctx = ctx2d(el.bgCanvas);
    ctx.clearRect(0, 0, el.bgCanvas.width, el.bgCanvas.height);
    ctx.drawImage(ensureBlurSmall(item), 0, 0, el.bgCanvas.width, el.bgCanvas.height);
  } else {
    box.dataset.bg = 'transparent';
  }
}

/** Full-resolution export. */
async function exportBlob(item, format = 'png') {
  const W = item.fullW;
  const H = item.fullH;
  const img = cutoutAt(item, W, H, item.source);
  const out = makeCanvas(W, H);
  const ctx = ctx2d(out);
  const opaque = core.isOpaqueBackground(item.bg);
  if (opaque || format === 'jpeg') {
    const layer = makeCanvas(W, H);
    ctx2d(layer).putImageData(img, 0, 0);
    if (item.bg.type === 'blur') {
      ctx.drawImage(ensureBlurSmall(item), 0, 0, W, H);
    } else {
      ctx.fillStyle = item.bg.type === 'color' ? item.bg.color : '#ffffff';
      ctx.fillRect(0, 0, W, H);
    }
    ctx.drawImage(layer, 0, 0);
    freeCanvas(layer);
  } else {
    ctx.putImageData(img, 0, 0);
  }
  try {
    return await canvasToBlob(out, format === 'jpeg' ? 'image/jpeg' : 'image/png', 0.92);
  } finally {
    freeCanvas(out);
  }
}

/* =====================================================================
 * Side panel
 * ===================================================================== */

function syncPanel(item) {
  const input = el.swatches.querySelector(`input[value="${CSS.escape(item.bg.swatch)}"]`);
  if (input) input.checked = true;
  if (item.bg.swatch === 'custom') {
    el.customColor.value = item.bg.color;
    el.customChip.style.setProperty('--c', item.bg.color);
  }
  el.bgName.textContent = bgLabel(item.bg);
  el.crisp.value = String(item.refine.crisp);
  el.cutoff.value = String(item.refine.cutoff);
  renderRefineLabels(item);
}

function renderRefineLabels(item) {
  const { crisp, cutoff } = item.refine;
  el.crispOut.textContent = crisp === 0 ? 'Natural' : crisp === 100 ? 'Hard cut' : `${crisp}%`;
  el.cutoffOut.textContent = cutoff === 0 ? 'Unchanged' : cutoff < 0 ? `Keep +${-cutoff}` : `Remove +${cutoff}`;
  const changed = crisp !== 0 || cutoff !== 0;
  el.refineState.textContent = changed ? 'Adjusted' : 'As detected';
  el.refineReset.disabled = !changed;
}

function renderExportUI(item) {
  const done = item.status === 'done';
  const opaque = core.isOpaqueBackground(item.bg);
  el.downloadPng.disabled = !done;
  el.copyBtn.disabled = !done;
  el.downloadJpg.disabled = !done || !opaque;
  el.rerunBtn.disabled = !(item.status === 'done' || (item.status === 'error' && item.retryable));
  el.jpgHint.hidden = opaque;
  el.downloadPngLabel.textContent = opaque ? 'Download PNG' : 'Download PNG (transparent)';
  el.crisp.disabled = !done;
  el.cutoff.disabled = !done;
  if (item.decoded) {
    const capped = item.fullW !== item.natW || item.fullH !== item.natH;
    el.exportSize.textContent = capped
      ? `Downloads at ${item.fullW} × ${item.fullH} px, the largest your browser can handle.`
      : `Downloads at full resolution: ${item.fullW} × ${item.fullH} px.`;
  } else {
    el.exportSize.textContent = '';
  }
}

function initPanel() {
  el.swatches.addEventListener('change', (e) => {
    const input = e.target;
    if (!(input instanceof HTMLInputElement) || input.name !== 'bg') return;
    settings.bg = input.value;
    saveSettings();
    const item = selectedItem();
    if (!item) return;
    item.bg = bgFromSwatch(input.value);
    el.bgName.textContent = bgLabel(item.bg);
    if (item.status === 'done') applyStageBackground(item);
    renderExportUI(item);
  });

  const onCustom = () => {
    const color = el.customColor.value;
    settings.custom = color;
    settings.bg = 'custom';
    saveSettings();
    el.customChip.style.setProperty('--c', color);
    el.customRadio.checked = true;
    const item = selectedItem();
    if (!item) return;
    item.bg = bgFromSwatch('custom');
    el.bgName.textContent = bgLabel(item.bg);
    if (item.status === 'done') applyStageBackground(item);
    renderExportUI(item);
  };
  el.customColor.addEventListener('input', onCustom);
  el.customColor.addEventListener('change', onCustom);

  const onRange = (key, input) => {
    input.addEventListener('input', () => {
      const item = selectedItem();
      if (!item) return;
      item.refine[key] = Number(input.value);
      renderRefineLabels(item);
      scheduleRedraw();
    });
    input.addEventListener('change', () => {
      const item = selectedItem();
      if (item && item.status === 'done') drawThumb(item);
    });
  };
  onRange('crisp', el.crisp);
  onRange('cutoff', el.cutoff);
  el.refineReset.addEventListener('click', () => {
    const item = selectedItem();
    if (!item) return;
    item.refine = { crisp: 0, cutoff: 0 };
    syncPanel(item);
    scheduleRedraw();
    drawThumb(item);
  });

  el.downloadPng.addEventListener('click', () => download('png'));
  el.downloadJpg.addEventListener('click', () => download('jpeg'));
  el.copyBtn.addEventListener('click', copyToClipboard);
  el.rerunBtn.addEventListener('click', () => rerun(selectedItem()));
  el.overlayRetry.addEventListener('click', () => rerun(selectedItem()));
}

async function download(format) {
  const item = selectedItem();
  if (!item || item.status !== 'done') return;
  const button = format === 'jpeg' ? el.downloadJpg : el.downloadPng;
  setBusy(button, true);
  await sleep(30); // let the spinner paint before the heavy work
  try {
    const t0 = performance.now();
    const blob = await exportBlob(item, format);
    const name = core.cutoutFilename(item.name, format === 'jpeg' ? 'jpg' : 'png');
    saveBlob(blob, name);
    console.info(TAG, `exported ${name} (${item.fullW}x${item.fullH}, ${core.formatBytes(blob.size)}) in ${Math.round(performance.now() - t0)} ms`);
  } catch (err) {
    console.error(TAG, 'export failed:', err);
    toast(`Couldn't create the file: ${err.message}`, 'error');
  } finally {
    setBusy(button, false);
    renderExportUI(item);
  }
}

async function copyToClipboard() {
  const item = selectedItem();
  if (!item || item.status !== 'done') return;
  if (!navigator.clipboard?.write || typeof ClipboardItem === 'undefined') {
    toast("This browser can't copy images. Use Download instead.", 'warn');
    return;
  }
  setBusy(el.copyBtn, true);
  const blobPromise = exportBlob(item, 'png');
  try {
    try {
      // Passing a promise keeps Safari's user-gesture requirement happy.
      await navigator.clipboard.write([new ClipboardItem({ 'image/png': blobPromise })]);
    } catch (first) {
      if (first?.name === 'NotAllowedError') throw first;
      await navigator.clipboard.write([new ClipboardItem({ 'image/png': await blobPromise })]);
    }
    toast('Copied to the clipboard as a PNG.', 'ok');
  } catch (err) {
    console.error(TAG, 'copy failed:', err);
    toast("Couldn't copy the image. Your browser may have blocked clipboard access; try Download instead.", 'error');
  } finally {
    setBusy(el.copyBtn, false);
    renderExportUI(item);
  }
}

async function downloadAll() {
  const done = state.items.filter((i) => i.status === 'done');
  if (!done.length || state.savingAll) return;
  state.savingAll = true;
  el.downloadAllBtn.disabled = true;
  let saved = 0;
  try {
    for (const item of done) {
      if (item.removed) continue;
      el.downloadAllBtn.textContent = `Saving ${saved + 1} of ${done.length}…`;
      await sleep(30);
      const blob = await exportBlob(item, 'png');
      saveBlob(blob, core.cutoutFilename(item.name, 'png'));
      saved++;
      await sleep(400); // browsers drop downloads fired too close together
    }
    toast(`Saved ${saved} image${saved > 1 ? 's' : ''}. If only one arrived, allow multiple downloads for this site.`, 'ok', 6000);
  } catch (err) {
    console.error(TAG, 'download all failed:', err);
    toast(`Stopped after ${saved}: ${err.message}`, 'error');
  } finally {
    state.savingAll = false;
    renderGlobal();
  }
}

/* =====================================================================
 * Input: picker, paste, drag and drop, sample
 * ===================================================================== */

function initInput() {
  el.pickBtn.addEventListener('click', () => el.fileInput.click());
  el.addMoreBtn.addEventListener('click', () => el.fileInput.click());
  el.fileInput.addEventListener('change', () => {
    addFiles(el.fileInput.files);
    el.fileInput.value = '';
  });
  el.dropzone.addEventListener('click', (e) => {
    if (e.target.closest('button, a, input, label')) return;
    el.fileInput.click();
  });
  el.sampleBtn.addEventListener('click', trySample);

  window.addEventListener('paste', (e) => {
    const target = e.target;
    if (target instanceof HTMLElement && target.closest('input[type="text"], textarea, [contenteditable="true"]')) return;
    const files = Array.from(e.clipboardData?.files || []).filter(core.looksLikeImage);
    if (!files.length) {
      const hasText = Array.from(e.clipboardData?.types || []).includes('text/plain');
      if (hasText) toast('Paste an image (not text or a link). Copy the picture itself, then paste here.', 'warn');
      return;
    }
    e.preventDefault();
    const named = files.map((f, i) =>
      /^image\.(png|jpe?g|gif|webp)$/i.test(f.name) || !f.name
        ? new File([f], `pasted-image${files.length > 1 ? `-${i + 1}` : ''}.${(f.type.split('/')[1] || 'png').replace('jpeg', 'jpg')}`, { type: f.type })
        : f,
    );
    addFiles(named);
  });

  let depth = 0;
  const hasFiles = (e) => Array.from(e.dataTransfer?.types || []).includes('Files');
  window.addEventListener('dragenter', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth++;
    el.dropOverlay.hidden = false;
    el.dropzone.classList.add('is-over');
  });
  window.addEventListener('dragover', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
  });
  window.addEventListener('dragleave', (e) => {
    if (!hasFiles(e)) return;
    depth = Math.max(0, depth - 1);
    if (!depth) {
      el.dropOverlay.hidden = true;
      el.dropzone.classList.remove('is-over');
    }
  });
  window.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    el.dropOverlay.hidden = true;
    el.dropzone.classList.remove('is-over');
    addFiles(e.dataTransfer.files);
  });
}

async function trySample() {
  setBusy(el.sampleBtn, true);
  try {
    const res = await fetch(SAMPLE_URL, { mode: 'cors' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    addFiles([new File([blob], 'portrait-of-woman_small.jpg', { type: blob.type || 'image/jpeg' })]);
  } catch (err) {
    console.error(TAG, 'sample failed:', err);
    toast("Couldn't fetch the sample photo. Check your connection, or drop in one of your own.", 'error');
  } finally {
    setBusy(el.sampleBtn, false);
  }
}

/* =====================================================================
 * Settings popover
 * ===================================================================== */

function initSettings() {
  syncSettingsInputs();
  el.settingsBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    openSettings();
  });
  el.modeBadge.addEventListener('click', (e) => {
    e.stopPropagation();
    openSettings();
  });
  document.addEventListener('click', (e) => {
    if (!el.settings.hidden && !el.settings.contains(e.target)) openSettings(false);
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !el.settings.hidden) {
      openSettings(false);
      el.settingsBtn.focus();
    }
  });
  el.settings.addEventListener('change', (e) => {
    const input = e.target;
    if (!(input instanceof HTMLInputElement)) return;
    if (input.name === 'device') settings.device = input.value === 'cpu' ? 'cpu' : 'auto';
    if (input.name === 'model') settings.model = input.value === 'people' ? 'people' : 'general';
    saveSettings();
    applyEngineSettings();
  });
  el.clearCacheBtn.addEventListener('click', async () => {
    try {
      const deleted = 'caches' in window ? await caches.delete(CACHE_NAME) : false;
      toast(
        deleted
          ? 'Deleted the downloaded models. They will download again the next time you need them.'
          : 'There were no downloaded models to delete.',
        'ok',
      );
    } catch {
      toast("Couldn't clear the model cache in this browser.", 'error');
    }
    updateModelNote();
  });

  el.engineRetry.addEventListener('click', () => {
    state.engineBlocked = false;
    state.engineError = null;
    renderEngine();
    pump();
  });
  el.engineCpu.addEventListener('click', () => {
    settings.device = 'cpu';
    saveSettings();
    syncSettingsInputs();
    applyEngineSettings();
    state.engineBlocked = false;
    state.engineError = null;
    pump();
  });
}

/* =====================================================================
 * Start
 * ===================================================================== */

async function start() {
  const isMac = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
  el.pasteKey.textContent = isMac ? '⌘' : 'Ctrl';
  el.customColor.value = settings.custom;
  el.customChip.style.setProperty('--c', settings.custom);

  initSettings();
  initInput();
  initPanel();
  initComparison();
  el.downloadAllBtn.addEventListener('click', downloadAll);
  el.clearAllBtn.addEventListener('click', clearAll);

  state.gpuMain = await detectGPU();
  console.info(TAG, 'page sees WebGPU:', state.gpuMain.ok ? `yes (shader-f16: ${state.gpuMain.f16})` : 'no');
  updateBadge();
  await updateModelNote();

  // If the model is already cached, warm it up quietly so the first image is quick.
  if (state.modelCached && !state.items.length) {
    const warm = () =>
      engine.ensureReady({ prewarm: true }).catch((err) => {
        if (!err.superseded) console.info(TAG, 'pre-warm skipped:', err.message);
        state.engineView = { phase: 'idle', loaded: 0, total: 0 };
        renderEngine();
      });
    if ('requestIdleCallback' in window) requestIdleCallback(warm, { timeout: 2500 });
    else setTimeout(warm, 1200);
  }
}

start();
