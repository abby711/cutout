// Cutout worker: owns transformers.js and ONNX Runtime.
// Running the model here keeps the page responsive and, just as important, contains failures:
// after a WebGPU error ONNX Runtime is unusable in that JS context, so the page throws this
// worker away and starts a fresh one in CPU (wasm) mode.
//
// Messages in:  { type: 'init', mode, forceCPU }
//               { type: 'run', id, width, height, pixels: Uint8ClampedArray (RGBA) }
// Messages out: config, phase, progress, ready, load-error, result, run-error

import {
  pipeline,
  env,
  RawImage,
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';
import { chooseRuntime, extractAlpha, maskStats } from './core.js';

const TAG = '[cutout]';

env.allowLocalModels = false; // always fetch from the Hugging Face Hub (then the browser cache)

let segmenter = null;
let runtime = null;
let busy = Promise.resolve();

function post(message, transfer) {
  self.postMessage(message, transfer || []);
}

function describeError(err) {
  if (!err) return 'Unknown error';
  if (typeof err === 'string') return err;
  if (typeof err === 'number') return `ONNX Runtime error code ${err}`;
  return err.message || String(err);
}

async function detectGPU() {
  try {
    if (!('gpu' in navigator) || !navigator.gpu) {
      return { ok: false, f16: false, reason: 'WebGPU is not available in this browser' };
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { ok: false, f16: false, reason: 'No compatible GPU adapter was found' };
    return { ok: true, f16: adapter.features.has('shader-f16'), reason: '' };
  } catch (err) {
    return { ok: false, f16: false, reason: describeError(err) };
  }
}

let lastProgress = 0;
function onProgress(event) {
  if (!event) return;
  if (event.status === 'progress_total') {
    const now = performance.now();
    if (event.progress < 100 && now - lastProgress < 100) return; // ~10 updates a second is plenty
    lastProgress = now;
    post({ type: 'progress', loaded: event.loaded, total: event.total, progress: event.progress });
  } else if (event.status === 'initiate') {
    console.debug(TAG, 'fetching', event.file);
  }
}

async function init({ mode, forceCPU }) {
  const gpu = forceCPU
    ? { ok: false, f16: false, reason: 'CPU mode was chosen in settings' }
    : await detectGPU();
  runtime = chooseRuntime({ mode, forceCPU, gpu });
  console.info(TAG, 'WebGPU:', gpu.ok ? `yes (shader-f16: ${gpu.f16})` : `no (${gpu.reason})`);
  console.info(TAG, `loading ${runtime.modelId} on ${runtime.device} (${runtime.dtype})`);
  post({ type: 'config', runtime, gpu });
  post({ type: 'phase', phase: 'download' });

  const t0 = performance.now();
  try {
    segmenter = await pipeline('background-removal', runtime.modelId, {
      device: runtime.device,
      dtype: runtime.dtype,
      progress_callback: onProgress,
    });

    // On the GPU, run once on a tiny image: this compiles the shaders (so the first real photo
    // is fast) and surfaces GPU problems now, while we can still quietly fall back to the CPU.
    if (runtime.device === 'webgpu') {
      post({ type: 'phase', phase: 'warmup' });
      const tw = performance.now();
      const dummy = new RawImage(new Uint8ClampedArray(64 * 64 * 4).fill(160), 64, 64, 4);
      const out = await segmenter(dummy);
      if (!out || !out.data) throw new Error('GPU warm-up returned nothing');
      console.info(TAG, `GPU warm-up took ${Math.round(performance.now() - tw)} ms`);
    }

    const ms = performance.now() - t0;
    console.info(TAG, `model ready in ${Math.round(ms)} ms`);
    post({ type: 'ready', runtime, ms });
  } catch (err) {
    console.error(TAG, `model failed to load on ${runtime.device}:`, err);
    segmenter = null;
    post({ type: 'load-error', runtime, message: describeError(err) });
  }
}

async function run({ id, width, height, pixels }) {
  if (!segmenter) {
    post({ type: 'run-error', id, runtime, message: 'The model is not loaded yet' });
    return;
  }
  try {
    if (!(width > 0 && height > 0) || !pixels || pixels.length !== width * height * 4) {
      throw new Error(`Bad input image (${width}x${height}, ${pixels ? pixels.length : 0} bytes)`);
    }
    const t0 = performance.now();
    const data = pixels instanceof Uint8ClampedArray ? pixels : new Uint8ClampedArray(pixels);
    const input = new RawImage(data, width, height, 4);
    let out = await segmenter(input);
    if (Array.isArray(out)) out = out[0];
    if (!out || !out.data || !out.width || !out.height) throw new Error('The model returned no image');

    const mask = extractAlpha(out.data, out.channels || 4);
    const stats = maskStats(mask);
    // A perfectly flat mask from the GPU almost always means broken fp16 maths, not a real result.
    if (runtime.device === 'webgpu' && stats.min === stats.max) {
      throw new Error(`GPU returned a flat mask (all ${stats.min})`);
    }
    const ms = performance.now() - t0;
    console.info(
      TAG,
      `image ${id}: ${width}x${height} in ${Math.round(ms)} ms on ${runtime.device}, ` +
        `subject covers ${(stats.coverage * 100).toFixed(1)}%`,
    );
    post(
      { type: 'result', id, width: out.width, height: out.height, mask, ms, coverage: stats.coverage, runtime },
      [mask.buffer],
    );
  } catch (err) {
    console.error(TAG, `image ${id} failed on ${runtime && runtime.device}:`, err);
    post({ type: 'run-error', id, runtime, message: describeError(err) });
  }
}

self.addEventListener('message', (event) => {
  const msg = event.data || {};
  // Handle one message at a time, in order.
  busy = busy
    .then(() => {
      if (msg.type === 'init') return init(msg);
      if (msg.type === 'run') return run(msg);
      console.warn(TAG, 'unknown message', msg.type);
    })
    .catch((err) => console.error(TAG, 'worker handler failed:', err));
});

// Errors that escape the handlers above (for example a lost GPU device) still reach the page
// through the worker's "error" event, which treats them as a crash and recovers.
self.addEventListener('unhandledrejection', (event) => {
  console.error(TAG, 'unhandled rejection in worker:', event.reason);
});
