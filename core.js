// Cutout: pure, DOM-free helpers shared by the page (app.js) and the worker (worker.js).
// Everything here is deterministic and is unit-tested in Node.

/** The model sees a copy of the photo whose long edge is at most this many pixels. */
export const MAX_MODEL_EDGE = 2048;

/**
 * Models Cutout can use. Sizes are the approximate one-time download in bytes per dtype.
 * `gpu: false` means the model always runs on the CPU (wasm).
 */
export const MODELS = Object.freeze({
  general: Object.freeze({
    id: 'onnx-community/ormbg-ONNX',
    name: 'ORMBG',
    label: 'General',
    gpu: true,
    sizes: Object.freeze({ fp16: 88e6, fp32: 176e6, q8: 44e6 }),
  }),
  people: Object.freeze({
    id: 'Xenova/modnet',
    name: 'MODNet',
    label: 'People',
    gpu: false,
    sizes: Object.freeze({ q8: 7e6 }),
  }),
});

const DTYPE_SUFFIX = Object.freeze({ fp32: '', fp16: '_fp16', q8: '_quantized' });

/**
 * Decide where and how to run a model.
 * @param {{mode?: string, forceCPU?: boolean, gpu?: {ok: boolean, f16?: boolean} | null}} opts
 * @returns {{mode: string, modelId: string, device: 'webgpu'|'wasm', dtype: 'fp16'|'fp32'|'q8'}}
 */
export function chooseRuntime({ mode = 'general', forceCPU = false, gpu = null } = {}) {
  const key = Object.prototype.hasOwnProperty.call(MODELS, mode) ? mode : 'general';
  const model = MODELS[key];
  if (!forceCPU && model.gpu && gpu && gpu.ok) {
    return { mode: key, modelId: model.id, device: 'webgpu', dtype: gpu.f16 ? 'fp16' : 'fp32' };
  }
  return { mode: key, modelId: model.id, device: 'wasm', dtype: 'q8' };
}

/** Approximate download size in bytes for a runtime, or null if unknown. */
export function expectedModelBytes(runtime) {
  const model = runtime && MODELS[runtime.mode];
  if (!model) return null;
  return model.sizes[runtime.dtype] ?? null;
}

/** URL of the ONNX weights for a model and dtype (also the key transformers.js uses in Cache Storage). */
export function modelFileURL(modelId, dtype) {
  const suffix = DTYPE_SUFFIX[dtype] ?? '';
  return `https://huggingface.co/${modelId}/resolve/main/onnx/model${suffix}.onnx`;
}

export function clamp(value, min, max) {
  return value < min ? min : value > max ? max : value;
}

/**
 * Scale (width, height) down, never up, so the long edge is <= maxEdge and the area is <= maxPixels.
 * @returns {{width: number, height: number, scale: number}}
 */
export function fitWithin(width, height, maxEdge = Infinity, maxPixels = Infinity) {
  if (!(width > 0 && height > 0) || !Number.isFinite(width) || !Number.isFinite(height)) {
    throw new RangeError('Image has no size');
  }
  let scale = Math.min(1, maxEdge / Math.max(width, height));
  if (width * height * scale * scale > maxPixels) {
    scale = Math.sqrt(maxPixels / (width * height));
  }
  if (scale >= 1) return { width, height, scale: 1 };
  const w = Math.max(1, Math.floor(width * scale + 1e-6));
  const h = Math.max(1, Math.floor(height * scale + 1e-6));
  return { width: w, height: h, scale: w / width };
}

/**
 * Pull one channel out of an interleaved image (the alpha channel by default).
 * @param {ArrayLike<number>} data interleaved pixels
 * @param {number} channels channels per pixel (1-4)
 * @returns {Uint8ClampedArray} one byte per pixel
 */
export function extractAlpha(data, channels = 4) {
  if (!(channels >= 1 && channels <= 4)) throw new RangeError(`Unsupported channel count: ${channels}`);
  const n = Math.floor(data.length / channels);
  const out = new Uint8ClampedArray(n);
  if (channels === 3) {
    out.fill(255); // no alpha channel: fully opaque
    return out;
  }
  const offset = channels === 1 ? 0 : channels - 1;
  for (let i = 0, j = offset; i < n; i++, j += channels) out[i] = data[j];
  return out;
}

/** Turn a 1-byte-per-pixel mask into an opaque grey RGBA image (for resampling on a canvas). */
export function maskToGrayRGBA(mask) {
  const out = new Uint8ClampedArray(mask.length * 4);
  for (let i = 0, j = 0; i < mask.length; i++, j += 4) {
    const v = mask[i];
    out[j] = v;
    out[j + 1] = v;
    out[j + 2] = v;
    out[j + 3] = 255;
  }
  return out;
}

/** Read a mask back from a grey RGBA image (red channel). */
export function grayRGBAToMask(rgba) {
  return extractRed(rgba);
}

function extractRed(rgba) {
  const n = rgba.length >> 2;
  const out = new Uint8ClampedArray(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) out[i] = rgba[j];
  return out;
}

/**
 * Build a 256-entry lookup table that refines a soft alpha mask.
 *  - crisp 0..100: 0 keeps the model's soft edge, 100 makes a hard cut.
 *  - cutoff -100..100: negative keeps more of faint areas, positive removes more.
 * Defaults give the identity. 0 always maps to 0 and 255 to 255, and the curve never decreases.
 */
export function refineLUT({ crisp = 0, cutoff = 0 } = {}) {
  const lut = new Uint8ClampedArray(256);
  const c = clamp(Number(crisp) || 0, 0, 100);
  const k = clamp(Number(cutoff) || 0, -100, 100);
  const gamma = Math.pow(2, k / 50); // 0.25 .. 4
  const width = Math.max(1 / 255, 1 - c / 100);
  const lo = 0.5 - width / 2;
  for (let a = 0; a < 256; a++) {
    const t = Math.pow(a / 255, gamma);
    lut[a] = Math.round(clamp((t - lo) / width, 0, 1) * 255);
  }
  lut[0] = 0;
  lut[255] = 255;
  return lut;
}

/** True when a LUT does nothing. */
export function isIdentityLUT(lut) {
  for (let i = 0; i < 256; i++) if (lut[i] !== i) return false;
  return true;
}

/**
 * Write a mask into the alpha channel of an RGBA image, keeping the original colours.
 * The new alpha is original alpha x refined mask, so already-transparent pixels stay transparent.
 * @param {Uint8ClampedArray} rgba source pixels (RGBA)
 * @param {ArrayLike<number>} mask mask values, one every `maskStride` entries
 * @param {{lut?: ArrayLike<number> | null, maskStride?: number, out?: Uint8ClampedArray}} [opts]
 *   `out` may be `rgba` itself to work in place.
 */
export function applyAlpha(rgba, mask, { lut = null, maskStride = 1, out } = {}) {
  const n = rgba.length >> 2;
  if (mask.length < n * maskStride - (maskStride - 1)) {
    throw new RangeError(`Mask has ${mask.length} values, expected ${n * maskStride}`);
  }
  const dst = out || new Uint8ClampedArray(rgba.length);
  for (let i = 0, j = 0, m = 0; i < n; i++, j += 4, m += maskStride) {
    const a = lut ? lut[mask[m]] : mask[m];
    if (dst !== rgba) {
      dst[j] = rgba[j];
      dst[j + 1] = rgba[j + 1];
      dst[j + 2] = rgba[j + 2];
    }
    const src = rgba[j + 3];
    dst[j + 3] = src === 255 ? a : Math.round((src * a) / 255);
  }
  return dst;
}

/**
 * Separable box blur on RGBA pixels with clamped edges. `passes` box blurs approximate a Gaussian.
 * Returns a new array; the input is untouched.
 */
export function boxBlurRGBA(src, width, height, radius, passes = 1) {
  if (src.length !== width * height * 4) throw new RangeError('Pixel buffer does not match size');
  let a = new Uint8ClampedArray(src);
  const r = Math.max(0, Math.floor(radius));
  if (r === 0 || passes < 1) return a;
  let b = new Uint8ClampedArray(src.length);
  for (let p = 0; p < passes; p++) {
    blurLine(a, b, width, height, r, true);
    blurLine(b, a, width, height, r, false);
  }
  return a;
}

function blurLine(src, dst, width, height, r, horizontal) {
  const lines = horizontal ? height : width;
  const len = horizontal ? width : height;
  const step = horizontal ? 4 : width * 4;
  const lineStep = horizontal ? width * 4 : 4;
  const size = 2 * r + 1;
  for (let line = 0; line < lines; line++) {
    const base = line * lineStep;
    for (let ch = 0; ch < 4; ch++) {
      let sum = 0;
      for (let k = -r; k <= r; k++) {
        sum += src[base + clamp(k, 0, len - 1) * step + ch];
      }
      for (let x = 0; x < len; x++) {
        dst[base + x * step + ch] = Math.round(sum / size);
        const outIdx = clamp(x - r, 0, len - 1);
        const inIdx = clamp(x + r + 1, 0, len - 1);
        sum += src[base + inIdx * step + ch] - src[base + outIdx * step + ch];
      }
    }
  }
}

/** Summary numbers for a mask: min, max, mean (0-255) and coverage (share of pixels >= threshold). */
export function maskStats(mask, threshold = 128) {
  const n = mask.length;
  if (!n) return { min: 0, max: 0, mean: 0, coverage: 0 };
  let min = 255;
  let max = 0;
  let sum = 0;
  let on = 0;
  for (let i = 0; i < n; i++) {
    const v = mask[i];
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    if (v >= threshold) on++;
  }
  return { min, max, mean: sum / n, coverage: on / n };
}

/** `holiday.photo.JPG` -> `holiday.photo-cutout.png`. Keeps names safe for every OS. */
export function cutoutFilename(name, ext = 'png') {
  let base = String(name ?? '').split(/[\\/]/).pop() || '';
  base = base.replace(/\.[a-z0-9]{1,5}$/i, '');
  base = base.replace(/[\u0000-\u001f<>:"/\\|?*]+/g, '-').replace(/\s+/g, ' ').trim();
  base = base.replace(/^\.+/, '').slice(0, 120).trim();
  if (!base) base = 'image';
  return `${base}-cutout.${String(ext).replace(/^\./, '').toLowerCase()}`;
}

/** Bytes as a short decimal string: 88100000 -> "88.1 MB". */
export function formatBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return '0 MB';
  if (n < 1e6) return `${Math.max(1, Math.round(n / 1e3))} KB`;
  if (n < 1e9) return `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0).replace(/\.0$/, '')} MB`;
  return `${(n / 1e9).toFixed(2)} GB`;
}

/** "34.2 MB of 88 MB" with a whole-number percentage. */
export function formatProgress(loaded, total) {
  const l = Math.max(0, Number(loaded) || 0);
  const t = Math.max(0, Number(total) || 0);
  const pct = t > 0 ? clamp(Math.floor((l / t) * 100), 0, 100) : 0;
  const label = t > 0 ? `${formatMB(Math.min(l, t))} of ${formatMB(t)}` : `${formatMB(l)}`;
  return { pct, label };
}

function formatMB(n) {
  return `${(n / 1e6).toFixed(1)} MB`;
}

/** Milliseconds as "0.8 s", "13 s" or "1 min 5 s". */
export function formatDuration(ms) {
  const s = Math.max(0, Number(ms) || 0) / 1000;
  if (s < 10) return `${s.toFixed(1)} s`;
  if (s < 60) return `${Math.round(s)} s`;
  const m = Math.floor(s / 60);
  const rest = Math.round(s - m * 60);
  return rest ? `${m} min ${rest} s` : `${m} min`;
}

/** "#7c5cff" or "#abc" -> [r, g, b]; anything else -> null. */
export function parseHexColor(hex) {
  const m = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(String(hex ?? '').trim());
  if (!m) return null;
  let h = m[1];
  if (h.length === 3) h = h.replace(/./g, (c) => c + c);
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
}

/** Whether a colour is light enough that dark marks read better on top of it. */
export function isLightColor(rgb) {
  if (!rgb) return true;
  const [r, g, b] = rgb.map((v) => {
    const c = v / 255;
    return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.4;
}

/** A background choice is opaque unless it is "transparent". */
export function isOpaqueBackground(bg) {
  return !!bg && bg.type !== 'transparent';
}

/**
 * Keyboard handling for a 0-100 slider. Returns the new value, or null if the key isn't handled.
 */
export function sliderKey(key, value, { min = 0, max = 100, step = 2, page = 10 } = {}) {
  let next;
  switch (key) {
    case 'ArrowLeft':
    case 'ArrowDown':
      next = value - step;
      break;
    case 'ArrowRight':
    case 'ArrowUp':
      next = value + step;
      break;
    case 'PageDown':
      next = value - page;
      break;
    case 'PageUp':
      next = value + page;
      break;
    case 'Home':
      next = min;
      break;
    case 'End':
      next = max;
      break;
    default:
      return null;
  }
  return clamp(next, min, max);
}

/** Whether a File looks like an image we can try to open (some OSes leave HEIC types empty). */
export function looksLikeImage(file) {
  if (!file) return false;
  const type = String(file.type || '').toLowerCase();
  if (type.startsWith('image/')) return true;
  return /\.(png|jpe?g|webp|gif|bmp|avif|heic|heif|tiff?)$/i.test(String(file.name || ''));
}

/** Whether a File is HEIC/HEIF (only some browsers, such as Safari, can decode it). */
export function isHeic(file) {
  if (!file) return false;
  return /image\/hei[cf]/i.test(file.type || '') || /\.hei[cf]$/i.test(file.name || '');
}
