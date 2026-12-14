# Cutout

A free background remover that runs entirely in your browser: the free version of remove.bg, with no upload, no sign-up, no watermark and full-resolution downloads.

**Live:** https://abby711.github.io/cutout/

![Cutout: a photo with its background removed, shown on a checkerboard](og-image.png)

## What it does

- Drop, paste (Cmd/Ctrl + V) or pick images: PNG, JPG and WebP, plus HEIC in browsers that can decode it (Safari). Add several at once and they're processed as a queue, with a thumbnail and status for each.
- Compare the result with the original using a draggable before/after slider (it works with the keyboard too: arrow keys, Page Up/Down, Home/End).
- Choose a background: transparent, white, black, a few soft colours, any custom colour, or a blurred copy of the original photo.
- Refine the edges with two sliders: **Edge** (soft and natural to a hard cut) and **Faint areas** (keep more or remove more).
- Export a full-resolution PNG (transparent or with your background), a JPG when the background is solid, or copy the PNG to the clipboard. Files are named `<original>-cutout.png`. **Download all** saves every finished image.
- **Fast mode · GPU** (WebGPU) when the browser supports it, otherwise **Compatibility mode · CPU** (WebAssembly). If the GPU fails, Cutout switches to the CPU by itself and says so. You can also force CPU mode in settings.
- Optional **People** model for portraits (smaller download, finer hair).

## How it works

```
index.html + app.js (main thread)          worker.js (module Web Worker)
  UI, decoding, previews, export   <──>      transformers.js 4.3.2 (CDN, ESM bundle)
  core.js: pure mask maths                     └─ ONNX Runtime Web: WebGPU or wasm
```

1. **Decode.** `app.js` decodes the file with `createImageBitmap` (falling back to an `<img>` element, which is how Safari opens HEIC) and keeps the original pixels.
2. **Downscale for the model.** A copy whose long edge is at most 2048 px is sent to the worker. The model itself works at 1024 × 1024, so a bigger copy wouldn't help.
3. **Segment.** The worker runs the `background-removal` pipeline from transformers.js and returns only the alpha mask (one byte per pixel) to the page.
4. **Upscale the mask.** For export, the mask is drawn onto a full-size canvas with high-quality smoothing and applied to the **original** pixels, so downloads keep the original resolution. Edge refinement is a 256-entry lookup table applied to the alpha.
5. **Composite.** The chosen colour, or a blurred copy of the photo (a small copy blurred with a three-pass box blur, then scaled up), goes behind the cutout.

### Why a worker?

Running the model off the main thread keeps the page responsive, and it contains failures. After a WebGPU error, ONNX Runtime can't be used again in the same JavaScript context, even on the CPU. So when a GPU load or run fails, the page terminates the worker, starts a fresh one in wasm mode and retries once.

### Models

| Mode | Model | Runs on | Download (once) | Speed (Apple M-series) |
| --- | --- | --- | --- | --- |
| General | [`onnx-community/ormbg-ONNX`](https://huggingface.co/onnx-community/ormbg-ONNX) (fp16) | WebGPU with `shader-f16` | 88 MB | about 3 s for the first image, then about 1.5 s |
| General | same model (fp32) | WebGPU without `shader-f16` | 176 MB | not measured |
| General | same model (q8) | CPU (wasm) | 44 MB | about 13 s |
| People | [`Xenova/modnet`](https://huggingface.co/Xenova/modnet) (q8) | CPU (wasm) | 7 MB | about 6 s |

GitHub Pages isn't cross-origin isolated, so the wasm runtime is single-threaded. That's why CPU mode is noticeably slower.

## Privacy

Your images never leave your device. There's no server, no analytics and no upload: the page fetches the library from jsDelivr, fonts from Google Fonts and the model weights from the Hugging Face Hub, and everything else happens locally. The model is stored in your browser's Cache Storage after the first download, so later visits start quickly and work offline. Settings → "Delete downloaded models" removes it.

## Run it locally

No build step. Serve the folder over HTTP (module workers don't load from `file://`):

```sh
python3 -m http.server 8000
# open http://localhost:8000
```

WebGPU needs a secure context; `localhost` counts.

## Files

| File | What it is |
| --- | --- |
| `index.html` | Page markup, SEO and social tags |
| `style.css` | Styles (light and dark themes) |
| `app.js` | Main thread: UI, queue, decoding, before/after slider, export, GPU to CPU fallback |
| `worker.js` | Module worker: loads transformers.js, picks the device, runs the model |
| `core.js` | Pure functions shared by both (mask maths, sizing, file names, formatting) |
| `icon.svg`, `og-image.png` | Favicon and social preview |

## Credits and licences

- Cutout's code: MIT, see [LICENSE](LICENSE).
- [ORMBG](https://huggingface.co/schirrmacher/ormbg) ("Open Remove Background") by schirrmacher, ISNet-based, Apache-2.0. ONNX conversion: [onnx-community/ormbg-ONNX](https://huggingface.co/onnx-community/ormbg-ONNX).
- [MODNet](https://github.com/ZHKKKe/MODNet) portrait matting, Apache-2.0, via [Xenova/modnet](https://huggingface.co/Xenova/modnet).
- [Transformers.js](https://github.com/huggingface/transformers.js) by Hugging Face, Apache-2.0.
- [ONNX Runtime Web](https://onnxruntime.ai/) by Microsoft, MIT.
- The "Try a sample" photo is fetched at runtime from the [Hugging Face transformers.js docs dataset](https://huggingface.co/datasets/Xenova/transformers.js-docs).
- Fonts: Libre Franklin and Zilla Slab (SIL Open Font License) from Google Fonts.

Part of [Abbozle](https://abby711.github.io/abbozle/), little apps by abby711.
