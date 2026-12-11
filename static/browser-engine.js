/**
 * PrintScale Browser Engine — 100% client-side 4x super-resolution via ONNX Runtime Web (WebGPU / WASM).
 * Images never leave the browser. Includes genuine 300 DPI metadata injection for PNG, TIFF, and JPEG.
 */
(() => {
  "use strict";

  const ORT_VERSION = "1.21.0";
  const ORT_CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

  const MODEL_URLS = {
    "realesrgan-x4plus": "./models/realesr-general-x4v3.onnx",
    "realesrgan-x4plus-anime": "./models/realesrgan-x4plus-anime.onnx",
  };

  let ortLoadPromise = null;
  const sessionCache = new Map();
  let activeProvider = "WASM";

  function yieldFrame() {
    return new Promise((resolve) => setTimeout(resolve, 0));
  }

  function loadOrt() {
    if (window.ort) return Promise.resolve(window.ort);
    if (ortLoadPromise) return ortLoadPromise;
    ortLoadPromise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = `${ORT_CDN}ort.all.min.js`;
      script.async = true;
      script.onload = () => {
        if (!window.ort) {
          reject(new Error("ONNX Runtime Web failed to initialize."));
          return;
        }
        window.ort.env.wasm.wasmPaths = ORT_CDN;
        window.ort.env.wasm.numThreads = 1;
        resolve(window.ort);
      };
      script.onerror = () => reject(new Error("Could not load ONNX Runtime Web."));
      document.head.appendChild(script);
    });
    return ortLoadPromise;
  }

  async function detectBrowserProvider() {
    if (typeof navigator !== "undefined" && "gpu" in navigator) {
      try {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) return "WebGPU";
      } catch {
        // Fallback to WASM
      }
    }
    return "WASM";
  }

  async function getSession(modelId, onProgress) {
    if (sessionCache.has(modelId)) {
      return sessionCache.get(modelId);
    }
    const url = MODEL_URLS[modelId] || MODEL_URLS["realesrgan-x4plus"];
    if (onProgress) onProgress(0.03, "Loading ONNX Runtime…");
    const ort = await loadOrt();

    if (onProgress) onProgress(0.05, "Downloading local model into browser cache…");
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Model file missing (${resp.status}).`);
    const modelBytes = new Uint8Array(await resp.arrayBuffer());

    const hasWebGpu = (await detectBrowserProvider()) === "WebGPU";
    const providers = hasWebGpu ? ["webgpu", "wasm"] : ["wasm"];

    let session = null;
    for (const ep of providers) {
      try {
        if (onProgress) onProgress(0.08, `Initializing ${ep.toUpperCase()}…`);
        session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: [ep],
          graphOptimizationLevel: "all",
        });
        activeProvider = ep === "webgpu" ? "WebGPU" : "WASM";
        break;
      } catch {
        // Try next provider (e.g., fallback from WebGPU to WASM)
      }
    }

    if (!session) {
      throw new Error("Could not initialize browser inference session.");
    }
    sessionCache.set(modelId, session);
    return session;
  }

  function createCanvas(w, h) {
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(w));
    c.height = Math.max(1, Math.round(h));
    return c;
  }

  function resizeCanvas(srcCanvas, targetW, targetH) {
    const out = createCanvas(targetW, targetH);
    const ctx = out.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(srcCanvas, 0, 0, targetW, targetH);
    return out;
  }

  function makeFeatherWeights(h, w, overlap, noTop, noBottom, noLeft, noRight) {
    const wy = new Float32Array(h).fill(1.0);
    const wx = new Float32Array(w).fill(1.0);
    const ry = Math.min(overlap, Math.floor(h / 2));
    const rx = Math.min(overlap, Math.floor(w / 2));

    if (ry > 0) {
      for (let i = 0; i < ry; i++) {
        const v = 0.05 + (0.95 * i) / Math.max(1, ry - 1);
        if (!noTop) wy[i] = v;
        if (!noBottom) wy[h - 1 - i] = v;
      }
    }
    if (rx > 0) {
      for (let i = 0; i < rx; i++) {
        const v = 0.05 + (0.95 * i) / Math.max(1, rx - 1);
        if (!noLeft) wx[i] = v;
        if (!noRight) wx[w - 1 - i] = v;
      }
    }
    return { wx, wy };
  }

  async function upscaleCanvas4x(srcCanvas, session, onProgress, pStart, pEnd, label) {
    const ort = window.ort;
    const scale = 4;
    const w = srcCanvas.width;
    const h = srcCanvas.height;
    const outW = w * scale;
    const outH = h * scale;

    const srcCtx = srcCanvas.getContext("2d", { willReadFrequently: true });
    const srcData = srcCtx.getImageData(0, 0, w, h).data;

    // Small memory-safe tiles so iPhones and laptops stay smooth
    const tileSize = activeProvider === "WebGPU" ? 224 : 160;
    const tilePad = 16;
    const blendOverlap = 12;
    const stride = Math.max(64, tileSize - blendOverlap);

    const xs = [];
    for (let x = 0; x < Math.max(1, w - tileSize + 1); x += stride) xs.push(x);
    if (!xs.length || xs[xs.length - 1] + tileSize < w) xs.push(Math.max(0, w - tileSize));
    const uniqueXs = [...new Set(xs)];

    const ys = [];
    for (let y = 0; y < Math.max(1, h - tileSize + 1); y += stride) ys.push(y);
    if (!ys.length || ys[ys.length - 1] + tileSize < h) ys.push(Math.max(0, h - tileSize));
    const uniqueYs = [...new Set(ys)];

    const totalTiles = uniqueXs.length * uniqueYs.length;
    const accR = new Float32Array(outW * outH);
    const accG = new Float32Array(outW * outH);
    const accB = new Float32Array(outW * outH);
    const accW = new Float32Array(outW * outH);

    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];

    let tileIdx = 0;
    for (const y0 of uniqueYs) {
      const y1 = Math.min(h, y0 + tileSize);
      for (const x0 of uniqueXs) {
        const x1 = Math.min(w, x0 + tileSize);
        tileIdx++;

        if (onProgress) {
          const frac = pStart + ((pEnd - pStart) * (tileIdx - 1)) / totalTiles;
          onProgress(frac, `${label}: tile ${tileIdx}/${totalTiles} (${activeProvider})`);
        }
        await yieldFrame();

        const py0 = Math.max(0, y0 - tilePad);
        const px0 = Math.max(0, x0 - tilePad);
        const py1 = Math.min(h, y1 + tilePad);
        const px1 = Math.min(w, x1 + tilePad);
        const pw = px1 - px0;
        const ph = py1 - py0;
        const plane = pw * ph;

        const inputFloat = new Float32Array(3 * plane);
        for (let row = 0; row < ph; row++) {
          const srcRowOff = (py0 + row) * w + px0;
          const dstRowOff = row * pw;
          for (let col = 0; col < pw; col++) {
            const sIdx = (srcRowOff + col) * 4;
            const dIdx = dstRowOff + col;
            inputFloat[dIdx] = srcData[sIdx] / 255.0;
            inputFloat[plane + dIdx] = srcData[sIdx + 1] / 255.0;
            inputFloat[2 * plane + dIdx] = srcData[sIdx + 2] / 255.0;
          }
        }

        const tensor = new ort.Tensor("float32", inputFloat, [1, 3, ph, pw]);
        const outputs = await session.run({ [inputName]: tensor });
        const outTensor = outputs[outputName];
        const outFloat = outTensor.data;

        const opw = pw * scale;
        const oph = ph * scale;
        const oPlane = opw * oph;

        const cropTop = (y0 - py0) * scale;
        const cropLeft = (x0 - px0) * scale;
        const th = (y1 - y0) * scale;
        const tw = (x1 - x0) * scale;
        const oy0 = y0 * scale;
        const ox0 = x0 * scale;

        const { wx, wy } = makeFeatherWeights(
          th,
          tw,
          blendOverlap * scale,
          y0 === 0,
          y1 === h,
          x0 === 0,
          x1 === w
        );

        for (let r = 0; r < th; r++) {
          const fy = wy[r];
          const srcOff = (cropTop + r) * opw + cropLeft;
          const dstOff = (oy0 + r) * outW + ox0;
          for (let c = 0; c < tw; c++) {
            const weight = fy * wx[c];
            const s = srcOff + c;
            const d = dstOff + c;
            const rv = Math.min(1, Math.max(0, outFloat[s])) * 255;
            const gv = Math.min(1, Math.max(0, outFloat[oPlane + s])) * 255;
            const bv = Math.min(1, Math.max(0, outFloat[2 * oPlane + s])) * 255;
            accR[d] += rv * weight;
            accG[d] += gv * weight;
            accB[d] += bv * weight;
            accW[d] += weight;
          }
        }

        if (typeof tensor.dispose === "function") tensor.dispose();
        if (typeof outTensor.dispose === "function") outTensor.dispose();
      }
    }

    // Recombine RGB + high-quality resized alpha channel
    const outCanvas = createCanvas(outW, outH);
    const outCtx = outCanvas.getContext("2d");
    const outImgData = outCtx.createImageData(outW, outH);
    const dst = outImgData.data;

    // Check if source had any transparency
    let hasAlpha = false;
    for (let i = 3; i < srcData.length; i += 4) {
      if (srcData[i] < 255) {
        hasAlpha = true;
        break;
      }
    }

    let alphaData = null;
    if (hasAlpha) {
      const alphaCanvas = resizeCanvas(srcCanvas, outW, outH);
      alphaData = alphaCanvas.getContext("2d").getImageData(0, 0, outW, outH).data;
    }

    for (let i = 0; i < outW * outH; i++) {
      const wgt = accW[i] > 1e-6 ? accW[i] : 1;
      const p = i * 4;
      dst[p] = Math.min(255, Math.max(0, Math.round(accR[i] / wgt)));
      dst[p + 1] = Math.min(255, Math.max(0, Math.round(accG[i] / wgt)));
      dst[p + 2] = Math.min(255, Math.max(0, Math.round(accB[i] / wgt)));
      dst[p + 3] = alphaData ? alphaData[p + 3] : 255;
    }

    outCtx.putImageData(outImgData, 0, 0);
    if (onProgress) onProgress(pEnd, `${label} complete`);
    return outCanvas;
  }

  function applyPrintFinish(upscaledCanvas, baselineCanvas, aiStrength, printSharpen) {
    const w = upscaledCanvas.width;
    const h = upscaledCanvas.height;
    const out = createCanvas(w, h);
    const ctx = out.getContext("2d", { willReadFrequently: true });

    const strength = Math.max(0, Math.min(1, aiStrength));
    if (strength < 0.999) {
      ctx.drawImage(baselineCanvas, 0, 0, w, h);
      ctx.globalAlpha = strength;
      ctx.drawImage(upscaledCanvas, 0, 0, w, h);
      ctx.globalAlpha = 1.0;
    } else {
      ctx.drawImage(upscaledCanvas, 0, 0, w, h);
    }

    // Subtle 3x3 unsharp mask for print paper dot-gain compensation
    if (printSharpen > 1) {
      const amount = (Math.min(60, Math.max(0, printSharpen)) / 100) * 0.9;
      const imgData = ctx.getImageData(0, 0, w, h);
      const src = new Uint8ClampedArray(imgData.data);
      const dst = imgData.data;
      const rowStride = w * 4;

      for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
          const i = y * rowStride + x * 4;
          for (let ch = 0; ch < 3; ch++) {
            const c = src[i + ch];
            const blur =
              (src[i - rowStride + ch] +
                src[i + rowStride + ch] +
                src[i - 4 + ch] +
                src[i + 4 + ch] +
                c * 4) /
              8;
            const diff = c - blur;
            if (Math.abs(diff) > 2) {
              dst[i + ch] = Math.min(255, Math.max(0, Math.round(c + diff * amount)));
            }
          }
        }
      }
      ctx.putImageData(imgData, 0, 0);
    }

    return out;
  }

  function computeCropBox(imgW, imgH, targetAspect, centerX, centerY, zoom) {
    const z = Math.max(1, Math.min(4, zoom));
    const srcAspect = imgW / imgH;
    let baseW, baseH;
    if (srcAspect > targetAspect) {
      baseH = imgH;
      baseW = baseH * targetAspect;
    } else {
      baseW = imgW;
      baseH = baseW / targetAspect;
    }
    const cw = Math.max(16, baseW / z);
    const ch = Math.max(16, baseH / z);
    let left = Math.max(0, Math.min(1, centerX)) * imgW - cw / 2;
    let top = Math.max(0, Math.min(1, centerY)) * imgH - ch / 2;
    left = Math.max(0, Math.min(imgW - cw, left));
    top = Math.max(0, Math.min(imgH - ch, top));
    const x0 = Math.round(left);
    const y0 = Math.round(top);
    const x1 = Math.min(imgW, Math.max(x0 + 16, Math.round(left + cw)));
    const y1 = Math.min(imgH, Math.max(y0 + 16, Math.round(top + ch)));
    return { x0, y0, x1, y1, w: x1 - x0, h: y1 - y0 };
  }

  async function fileToCanvas(file) {
    // createImageBitmap automatically respects EXIF orientation in modern browsers
    if (typeof createImageBitmap === "function") {
      try {
        const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
        const c = createCanvas(bitmap.width, bitmap.height);
        c.getContext("2d").drawImage(bitmap, 0, 0);
        bitmap.close();
        return c;
      } catch {
        // Fallback to HTMLImageElement
      }
    }
    const url = URL.createObjectURL(file);
    try {
      const img = await new Promise((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = reject;
        el.src = url;
      });
      const c = createCanvas(img.naturalWidth, img.naturalHeight);
      c.getContext("2d").drawImage(img, 0, 0);
      return c;
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  // --- Genuine 300 DPI Metadata Encoders (PNG pHYs, JPEG JFIF APP0, Baseline TIFF) ---

  const CRC_TABLE = (() => {
    const t = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      t[n] = c >>> 0;
    }
    return t;
  })();

  function crc32(bytes) {
    let c = 0xffffffff;
    for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  }

  function injectPngDpi(pngBytes, dpi) {
    // PNG signature (8 bytes) + IHDR chunk (4 len + 4 type + 13 data + 4 crc = 25 bytes) = 33
    if (pngBytes.length < 33) return pngBytes;
    const ppm = Math.round(dpi / 0.0254);
    const chunk = new Uint8Array(21); // 4 len + 4 type + 9 data + 4 crc
    const view = new DataView(chunk.buffer);
    view.setUint32(0, 9);
    chunk[4] = 0x70; // 'p'
    chunk[5] = 0x48; // 'H'
    chunk[6] = 0x59; // 'Y'
    chunk[7] = 0x73; // 's'
    view.setUint32(8, ppm);
    view.setUint32(12, ppm);
    chunk[16] = 1; // unit = meter
    view.setUint32(17, crc32(chunk.subarray(4, 17)));

    const out = new Uint8Array(pngBytes.length + chunk.length);
    out.set(pngBytes.subarray(0, 33), 0);
    out.set(chunk, 33);
    out.set(pngBytes.subarray(33), 33 + chunk.length);
    return out;
  }

  function injectJpegDpi(jpegBytes, dpi) {
    // Check SOI (FF D8) and existing JFIF APP0 (FF E0)
    if (jpegBytes.length < 20 || jpegBytes[0] !== 0xff || jpegBytes[1] !== 0xd8) return jpegBytes;
    if (
      jpegBytes[2] === 0xff &&
      jpegBytes[3] === 0xe0 &&
      jpegBytes[6] === 0x4a &&
      jpegBytes[7] === 0x46 &&
      jpegBytes[8] === 0x49 &&
      jpegBytes[9] === 0x46
    ) {
      const out = new Uint8Array(jpegBytes);
      out[13] = 1; // units = dots per inch
      out[14] = (dpi >> 8) & 0xff;
      out[15] = dpi & 0xff;
      out[16] = (dpi >> 8) & 0xff;
      out[17] = dpi & 0xff;
      return out;
    }
    // Insert a minimal JFIF APP0 right after SOI
    const app0 = new Uint8Array([
      0xff, 0xe0, 0x00, 0x10,
      0x4a, 0x46, 0x49, 0x46, 0x00,
      0x01, 0x01,
      0x01,
      (dpi >> 8) & 0xff, dpi & 0xff,
      (dpi >> 8) & 0xff, dpi & 0xff,
      0x00, 0x00,
    ]);
    const out = new Uint8Array(jpegBytes.length + app0.length);
    out.set(jpegBytes.subarray(0, 2), 0);
    out.set(app0, 2);
    out.set(jpegBytes.subarray(2), 2 + app0.length);
    return out;
  }

  function encodeTiffRgb(canvas, dpi) {
    const w = canvas.width;
    const h = canvas.height;
    const rgba = canvas.getContext("2d").getImageData(0, 0, w, h).data;
    const pixelBytes = w * h * 3;

    const numEntries = 12;
    const headerSize = 8;
    const ifdOffset = headerSize;
    const ifdSize = 2 + numEntries * 12 + 4;
    const extraOffset = ifdOffset + ifdSize;
    // Extra values: BitsPerSample (6 bytes) + XRes (8 bytes) + YRes (8 bytes) = 22 bytes
    const bpsOffset = extraOffset;
    const xresOffset = bpsOffset + 6;
    const yresOffset = xresOffset + 8;
    const stripOffset = yresOffset + 8;

    const totalSize = stripOffset + pixelBytes;
    const buf = new ArrayBuffer(totalSize);
    const view = new DataView(buf);
    const bytes = new Uint8Array(buf);

    // Little-endian TIFF header ("II", 42, IFD offset)
    bytes[0] = 0x49;
    bytes[1] = 0x49;
    view.setUint16(2, 42, true);
    view.setUint32(4, ifdOffset, true);

    let pos = ifdOffset;
    view.setUint16(pos, numEntries, true);
    pos += 2;

    const writeTag = (tag, type, count, value) => {
      view.setUint16(pos, tag, true);
      view.setUint16(pos + 2, type, true);
      view.setUint32(pos + 4, count, true);
      view.setUint32(pos + 8, value, true);
      pos += 12;
    };

    writeTag(256, 4, 1, w);             // ImageWidth
    writeTag(257, 4, 1, h);             // ImageLength
    writeTag(258, 3, 3, bpsOffset);     // BitsPerSample (8, 8, 8)
    writeTag(259, 3, 1, 1);             // Compression = None
    writeTag(262, 3, 1, 2);             // PhotometricInterpretation = RGB
    writeTag(273, 4, 1, stripOffset);   // StripOffsets
    writeTag(277, 3, 1, 3);             // SamplesPerPixel = 3
    writeTag(278, 4, 1, h);             // RowsPerStrip
    writeTag(279, 4, 1, pixelBytes);    // StripByteCounts
    writeTag(282, 5, 1, xresOffset);    // XResolution (RATIONAL)
    writeTag(283, 5, 1, yresOffset);    // YResolution (RATIONAL)
    writeTag(296, 3, 1, 2);             // ResolutionUnit = Inch
    view.setUint32(pos, 0, true);       // Next IFD = 0

    // BitsPerSample
    view.setUint16(bpsOffset, 8, true);
    view.setUint16(bpsOffset + 2, 8, true);
    view.setUint16(bpsOffset + 4, 8, true);

    // XResolution & YResolution (dpi / 1)
    view.setUint32(xresOffset, dpi, true);
    view.setUint32(xresOffset + 4, 1, true);
    view.setUint32(yresOffset, dpi, true);
    view.setUint32(yresOffset + 4, 1, true);

    // Pixel data (RGB)
    let dst = stripOffset;
    for (let i = 0; i < rgba.length; i += 4) {
      bytes[dst++] = rgba[i];
      bytes[dst++] = rgba[i + 1];
      bytes[dst++] = rgba[i + 2];
    }

    return new Blob([buf], { type: "image/tiff" });
  }

  async function exportCanvas(canvas, fmt, dpi) {
    if (fmt === "tiff") {
      return { blob: encodeTiffRgb(canvas, dpi), ext: "tif" };
    }
    if (fmt === "jpeg") {
      // Composite on white if alpha exists
      const flat = createCanvas(canvas.width, canvas.height);
      const fctx = flat.getContext("2d");
      fctx.fillStyle = "#FFFFFF";
      fctx.fillRect(0, 0, flat.width, flat.height);
      fctx.drawImage(canvas, 0, 0);
      const rawBlob = await new Promise((resolve) => flat.toBlob(resolve, "image/jpeg", 0.96));
      const patched = injectJpegDpi(new Uint8Array(await rawBlob.arrayBuffer()), dpi);
      return { blob: new Blob([patched], { type: "image/jpeg" }), ext: "jpg" };
    }
    const rawBlob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    const patched = injectPngDpi(new Uint8Array(await rawBlob.arrayBuffer()), dpi);
    return { blob: new Blob([patched], { type: "image/png" }), ext: "png" };
  }

  async function process(file, cfg, onProgress) {
    const t0 = performance.now();
    if (onProgress) onProgress(0.02, "Reading image…");
    const srcCanvas = await fileToCanvas(file);
    const srcW = srcCanvas.width;
    const srcH = srcCanvas.height;

    const session = await getSession(cfg.modelId, onProgress);
    let passesRun = 1;
    let finalCanvas, baselineCanvas, effectiveBefore, effectiveAfter;

    if (cfg.framingMode === "crop") {
      const targetW = Math.max(64, Math.round(cfg.printWidth * cfg.dpi));
      const targetH = Math.max(64, Math.round(cfg.printHeight * cfg.dpi));
      const targetAspect = cfg.printWidth / cfg.printHeight;

      const box = computeCropBox(
        srcW,
        srcH,
        targetAspect,
        cfg.cropCenterX,
        cfg.cropCenterY,
        cfg.cropZoom
      );
      effectiveBefore = Math.min(box.w / cfg.printWidth, box.h / cfg.printHeight);

      // Context-padded crop for cleaner print edges
      const ctxPad = 16;
      const px0 = Math.max(0, box.x0 - ctxPad);
      const py0 = Math.max(0, box.y0 - ctxPad);
      const px1 = Math.min(srcW, box.x1 + ctxPad);
      const py1 = Math.min(srcH, box.y1 + ctxPad);

      const paddedWork = createCanvas(px1 - px0, py1 - py0);
      paddedWork.getContext("2d").drawImage(
        srcCanvas,
        px0, py0, px1 - px0, py1 - py0,
        0, 0, px1 - px0, py1 - py0
      );

      const exactCrop = createCanvas(box.w, box.h);
      exactCrop.getContext("2d").drawImage(
        srcCanvas,
        box.x0, box.y0, box.w, box.h,
        0, 0, box.w, box.h
      );

      const needSecondPass =
        cfg.autoMultipass && box.w * 4 < targetW * 0.72 && box.w * 4 <= 1200;

      const upPadded = await upscaleCanvas4x(
        paddedWork,
        session,
        onProgress,
        0.1,
        needSecondPass ? 0.54 : 0.88,
        "Pass 1 (4×)"
      );

      let upCropped = createCanvas(box.w * 4, box.h * 4);
      upCropped.getContext("2d").drawImage(
        upPadded,
        (box.x0 - px0) * 4,
        (box.y0 - py0) * 4,
        box.w * 4,
        box.h * 4,
        0,
        0,
        box.w * 4,
        box.h * 4
      );

      if (needSecondPass) {
        passesRun = 2;
        upCropped = await upscaleCanvas4x(
          upCropped,
          session,
          onProgress,
          0.55,
          0.88,
          "Pass 2 (Ultra)"
        );
      }

      effectiveAfter = Math.min(
        upCropped.width / cfg.printWidth,
        upCropped.height / cfg.printHeight
      );

      if (onProgress) onProgress(0.92, `Mastering ${targetW}×${targetH}…`);
      await yieldFrame();

      const scaledUp = resizeCanvas(upCropped, targetW, targetH);
      baselineCanvas = resizeCanvas(exactCrop, targetW, targetH);
      finalCanvas = applyPrintFinish(scaledUp, baselineCanvas, cfg.aiStrength, cfg.printSharpen);
    } else if (cfg.framingMode === "fit") {
      const targetW = Math.max(64, Math.round(cfg.printWidth * cfg.dpi));
      const targetH = Math.max(64, Math.round(cfg.printHeight * cfg.dpi));
      const borderPx = Math.max(0, Math.round(cfg.matBorder * cfg.dpi));
      const innerW = Math.max(64, targetW - 2 * borderPx);
      const innerH = Math.max(64, targetH - 2 * borderPx);
      const fitRatio = Math.min(innerW / srcW, innerH / srcH);
      const placedW = Math.max(1, Math.round(srcW * fitRatio));
      const placedH = Math.max(1, Math.round(srcH * fitRatio));

      effectiveBefore = Math.min(srcW / (placedW / cfg.dpi), srcH / (placedH / cfg.dpi));
      const needSecondPass =
        cfg.autoMultipass && srcW * 4 < placedW * 0.72 && srcW * 4 <= 1200;

      let upFull = await upscaleCanvas4x(
        srcCanvas,
        session,
        onProgress,
        0.1,
        needSecondPass ? 0.54 : 0.88,
        "Pass 1 (4×)"
      );

      if (needSecondPass) {
        passesRun = 2;
        upFull = await upscaleCanvas4x(
          upFull,
          session,
          onProgress,
          0.55,
          0.88,
          "Pass 2 (Ultra)"
        );
      }

      effectiveAfter = Math.min(
        upFull.width / (placedW / cfg.dpi),
        upFull.height / (placedH / cfg.dpi)
      );

      if (onProgress) onProgress(0.92, "Composing matted print…");
      await yieldFrame();

      const placedUpRaw = resizeCanvas(upFull, placedW, placedH);
      const placedBase = resizeCanvas(srcCanvas, placedW, placedH);
      const placedUp = applyPrintFinish(placedUpRaw, placedBase, cfg.aiStrength, cfg.printSharpen);

      finalCanvas = createCanvas(targetW, targetH);
      baselineCanvas = createCanvas(targetW, targetH);
      const ox = Math.floor((targetW - placedW) / 2);
      const oy = Math.floor((targetH - placedH) / 2);

      const fctx = finalCanvas.getContext("2d");
      fctx.fillStyle = cfg.matColor || "#FFFFFF";
      fctx.fillRect(0, 0, targetW, targetH);
      fctx.drawImage(placedUp, ox, oy);

      const bctx = baselineCanvas.getContext("2d");
      bctx.fillStyle = cfg.matColor || "#FFFFFF";
      bctx.fillRect(0, 0, targetW, targetH);
      bctx.drawImage(placedBase, ox, oy);
    } else {
      const scaleTarget = cfg.scaleFactor === 2 ? 2 : 4;
      const targetW = srcW * scaleTarget;
      const targetH = srcH * scaleTarget;

      const upFull = await upscaleCanvas4x(
        srcCanvas,
        session,
        onProgress,
        0.1,
        0.88,
        "Upscaling 4×"
      );

      if (onProgress) onProgress(0.92, "Finishing…");
      await yieldFrame();

      const scaledUp =
        upFull.width === targetW && upFull.height === targetH
          ? upFull
          : resizeCanvas(upFull, targetW, targetH);
      baselineCanvas = resizeCanvas(srcCanvas, targetW, targetH);
      finalCanvas = applyPrintFinish(scaledUp, baselineCanvas, cfg.aiStrength, cfg.printSharpen);

      effectiveBefore = cfg.dpi / scaleTarget;
      effectiveAfter = cfg.dpi;
    }

    if (onProgress) onProgress(0.97, "Preparing preview…");
    const upBlob = await new Promise((resolve) => finalCanvas.toBlob(resolve, "image/png"));
    const baseBlob = await new Promise((resolve) => baselineCanvas.toBlob(resolve, "image/png"));

    const elapsed = (performance.now() - t0) / 1000;
    if (onProgress) onProgress(1.0, `Done in ${elapsed.toFixed(1)}s`);

    return {
      canvas: finalCanvas,
      dpi: cfg.dpi,
      upscaled_url: URL.createObjectURL(upBlob),
      baseline_url: URL.createObjectURL(baseBlob),
      final_size: [finalCanvas.width, finalCanvas.height],
      print_width_in: Number((finalCanvas.width / cfg.dpi).toFixed(2)),
      print_height_in: Number((finalCanvas.height / cfg.dpi).toFixed(2)),
      effective_dpi_before_upscale: Math.round(effectiveBefore),
      effective_dpi_after_ai: Math.round(effectiveAfter),
      passes_run: passesRun,
      device_used: activeProvider,
      elapsed_seconds: Number(elapsed.toFixed(1)),
      has_icc_profile: false,
    };
  }

  window.PrintScaleBrowserEngine = {
    detectBrowserProvider,
    process,
    exportCanvas,
  };
})();
