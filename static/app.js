(() => {
  "use strict";

  const state = {
    file: null,
    objectUrl: null,
    naturalW: 0,
    naturalH: 0,
    framingMode: "crop",
    printWidth: 12,
    printHeight: 12,
    dpi: 300,
    cropCenterX: 0.5,
    cropCenterY: 0.5,
    cropZoom: 1.0,
    matBorder: 0.0,
    matColor: "#FFFFFF",
    scaleFactor: 4,
    modelId: "realesrgan-x4plus",
    autoMultipass: true,
    aiStrength: 1.0,
    printSharpen: 12,
    runtimeMode: "browser", // "server" (local Mac MPS) or "browser" (GitHub Pages WebGPU/WASM)
    currentJobId: null,
    browserResult: null,
    splitPct: 50,
    zoomMode: "fit",
    panX: 0,
    panY: 0,
    compareBaseW: 0,
    compareBaseH: 0,
  };

  const $ = (id) => document.getElementById(id);

  const dropzone = $("dropzone");
  const fileInput = $("fileInput");
  const browseBtn = $("browseBtn");
  const changePhotoBtn = $("changePhotoBtn");
  const themeToggleBtn = $("themeToggleBtn");
  const themeColorMeta = $("themeColorMeta");
  const workspace = $("workspace");
  const deviceMeta = $("deviceMeta");

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("printscale-theme", theme);
    if (themeColorMeta) {
      themeColorMeta.setAttribute("content", theme === "dark" ? "#171618" : "#faf8f4");
    }
  }

  if (themeToggleBtn) {
    themeToggleBtn.addEventListener("click", () => {
      const current = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
      applyTheme(current === "dark" ? "light" : "dark");
    });
  }

  const tabFrame = $("tabFrame");
  const tabCompare = $("tabCompare");
  const frameTools = $("frameTools");
  const compareTools = $("compareTools");
  const centerCropBtn = $("centerCropBtn");

  const frameViewport = $("frameViewport");
  const compareViewport = $("compareViewport");

  const cropWrapper = $("cropWrapper");
  const sourceImg = $("sourceImg");
  const cropBox = $("cropBox");

  const matStage = $("matStage");
  const matPaper = $("matPaper");
  const matImg = $("matImg");
  const matCaption = $("matCaption");

  const originalStage = $("originalStage");
  const originalImg = $("originalImg");
  const originalCaption = $("originalCaption");

  const compareStage = $("compareStage");
  const comparePan = $("comparePan");
  const imgUpscaled = $("imgUpscaled");
  const imgBaseline = $("imgBaseline");
  const compareDivider = $("compareDivider");

  const progressOverlay = $("progressOverlay");
  const progressMsg = $("progressMsg");
  const progressFill = $("progressFill");
  const progressPct = $("progressPct");

  const metaSource = $("metaSource");
  const metaTarget = $("metaTarget");
  const metaQuality = $("metaQuality");
  const metaTime = $("metaTime");

  const aspectNote = $("aspectNote");
  const printSizePanel = $("printSizePanel");
  const pureScalePanel = $("pureScalePanel");
  const targetPxReadout = $("targetPxReadout");
  const pureTargetPx = $("pureTargetPx");

  const printWidthInput = $("printWidth");
  const printHeightInput = $("printHeight");
  const printDpiSelect = $("printDpi");
  const cropControls = $("cropControls");
  const matControls = $("matControls");
  const cropZoomInput = $("cropZoom");
  const cropZoomVal = $("cropZoomVal");
  const matBorderInput = $("matBorder");
  const matBorderVal = $("matBorderVal");
  const matColorPicker = $("matColorPicker");

  const autoMultipassInput = $("autoMultipass");
  const aiStrengthInput = $("aiStrength");
  const aiStrengthVal = $("aiStrengthVal");
  const printSharpenInput = $("printSharpen");
  const sharpenVal = $("sharpenVal");

  const upscaleBtn = $("upscaleBtn");
  const errorBanner = $("errorBanner");
  const exportPanel = $("exportPanel");
  const exportSummary = $("exportSummary");
  const exportDpiBadge = $("exportDpiBadge");

  async function loadSystemInfo() {
    try {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 1400);
      const resp = await fetch("./api/system", { signal: ctrl.signal });
      clearTimeout(timer);
      if (resp.ok) {
        const data = await resp.json();
        if (data && data.local_only) {
          state.runtimeMode = "server";
          deviceMeta.textContent = `Local · ${data.device}`;
          return;
        }
      }
    } catch {
      // No local Python backend -> run 100% client-side in browser
    }
    state.runtimeMode = "browser";
    const ep = window.PrintScaleBrowserEngine
      ? await window.PrintScaleBrowserEngine.detectBrowserProvider()
      : "WASM";
    deviceMeta.textContent = `On-Device · ${ep}`;
  }

  function handleFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      showError("Unsupported file. Choose PNG, JPEG, TIFF, or WebP.");
      return;
    }
    hideError();
    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);

    state.file = file;
    state.objectUrl = URL.createObjectURL(file);
    state.cropCenterX = 0.5;
    state.cropCenterY = 0.5;
    state.cropZoom = 1.0;
    cropZoomInput.value = "1";
    cropZoomVal.textContent = "1.00×";

    state.currentJobId = null;
    revokeBrowserResult();
    exportPanel.classList.add("hidden");
    metaTime.classList.add("hidden");
    tabCompare.disabled = true;
    switchStageTab("frame");

    const loader = new Image();
    loader.onload = () => {
      state.naturalW = loader.naturalWidth;
      state.naturalH = loader.naturalHeight;

      sourceImg.src = state.objectUrl;
      matImg.src = state.objectUrl;
      originalImg.src = state.objectUrl;

      dropzone.classList.add("hidden");
      workspace.classList.remove("hidden");
      changePhotoBtn.classList.remove("hidden");
      upscaleBtn.disabled = false;

      requestAnimationFrame(() => updateAllPreviews());
    };
    loader.src = state.objectUrl;
  }

  function computeCropRect(w, h, targetAspect, cx, cy, zoom) {
    const srcAspect = w / h;
    let baseW, baseH;
    if (srcAspect > targetAspect) {
      baseH = h;
      baseW = baseH * targetAspect;
    } else {
      baseW = w;
      baseH = baseW / targetAspect;
    }
    const cw = Math.max(16, baseW / zoom);
    const ch = Math.max(16, baseH / zoom);
    let left = cx * w - cw / 2;
    let top = cy * h - ch / 2;
    left = Math.max(0, Math.min(w - cw, left));
    top = Math.max(0, Math.min(h - ch, top));
    return { left, top, width: cw, height: ch };
  }

  function formatRatio(a, b) {
    const r = a / b;
    if (Math.abs(r - 0.8) < 0.03) return "4:5";
    if (Math.abs(r - 1.25) < 0.03) return "5:4";
    if (Math.abs(r - 1.0) < 0.03) return "1:1";
    if (Math.abs(r - 0.75) < 0.03) return "3:4";
    if (Math.abs(r - 1.333) < 0.03) return "4:3";
    if (Math.abs(r - 0.667) < 0.03) return "2:3";
    if (Math.abs(r - 1.5) < 0.03) return "3:2";
    return `${r.toFixed(2)}:1`;
  }

  function updateButtonLabel() {
    if (!state.file) {
      upscaleBtn.textContent = "Upscale";
      return;
    }
    if (state.framingMode === "original") {
      upscaleBtn.textContent = `Upscale ${state.scaleFactor}×`;
    } else {
      upscaleBtn.textContent = `Upscale ${state.printWidth}×${state.printHeight}″`;
    }
  }

  function updateAllPreviews() {
    updateButtonLabel();
    if (!state.naturalW || !state.naturalH) return;

    const wIn = Math.max(1, state.printWidth);
    const hIn = Math.max(1, state.printHeight);
    const targetW = Math.round(wIn * state.dpi);
    const targetH = Math.round(hIn * state.dpi);
    const targetAspect = wIn / hIn;
    const srcAspect = state.naturalW / state.naturalH;

    aspectNote.textContent =
      state.framingMode === "original"
        ? formatRatio(state.naturalW, state.naturalH)
        : `${formatRatio(state.naturalW, state.naturalH)} → ${formatRatio(wIn, hIn)}`;

    targetPxReadout.textContent = `${targetW.toLocaleString()} × ${targetH.toLocaleString()} px`;
    pureTargetPx.textContent = `${(state.naturalW * state.scaleFactor).toLocaleString()} × ${(state.naturalH * state.scaleFactor).toLocaleString()} px`;

    cropWrapper.classList.toggle("hidden", state.framingMode !== "crop");
    matStage.classList.toggle("hidden", state.framingMode !== "fit");
    originalStage.classList.toggle("hidden", state.framingMode !== "original");

    printSizePanel.classList.toggle("hidden", state.framingMode === "original");
    pureScalePanel.classList.toggle("hidden", state.framingMode !== "original");
    cropControls.classList.toggle("hidden", state.framingMode !== "crop");
    matControls.classList.toggle("hidden", state.framingMode !== "fit");
    centerCropBtn.classList.toggle("hidden", state.framingMode !== "crop");

    if (state.framingMode === "crop") {
      updateCropBoxVisual(targetAspect);
    } else if (state.framingMode === "fit") {
      updateMatVisual(wIn, hIn);
    } else {
      originalCaption.textContent = `${(state.naturalW * state.scaleFactor).toLocaleString()} × ${(state.naturalH * state.scaleFactor).toLocaleString()} px`;
    }

    metaSource.textContent = `${state.naturalW}×${state.naturalH}`;

    if (state.framingMode === "crop") {
      const rect = computeCropRect(
        state.naturalW,
        state.naturalH,
        targetAspect,
        state.cropCenterX,
        state.cropCenterY,
        state.cropZoom
      );
      const rawDpi = Math.round(Math.min(rect.width / wIn, rect.height / hIn));
      const aiDpi = Math.round(rawDpi * 4);
      metaTarget.textContent = `${targetW}×${targetH} (${wIn}×${hIn}″)`;
      metaQuality.textContent = `${rawDpi} → ${aiDpi} DPI`;
    } else if (state.framingMode === "fit") {
      const innerW = Math.max(0.5, wIn - 2 * state.matBorder);
      const innerH = Math.max(0.5, hIn - 2 * state.matBorder);
      const placedHIn = Math.min(innerW / srcAspect, innerH);
      const placedWIn = placedHIn * srcAspect;
      const rawDpi = Math.round(Math.min(state.naturalW / placedWIn, state.naturalH / placedHIn));
      const aiDpi = Math.round(rawDpi * 4);
      metaTarget.textContent = `${targetW}×${targetH} (${wIn}×${hIn}″)`;
      metaQuality.textContent = `${rawDpi} → ${aiDpi} DPI`;
    } else {
      const outW = state.naturalW * state.scaleFactor;
      const outH = state.naturalH * state.scaleFactor;
      metaTarget.textContent = `${outW}×${outH}`;
      metaQuality.textContent = `${(outW / 300).toFixed(1)}×${(outH / 300).toFixed(1)}″ @ 300 DPI`;
    }
  }

  function updateCropBoxVisual(targetAspect) {
    const dispW = sourceImg.clientWidth;
    const dispH = sourceImg.clientHeight;
    if (!dispW || !dispH) return;

    const rect = computeCropRect(
      dispW,
      dispH,
      targetAspect,
      state.cropCenterX,
      state.cropCenterY,
      state.cropZoom
    );
    cropBox.style.left = `${rect.left}px`;
    cropBox.style.top = `${rect.top}px`;
    cropBox.style.width = `${rect.width}px`;
    cropBox.style.height = `${rect.height}px`;
  }

  function updateMatVisual(wIn, hIn) {
    const vpRect = frameViewport.getBoundingClientRect();
    const maxW = Math.max(200, vpRect.width - 56);
    const maxH = Math.max(200, vpRect.height - 68);
    const aspect = wIn / hIn;

    let paperW, paperH;
    if (maxW / maxH > aspect) {
      paperH = maxH;
      paperW = paperH * aspect;
    } else {
      paperW = maxW;
      paperH = paperW / aspect;
    }

    matPaper.style.width = `${Math.round(paperW)}px`;
    matPaper.style.height = `${Math.round(paperH)}px`;
    matPaper.style.backgroundColor = state.matColor;

    const padPxX = (state.matBorder / wIn) * paperW;
    const padPxY = (state.matBorder / hIn) * paperH;
    matImg.style.maxWidth = `${Math.max(24, Math.round(paperW - 2 * padPxX))}px`;
    matImg.style.maxHeight = `${Math.max(24, Math.round(paperH - 2 * padPxY))}px`;

    const srcAspect = state.naturalW / state.naturalH;
    const availWIn = Math.max(0.5, wIn - 2 * state.matBorder);
    const availHIn = Math.max(0.5, hIn - 2 * state.matBorder);
    let imgWIn, imgHIn;
    if (availWIn / availHIn > srcAspect) {
      imgHIn = availHIn;
      imgWIn = imgHIn * srcAspect;
    } else {
      imgWIn = availWIn;
      imgHIn = imgWIn / srcAspect;
    }
    matCaption.textContent = `Image ${imgWIn.toFixed(1)}×${imgHIn.toFixed(1)}″ on ${wIn}×${hIn}″ sheet`;
  }

  // Draggable Crop Box (pointer capture + multi-touch guard)
  let cropDrag = null;
  cropBox.addEventListener("pointerdown", (e) => {
    if (cropDrag) return;
    e.preventDefault();
    cropBox.setPointerCapture(e.pointerId);
    cropDrag = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startCx: state.cropCenterX,
      startCy: state.cropCenterY,
    };
  });

  cropBox.addEventListener("pointermove", (e) => {
    if (!cropDrag || e.pointerId !== cropDrag.pointerId) return;
    const dispW = sourceImg.clientWidth;
    const dispH = sourceImg.clientHeight;
    if (!dispW || !dispH) return;

    const dx = (e.clientX - cropDrag.startX) / dispW;
    const dy = (e.clientY - cropDrag.startY) / dispH;

    const targetAspect = state.printWidth / state.printHeight;
    const rect = computeCropRect(dispW, dispH, targetAspect, 0.5, 0.5, state.cropZoom);
    const halfWFrac = rect.width / 2 / dispW;
    const halfHFrac = rect.height / 2 / dispH;

    state.cropCenterX = Math.max(halfWFrac, Math.min(1 - halfWFrac, cropDrag.startCx + dx));
    state.cropCenterY = Math.max(halfHFrac, Math.min(1 - halfHFrac, cropDrag.startCy + dy));
    updateCropBoxVisual(targetAspect);
  });

  cropBox.addEventListener("pointerup", (e) => {
    if (cropDrag && e.pointerId === cropDrag.pointerId) cropDrag = null;
  });
  cropBox.addEventListener("pointercancel", () => {
    cropDrag = null;
  });

  // Tabs
  function switchStageTab(tab) {
    const isCompare = tab === "compare";
    tabFrame.classList.toggle("active", !isCompare);
    tabCompare.classList.toggle("active", isCompare);
    tabFrame.setAttribute("aria-selected", String(!isCompare));
    tabCompare.setAttribute("aria-selected", String(isCompare));
    frameViewport.classList.toggle("hidden", isCompare);
    compareViewport.classList.toggle("hidden", !isCompare);
    frameTools.classList.toggle("hidden", isCompare);
    compareTools.classList.toggle("hidden", !isCompare);

    if (isCompare) {
      requestAnimationFrame(() => layoutCompareStage());
    } else {
      requestAnimationFrame(() => updateAllPreviews());
    }
  }

  tabFrame.addEventListener("click", () => switchStageTab("frame"));
  tabCompare.addEventListener("click", () => {
    if (!tabCompare.disabled) switchStageTab("compare");
  });

  // Compare Stage (clip-path)
  function layoutCompareStage() {
    if (!imgUpscaled.naturalWidth || !imgUpscaled.naturalHeight) return;
    const stageRect = compareStage.getBoundingClientRect();
    const natW = imgUpscaled.naturalWidth;
    const natH = imgUpscaled.naturalHeight;

    let displayW, displayH;
    if (state.zoomMode === "fit") {
      const maxW = Math.max(180, stageRect.width - 16);
      const maxH = Math.max(180, stageRect.height - 16);
      const ratio = Math.min(maxW / natW, maxH / natH, 1);
      displayW = Math.round(natW * ratio);
      displayH = Math.round(natH * ratio);
      state.panX = 0;
      state.panY = 0;
      comparePan.classList.remove("zoomed");
    } else {
      displayW = Math.round(natW * state.zoomMode);
      displayH = Math.round(natH * state.zoomMode);
      comparePan.classList.add("zoomed");
    }

    state.compareBaseW = displayW;
    state.compareBaseH = displayH;

    comparePan.style.width = `${displayW}px`;
    comparePan.style.height = `${displayH}px`;
    imgUpscaled.style.width = `${displayW}px`;
    imgUpscaled.style.height = `${displayH}px`;
    imgBaseline.style.width = `${displayW}px`;
    imgBaseline.style.height = `${displayH}px`;

    applyCompareTransform();
    applySplit();
  }

  function applyCompareTransform() {
    comparePan.style.transform = `translate3d(${state.panX}px, ${state.panY}px, 0)`;
  }

  function applySplit() {
    const pct = Math.max(0, Math.min(100, state.splitPct));
    imgBaseline.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    compareDivider.style.left = `${pct}%`;
  }

  let splitPointerId = null;
  compareDivider.addEventListener("pointerdown", (e) => {
    if (splitPointerId !== null) return;
    e.stopPropagation();
    e.preventDefault();
    compareDivider.setPointerCapture(e.pointerId);
    splitPointerId = e.pointerId;
  });

  compareDivider.addEventListener("pointermove", (e) => {
    if (e.pointerId !== splitPointerId) return;
    const rect = comparePan.getBoundingClientRect();
    if (!rect.width) return;
    state.splitPct = ((e.clientX - rect.left) / rect.width) * 100;
    applySplit();
  });

  compareDivider.addEventListener("pointerup", (e) => {
    if (e.pointerId === splitPointerId) splitPointerId = null;
  });
  compareDivider.addEventListener("pointercancel", () => {
    splitPointerId = null;
  });

  let panDrag = null;
  comparePan.addEventListener("pointerdown", (e) => {
    if (state.zoomMode === "fit" || splitPointerId !== null || panDrag) return;
    e.preventDefault();
    comparePan.setPointerCapture(e.pointerId);
    panDrag = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      origX: state.panX,
      origY: state.panY,
    };
  });

  comparePan.addEventListener("pointermove", (e) => {
    if (!panDrag || e.pointerId !== panDrag.pointerId) return;
    const maxPanX = Math.max(0, (state.compareBaseW - compareStage.clientWidth) / 2 + 48);
    const maxPanY = Math.max(0, (state.compareBaseH - compareStage.clientHeight) / 2 + 48);
    state.panX = Math.max(-maxPanX, Math.min(maxPanX, panDrag.origX + (e.clientX - panDrag.startX)));
    state.panY = Math.max(-maxPanY, Math.min(maxPanY, panDrag.origY + (e.clientY - panDrag.startY)));
    applyCompareTransform();
  });

  comparePan.addEventListener("pointerup", (e) => {
    if (panDrag && e.pointerId === panDrag.pointerId) panDrag = null;
  });
  comparePan.addEventListener("pointercancel", () => {
    panDrag = null;
  });

  document.querySelectorAll(".zoom-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".zoom-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const val = btn.dataset.zoom;
      state.zoomMode = val === "fit" ? "fit" : Number(val);
      state.panX = 0;
      state.panY = 0;
      layoutCompareStage();
    });
  });

  // Inspector Wiring
  document.querySelectorAll("#framingModes .seg-opt").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#framingModes .seg-opt").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.framingMode = btn.dataset.mode;
      switchStageTab("frame");
      updateAllPreviews();
    });
  });

  document.querySelectorAll("#sizePresets .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll("#sizePresets .chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      state.printWidth = Number(chip.dataset.w);
      state.printHeight = Number(chip.dataset.h);
      printWidthInput.value = String(state.printWidth);
      printHeightInput.value = String(state.printHeight);
      updateAllPreviews();
    });
  });

  function onCustomDimChange() {
    state.printWidth = Math.max(1, Math.min(60, Number(printWidthInput.value) || 12));
    state.printHeight = Math.max(1, Math.min(60, Number(printHeightInput.value) || 12));
    document.querySelectorAll("#sizePresets .chip").forEach((c) => {
      c.classList.toggle(
        "active",
        Number(c.dataset.w) === state.printWidth && Number(c.dataset.h) === state.printHeight
      );
    });
    updateAllPreviews();
  }

  printWidthInput.addEventListener("input", onCustomDimChange);
  printHeightInput.addEventListener("input", onCustomDimChange);
  printDpiSelect.addEventListener("change", () => {
    state.dpi = Number(printDpiSelect.value) || 300;
    updateAllPreviews();
  });

  cropZoomInput.addEventListener("input", () => {
    state.cropZoom = Number(cropZoomInput.value);
    cropZoomVal.textContent = `${state.cropZoom.toFixed(2)}×`;
    updateAllPreviews();
  });

  centerCropBtn.addEventListener("click", () => {
    state.cropCenterX = 0.5;
    state.cropCenterY = 0.5;
    state.cropZoom = 1.0;
    cropZoomInput.value = "1";
    cropZoomVal.textContent = "1.00×";
    updateAllPreviews();
  });

  matBorderInput.addEventListener("input", () => {
    state.matBorder = Number(matBorderInput.value);
    matBorderVal.textContent = `${state.matBorder.toFixed(2).replace(/\.00$/, ".0")}″`;
    updateAllPreviews();
  });

  document.querySelectorAll(".swatch").forEach((sw) => {
    sw.addEventListener("click", () => {
      document.querySelectorAll(".swatch").forEach((s) => s.classList.remove("active"));
      sw.classList.add("active");
      state.matColor = sw.dataset.color;
      matColorPicker.value = state.matColor;
      updateAllPreviews();
    });
  });

  matColorPicker.addEventListener("input", () => {
    document.querySelectorAll(".swatch").forEach((s) => s.classList.remove("active"));
    state.matColor = matColorPicker.value;
    updateAllPreviews();
  });

  document.querySelectorAll("#scaleFactors .seg-opt").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#scaleFactors .seg-opt").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.scaleFactor = Number(btn.dataset.scale);
      updateAllPreviews();
    });
  });

  document.querySelectorAll("#modelSelector .seg-opt").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#modelSelector .seg-opt").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.modelId = btn.dataset.model;
    });
  });

  autoMultipassInput.addEventListener("change", () => {
    state.autoMultipass = autoMultipassInput.checked;
    updateAllPreviews();
  });

  aiStrengthInput.addEventListener("input", () => {
    const v = Number(aiStrengthInput.value);
    state.aiStrength = v / 100;
    aiStrengthVal.textContent = `${v}%`;
  });

  printSharpenInput.addEventListener("input", () => {
    state.printSharpen = Number(printSharpenInput.value);
    sharpenVal.textContent = `${state.printSharpen}%`;
  });

  // Dropzone
  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") fileInput.click();
  });
  changePhotoBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      handleFile(fileInput.files[0]);
      fileInput.value = "";
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    window.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    window.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  window.addEventListener("drop", (e) => {
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) handleFile(f);
  });

  window.addEventListener("resize", () => {
    if (!frameViewport.classList.contains("hidden")) updateAllPreviews();
    if (!compareViewport.classList.contains("hidden")) layoutCompareStage();
  });

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }
  function hideError() {
    errorBanner.classList.add("hidden");
  }

  function revokeBrowserResult() {
    if (state.browserResult) {
      if (state.browserResult.upscaled_url) URL.revokeObjectURL(state.browserResult.upscaled_url);
      if (state.browserResult.baseline_url) URL.revokeObjectURL(state.browserResult.baseline_url);
      state.browserResult = null;
    }
  }

  function buildDownloadFilename(ext) {
    const rawName = (state.file && state.file.name) || "image";
    const stem = rawName.replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9._-]+/g, "_") || "image";
    const suffix =
      state.framingMode === "original"
        ? `${state.scaleFactor}x_${state.dpi}dpi`
        : `${state.printWidth}x${state.printHeight}in_${state.dpi}dpi`;
    return `${stem}_${suffix}.${ext}`;
  }

  upscaleBtn.addEventListener("click", async () => {
    if (!state.file) return;
    hideError();
    upscaleBtn.disabled = true;
    progressOverlay.classList.remove("hidden");
    progressFill.style.width = "3%";
    progressPct.textContent = "3%";
    progressMsg.textContent = "Starting…";

    try {
      if (state.runtimeMode === "browser") {
        if (!window.PrintScaleBrowserEngine) {
          throw new Error("Browser upscaler failed to load.");
        }
        revokeBrowserResult();
        const result = await window.PrintScaleBrowserEngine.process(
          state.file,
          {
            modelId: state.modelId,
            framingMode: state.framingMode,
            printWidth: state.printWidth,
            printHeight: state.printHeight,
            dpi: state.dpi,
            cropCenterX: state.cropCenterX,
            cropCenterY: state.cropCenterY,
            cropZoom: state.cropZoom,
            matBorder: state.matBorder,
            matColor: state.matColor,
            scaleFactor: state.scaleFactor,
            autoMultipass: state.autoMultipass,
            aiStrength: state.aiStrength,
            printSharpen: state.printSharpen,
          },
          (pct, msg) => {
            const p = Math.max(3, Math.round(pct * 100));
            progressFill.style.width = `${p}%`;
            progressPct.textContent = `${p}%`;
            progressMsg.textContent = msg;
          }
        );
        state.browserResult = result;
        deviceMeta.textContent = `On-Device · ${result.device_used}`;
        await onJobComplete(null, result);
        return;
      }

      const form = new FormData();
      form.append("file", state.file);
      form.append("model_id", state.modelId);
      form.append("framing_mode", state.framingMode);
      form.append("print_width_in", String(state.printWidth));
      form.append("print_height_in", String(state.printHeight));
      form.append("dpi", String(state.dpi));
      form.append("crop_center_x", String(state.cropCenterX));
      form.append("crop_center_y", String(state.cropCenterY));
      form.append("crop_zoom", String(state.cropZoom));
      form.append("mat_border_in", String(state.matBorder));
      form.append("mat_color", state.matColor);
      form.append("scale_factor", String(state.scaleFactor));
      form.append("auto_multipass", String(state.autoMultipass));
      form.append("ai_strength", String(state.aiStrength));
      form.append("print_sharpen", String(state.printSharpen));

      const resp = await fetch("./api/jobs", { method: "POST", body: form });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || "Could not start job.");
      }
      const { job_id } = await resp.json();
      state.currentJobId = job_id;
      await pollJob(job_id);
    } catch (err) {
      progressOverlay.classList.add("hidden");
      showError(err.message || "Upscaling failed.");
      upscaleBtn.disabled = false;
    }
  });

  async function pollJob(jobId) {
    while (true) {
      const resp = await fetch(`./api/jobs/${jobId}`);
      if (!resp.ok) throw new Error("Connection lost.");
      const data = await resp.json();

      const pct = Math.max(3, Math.round((data.progress || 0) * 100));
      progressFill.style.width = `${pct}%`;
      progressPct.textContent = `${pct}%`;
      progressMsg.textContent = data.message || "Processing…";

      if (data.status === "error") throw new Error(data.error || "Upscaling failed.");
      if (data.status === "done" && data.result) {
        await onJobComplete(jobId, data.result);
        return;
      }
      await new Promise((r) => setTimeout(r, 280));
    }
  }

  async function onJobComplete(jobId, result) {
    progressMsg.textContent = "Loading preview…";
    const loadImg = (el, url) =>
      new Promise((resolve, reject) => {
        el.onload = resolve;
        el.onerror = reject;
        el.src = url.startsWith("blob:") ? url : `${url}?t=${Date.now()}`;
      });

    await Promise.all([
      loadImg(imgUpscaled, result.upscaled_url),
      loadImg(imgBaseline, result.baseline_url),
    ]);

    progressOverlay.classList.add("hidden");
    upscaleBtn.disabled = false;
    tabCompare.disabled = false;

    state.zoomMode = "fit";
    state.splitPct = 50;
    document.querySelectorAll(".zoom-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.zoom === "fit");
    });

    const [fw, fh] = result.final_size;
    metaTarget.textContent = `${fw}×${fh} (${result.print_width_in}×${result.print_height_in}″)`;
    metaQuality.textContent = `${result.effective_dpi_before_upscale} → ${result.effective_dpi_after_ai} DPI`;
    metaTime.textContent = `${result.elapsed_seconds}s`;
    metaTime.classList.remove("hidden");

    exportDpiBadge.textContent = `${result.dpi} DPI${result.has_icc_profile ? " · ICC" : ""}`;
    exportSummary.textContent = `${fw.toLocaleString()} × ${fh.toLocaleString()} px · ${result.print_width_in}×${result.print_height_in}″`;
    exportPanel.classList.remove("hidden");

    switchStageTab("compare");
  }

  document.querySelectorAll(".export-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const fmt = btn.dataset.fmt;
      if (state.runtimeMode === "browser") {
        if (!state.browserResult || !state.browserResult.canvas) return;
        const origText = btn.textContent;
        btn.disabled = true;
        btn.textContent = "…";
        try {
          const { blob, ext } = await window.PrintScaleBrowserEngine.exportCanvas(
            state.browserResult.canvas,
            fmt,
            state.browserResult.dpi
          );
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = buildDownloadFilename(ext);
          document.body.appendChild(a);
          a.click();
          a.remove();
          setTimeout(() => URL.revokeObjectURL(url), 10000);
        } finally {
          btn.disabled = false;
          btn.textContent = origText;
        }
        return;
      }
      if (!state.currentJobId) return;
      window.location.href = `./api/jobs/${state.currentJobId}/download?format=${fmt}`;
    });
  });

  loadSystemInfo();
})();
