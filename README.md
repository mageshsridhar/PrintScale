# PrintScale

100% private 4× AI image super-resolution and print preparation studio. Every image stays on your device — zero cloud uploads.

**Live Web App (runs 100% in your browser via WebGPU / WASM):**  
https://mageshsridhar.github.io/PrintScale/

![PrintScale — 4x5 to 12x12 Crop Framing (Light Mode)](assets/screenshot-crop-light.png)

## Screenshots

| Before / After Comparison & 300 DPI Export (Dark Mode) | 12×12″ Gallery Mat Mode (Zero Cropping) |
| --- | --- |
| ![Before and After Comparison in Dark Mode](assets/screenshot-compare-dark.png) | ![12x12 Gallery Mat Mode](assets/screenshot-mat-light.png) |

## Two Ways to Run (Both 100% Private)

### 1. Directly on GitHub Pages (No Install)
Open **https://mageshsridhar.github.io/PrintScale/** on your phone or computer. It loads compact ONNX 4× models directly into your browser (`WebGPU` with automatic `WASM` fallback) and embeds genuine **300 DPI** metadata into exported PNG, TIFF, and JPEG files—without ever uploading your photo.

### 2. Local Mac Studio (Apple Silicon MPS GPU — Full 64 MB Photo Model)
For maximum speed and full-size `RealESRGAN_x4plus` quality on large prints:

```bash
git clone https://github.com/mageshsridhar/PrintScale.git
cd PrintScale
./download-models.sh
./start.sh            # Mac only (127.0.0.1)
./start.sh --lan      # Mac + phone over local Wi-Fi
```

## Print Workflows (`4×5 → 12×12` & Custom Sizes)

- **Crop** — Drag an interactive square (or custom aspect) viewfinder crop frame directly over your photo, upscale 4×, and master to **3600 × 3600 px @ 300 DPI**.
- **Mat** — Keep 100% of your original 4×5 photo intact inside a 12×12″ gallery paper border (white, warm archival, black, or custom color).
- **Original** — Pure 4× or 2× super-resolution preserving the original aspect ratio.
- **Compare** — Drag a split-screen slider comparing standard resizing vs. 4× super-resolution at Fit, 100%, and 200% zoom before exporting.
- **Export** — Lossless **PNG**, print-shop **TIFF**, or 96% **JPEG**, all with embedded **300 DPI** metadata.
