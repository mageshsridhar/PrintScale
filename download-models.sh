#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models

echo "Downloading RealESRGAN_x4plus.pth (64 MB — Photos)..."
curl -L --fail --progress-bar -o models/RealESRGAN_x4plus.pth \
  "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"

echo "Downloading RealESRGAN_x4plus_anime_6B.pth (17 MB — Illustrations)..."
curl -L --fail --progress-bar -o models/RealESRGAN_x4plus_anime_6B.pth \
  "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"

echo "Done! Run ./start.sh to launch PrintScale locally."
