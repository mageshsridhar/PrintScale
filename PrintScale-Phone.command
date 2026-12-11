#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
echo "Starting PrintScale Local Studio (Mac + Phone over Wi-Fi)..."
echo "Keep this window open while using PrintScale. Press Ctrl+C to quit."
echo ""
exec uv run printscale serve --lan --no-browser --port "${PRINTSCALE_PORT:-8765}"
