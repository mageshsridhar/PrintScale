#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
echo "Starting PrintScale Local Studio..."
echo "Keep this window open while using PrintScale. Press Ctrl+C to quit."
echo ""
exec uv run printscale serve --port "${PRINTSCALE_PORT:-8765}"
