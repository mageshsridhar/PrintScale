#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec uv run printscale serve --port "${PRINTSCALE_PORT:-8765}" "$@"
