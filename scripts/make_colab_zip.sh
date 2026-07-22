#!/usr/bin/env bash
# Create a zip you can upload to Colab if git clone is inconvenient.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/docforge-vlm-colab.zip}"
cd "$ROOT"
rm -f "$OUT"
zip -r "$OUT" \
  configs docforge scripts notebooks docs \
  requirements.txt pyproject.toml README.md .gitignore \
  -x "**/__pycache__/*" "**/*.pyc" "data/*" "outputs/preview/*" "outputs/lora*"
echo "Wrote $OUT"
ls -lh "$OUT"
