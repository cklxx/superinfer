#!/usr/bin/env bash
# Public boundary suite followed by three synthetic, device-free measurements.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}"

echo "== black-box pytest"
"$PY" -m pytest -q tests

for scenario in serve short speculation; do
    echo "== smoke: $scenario (SYNTHETIC; no device)"
    "$PY" scripts/black_box_smoke.py "$scenario"
done
