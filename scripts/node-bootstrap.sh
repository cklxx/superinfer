#!/usr/bin/env bash
# One-command setup through preflight; never launches a model or rents a device.
#   bash scripts/node-bootstrap.sh [--cpu] [MODEL_DIR]
# --cpu installs CPU torch and skips only flashinfer and the SM90 device check.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/node-env.sh"
cd "$REPO"
CPU=0 MODEL=""
for arg in "$@"; do
  case "$arg" in
    --cpu) CPU=1 ;;
    -h|--help) sed -n '2,4p' "$0"; exit 0 ;;
    -*) echo "unknown option: $arg" >&2; exit 2 ;;
    *) [[ -z "$MODEL" ]] || { echo "only one MODEL_DIR is accepted" >&2; exit 2; }; MODEL="$arg" ;;
  esac
done
mkdir -p "$TMPDIR"
UV="${UV:-uv}"
command -v "$UV" >/dev/null || { echo "node-bootstrap: uv is required" >&2; exit 1; }
if [[ ! -x "$PY" ]]; then
  [[ "$PY" == "$REPO/.venv/bin/python" ]] || { echo "node-bootstrap: no interpreter at PY=$PY" >&2; exit 1; }
  "$UV" venv --python 3.12 "$REPO/.venv"
fi
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
if (( CPU )); then export CUDA_VISIBLE_DEVICES=""; fi
if ! "$PY" -c 'import sys, torch; assert hasattr(torch, "float8_e8m0fnu"); assert sys.argv[1] == "1" or (torch.version.cuda or "").startswith("12.")' "$CPU" >/dev/null 2>&1; then
  if (( CPU )); then torch_index=https://download.pytorch.org/whl/cpu
  else torch_index=https://download.pytorch.org/whl/cu126; fi
  "$UV" pip install --python "$PY" --index-url "$torch_index" torch==2.8.0
fi
"$UV" pip install --python "$PY" z3-solver==4.16.0.0 'cuda-python<13' graphviz safetensors numpy
if (( ! CPU )); then
  "$UV" pip install --python "$PY" flashinfer-python==0.7.2.post1
fi
bash "$REPO/scripts/build-mirage-native.sh"
flags=()
(( CPU )) && flags+=(--cpu)
if [[ -n "$MODEL" ]]; then flags+=("$MODEL"); else flags+=(--bootstrap); fi
exec bash "$REPO/scripts/node-preflight.sh" "${flags[@]}"
