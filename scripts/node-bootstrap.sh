#!/usr/bin/env bash
# One-command setup through preflight; never launches a model or rents a device.
#   bash scripts/node-bootstrap.sh [--cpu] [--stage single|single-real|four|eight] [MODEL_DIR]
# --cpu installs CPU torch and skips only flashinfer, scripts/preflight-node.sh and the SM90 device check.
# --stage (default single) selects the preflight-node.sh rows; four and eight also install OpenMPI, mpi4py and NVSHMEM
# (the nvidia-nvshmem-cu12 wheel, found by superinfer/mpk/adapters/mirage/compile_paths.py at compile time).
# Order: venv and packages, then preflight-node.sh (stops here on any FAIL), then the native build, then
# preflight-node.sh --built, then node-preflight.sh. Every step below was run by hand on the 8xH200 node
# (docs/reports/eight-card-node-recipe.md).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/node-env.sh"
cd "$REPO"
CPU=0 MODEL="" STAGE=single
while (( $# )); do
  case "$1" in
    --cpu) CPU=1 ;;
    --stage) STAGE=${2:-}; shift ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    -*) echo "unknown option: $1" >&2; exit 2 ;;
    *) [[ -z "$MODEL" ]] || { echo "only one MODEL_DIR is accepted" >&2; exit 2; }; MODEL="$1" ;;
  esac
  shift
done
case "$STAGE" in single|single-real|four|eight) ;; *) echo "unknown stage: $STAGE" >&2; exit 2 ;; esac
mkdir -p "$TMPDIR"
UV="${UV:-uv}"
if ! command -v "$UV" >/dev/null; then  # the CUDA images ship no uv; pip has it
  python3 -m pip install -q uv
  UV="$(python3 -c 'import sysconfig; print(sysconfig.get_path("scripts"))')/uv"
fi
command -v "$UV" >/dev/null || { echo "node-bootstrap: uv is required" >&2; exit 1; }
export UV
MULTI=0
case "$STAGE" in four|eight) MULTI=1 ;; esac  # ranks under mpirun, NVSHMEM between them
if (( MULTI )) && ! command -v mpirun >/dev/null && [[ $(id -u) == 0 ]]; then
  apt-get update -qq && apt-get install -y -qq openmpi-bin libopenmpi-dev
fi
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
"$UV" pip install --python "$PY" z3-solver==4.16.0.0 'cuda-python<13' graphviz safetensors numpy httpx cmake==3.31.6 tokenizers \
  pydantic==2.14.1  # node_reference.py prompts --set agent|all (chat.py's encoder), node-dspark.sh DSPARK_PROMPTS
export CMAKE="${CMAKE:-$(dirname "$PY")/cmake}"
if (( MULTI )); then
  "$UV" pip install --python "$PY" mpi4py nvidia-nvshmem-cu12==3.8.0
  # nvcc links -lnvshmem_host; the wheel ships only libnvshmem_host.so.3
  nvshmem_lib=$("$PY" -c 'import nvidia, pathlib; print(next(p for p in (pathlib.Path(d) / "nvshmem/lib" for d in nvidia.__path__) if p.is_dir()))')
  ln -sf libnvshmem_host.so.3 "$nvshmem_lib/libnvshmem_host.so"
fi
if (( ! CPU )); then
  "$UV" pip install --python "$PY" flashinfer-python==0.7.2.post1
  bash "$REPO/scripts/preflight-node.sh" "$STAGE" || { echo "node-bootstrap: preflight-node FAIL; nothing built" >&2; exit 1; }
fi
bash "$REPO/scripts/build-mirage-native.sh"
if (( ! CPU )); then  # core.so missing from the package, or linking a libz3 the venv does not import
  bash "$REPO/scripts/preflight-node.sh" "$STAGE" --built || { echo "node-bootstrap: preflight-node --built FAIL" >&2; exit 1; }
fi
flags=()
(( CPU )) && flags+=(--cpu)
if [[ -n "$MODEL" ]]; then flags+=("$MODEL"); else flags+=(--bootstrap); fi
exec bash "$REPO/scripts/node-preflight.sh" "${flags[@]}"
