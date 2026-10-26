#!/usr/bin/env bash
set -euo pipefail
export TMPDIR=/data/tmp
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=''
exec "${PY:-$ROOT/.venv/bin/python}" -m superinfer.mpk.adapters.mirage.dspark_executor "$@"
