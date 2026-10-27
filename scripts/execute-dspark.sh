#!/usr/bin/env bash
set -euo pipefail
if [ -d /data ]; then export TMPDIR=/data/tmp; else export TMPDIR=${TMPDIR:-/workspace/tmp}; fi  # a node has no /data
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
[[ " $* " == *" --device "* ]] || export CUDA_VISIBLE_DEVICES=''  # only --device may see a card
exec "${PY:-$ROOT/.venv/bin/python}" -m superinfer.mpk.adapters.mirage.dspark_executor "$@"
