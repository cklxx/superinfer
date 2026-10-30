#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Inside the pinned image, on an overlay containing #475 and the GSM8K eval.
# Q1_PYTHON must name the pinned image interpreter (or an equivalent venv).
export TMPDIR=/data/tmp
set -euo pipefail
ROOT=$(dirname "$(dirname "$(dirname "$(realpath "$0")")")")
OUT=${1:?usage: Q1_PYTHON=/image/python q1_gsm8k_s1.sh /absolute/fresh-output-dir}
: "${Q1_PYTHON:?set Q1_PYTHON to the pinned image interpreter}"
[[ "$OUT" = /* && ! -e "$OUT" ]] || { echo 'Use a fresh absolute output directory' >&2; exit 1; }
if env | grep -E '^SUPERINFER_' | grep -v '^SUPERINFER_ATTN_BUILD='; then
  echo 'Unset inherited SUPERINFER_* controls: use the default stack' >&2
  exit 1
fi
export Q1_S1=1 PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH}
export SUPERINFER_ATTN_BUILD=$OUT/attn-build TORCH_EXTENSIONS_DIR=$OUT/torch-ext
exec bash "$ROOT/superinfer/bench/q1_gsm8k.sh" "$OUT" \
  'VLLM_DSPARK_POST_FORWARD_GRAPH=1 SUPERINFER_DSPARK_PREPARE_NEXT=1' \
  'VLLM_DSPARK_POST_FORWARD_GRAPH=0 SUPERINFER_DSPARK_PREPARE_NEXT=0'
