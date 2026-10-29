#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Usage: run_router_step0.sh /absolute/fresh-output-dir (inside the pinned image, one GPU,
# from an unpacked overlay). Router step 0: gate GEMM cold vs L2-warm, topk, fused v2.
export TMPDIR=/data/tmp
set -euo pipefail
ROOT=$(dirname "$(dirname "$(dirname "$(realpath "$0")")")")
OUT=${1:?usage: run_router_step0.sh /absolute/fresh-output-dir}
[[ "$OUT" = /* && ! -e "$OUT" ]] || { printf 'Use a fresh absolute output directory\n' >&2; exit 1; }
mkdir -p "$OUT/tmp"
export TMPDIR="$OUT/tmp"
bash "$ROOT/superinfer/align/node_check.sh" --overlay | tee "$OUT/node_check.log"
grep -q '^ALIGN-NODE PASS' "$OUT/node_check.log"
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.sm --format=csv | tee "$OUT/gpu.txt"
timeout --signal=TERM --kill-after=10s 280s \
  python3 -I "$ROOT/superinfer/bench/router_step0.py" --build-dir "$OUT/build" \
  --output "$OUT/router_step0.json" 2>&1 | tee "$OUT/router_step0.log"
