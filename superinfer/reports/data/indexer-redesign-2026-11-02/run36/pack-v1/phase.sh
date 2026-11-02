#!/usr/bin/env bash
# Indexer TP4 merge micro-benchmark (PR #47 part (a)), diag1 sub-pack contract: 4 GPUs, no model,
# no server, no private vLLM (imports the image's vLLM read-only, python -I -B). Writes only OUT and
# /workspace/tmp/imerge. Exit 0 = valid measurement (all correctness checks pass); the verdict is
# the last line of OUT/summary.txt. Frozen rule: PR #47, merge + skew [7, 20] us/layer.
set -uo pipefail
OUT=${1:?usage: phase.sh OUT}
HERE=$(cd "$(dirname "$0")" && pwd)
WS=${IMERGE_DRY_WORKSPACE:-/workspace}  # override for CPU dry runs only
T=$WS/tmp/imerge; mkdir -p "$T"
export TMPDIR=$T XDG_CACHE_HOME=$T/cache TRITON_CACHE_DIR=$T/triton VLLM_CACHE_ROOT=$T/vllm CUTE_DSL_CACHE_DIR=$T/cute
verdict() { echo "IMERGE $1" >> "$OUT/summary.txt"; log "IMERGE $1"; exit "$2"; }
n=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
[ "$n" -ge 4 ] || verdict "SKIPPED: $n GPUs < 4" 1
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || verdict "SKIPPED: GPUs busy at start" 1
nvidia-smi topo -m > "$OUT/topo.txt" 2>&1
CUDA_VISIBLE_DEVICES=0,1,2,3 timeout --signal=TERM --kill-after=20s 900 "$IMAGE_PY" -I -B "$HERE/imerge_bench.py" "$OUT" --world 4 --iters 2000 \
  > "$OUT/bench.log" 2>&1; rc=$?
grep '^IMERGE ' "$OUT/bench.log" | while read -r l; do log "$l"; done
[ "$rc" = 0 ] && [ -s "$OUT/imerge.json" ] || verdict "FAIL: bench rc=$rc" 1
line=$("$IMAGE_PY" -I -B "$HERE/grade.py" "$OUT/imerge.json" 2>&1 | tee "$OUT/grade.txt" | tail -1)
case "$line" in VALID*) verdict "${line#VALID }" 0 ;; *) verdict "FAIL: $line" 1 ;; esac
