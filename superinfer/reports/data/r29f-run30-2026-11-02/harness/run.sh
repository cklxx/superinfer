#!/usr/bin/env bash
# r29f: falsifiers for run 29a's moe-ring results, one GPU, <= 5 min (si-gemm, 2026-11-02).
#   (a) flush_ab.py: D=22 graph with the read flush off / on / on+sync, plus profiled
#       per-layer period -> explains (or not) the D-sweep control miss (78.36 vs 72.6).
#   (b) w13_stamps.py: w13_ring warp stamps at D=1/2/4 (+6, 22) -> splits the 21.53 us
#       fixed cost into launch wave / prologue / streaming / tail / edge.
# Usage, from this directory:  bash run.sh --dry-run   (CPU only, no GPU touched)
#                              bash run.sh             (GPU R29F_GPU, default 0)
# Env: R29F_PY (python, default python3), R29F_OUT (default /workspace/out/r29f),
# R29F_WORK (default /workspace/r29f-work), R29F_VLLM / R29F_VLLM_DIST (image vllm/ and
# dist-info to copy; default /workspace/vllm-orig + /workspace/vllm-dist-orig, else the
# python's own site-packages). The overlay lands only in a private copy under R29F_WORK.
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd)
PY=${R29F_PY:-python3}
DRY=0; [ "${1:-}" = --dry-run ] && DRY=1
OUT=${R29F_OUT:-/workspace/out/r29f} W=${R29F_WORK:-/workspace/r29f-work}
[ "$DRY" = 1 ] && OUT=${R29F_OUT:-$H/dry-out}
mkdir -p "$OUT" || exit 2
log() { echo "$(date +%T) $*" | tee -a "$OUT/run.log"; }
(cd "$H" && sha256sum --quiet -c SHA256SUMS) || { log "R29F REFUSE: bundle checksum"; exit 2; }

if [ "$DRY" = 1 ]; then
  bash -n "$H/run.sh" || { log "R29F DRY FAIL: run.sh syntax"; exit 1; }
  tar -tzf "$H/default-stack.tgz" ./superinfer/align/node_check.sh \
    ./superinfer/kernels/moe_gemm/moe_gemm.py ./superinfer/kernels/moe_gemm/stream.cu \
    ./superinfer/bench/moe_gemm_bench.py ./superinfer/bench/dense_gemm_bench.py > /dev/null ||
    { log "R29F DRY FAIL: pack lacks a needed file"; exit 1; }
  "$PY" "$H/flush_ab.py" --dry-run > "$OUT/flush_ab.dry.log" 2>&1 &&
    "$PY" "$H/w13_stamps.py" --dry-run > "$OUT/w13_stamps.dry.log" 2>&1 ||
    { log "R29F DRY FAIL: see $OUT/*.dry.log"; exit 1; }
  log "R29F DRY PASS: $(grep -h '^DRY' "$OUT"/*.dry.log | tr '\n' ';')"
  exit 0
fi

GPU=${R29F_GPU:-0}
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$GPU") || { log "R29F REFUSE: no GPU $GPU"; exit 2; }
busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$UUID")
[ "$busy" = 0 ] || [ "${R29F_ALLOW_BUSY:-0}" = 1 ] ||  # override: local plumbing test only
  { log "R29F REFUSE: $busy compute process(es) on GPU $GPU"; exit 2; }
[ ! -e "$W" ] || { log "R29F REFUSE: $W exists"; exit 2; }
SRC=${R29F_VLLM:-/workspace/vllm-orig} SRCD=${R29F_VLLM_DIST:-/workspace/vllm-dist-orig}
if [ ! -d "$SRC" ]; then
  SRC=$("$PY" -c 'import os, vllm; print(os.path.dirname(vllm.__file__))') || exit 2
  SRCD=$(ls -d "$(dirname "$SRC")"/vllm-*.dist-info | head -1)
fi
SP=$W/sp D=$W/pack
mkdir -p "$SP" "$D" "$W/tmp" && cp -a "$SRC" "$SP/vllm" && cp -a "$SRCD" "$SP/$(basename "$SRCD")" ||
  { log "R29F REFUSE: private copy of $SRC failed"; exit 2; }
tar -xzf "$H/default-stack.tgz" -C "$D" || exit 1
SID=$(ps -o sid= -p $$ | tr -d ' ')
gpu_clean() {  # only this session's compute processes on this GPU
  local p u
  nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | while IFS=', ' read -r p u; do
    [ "$u" = "$UUID" ] && [ "$(ps -o sid= -p "$p" 2>/dev/null | tr -d ' ')" = "$SID" ] && kill -9 "$p"
  done
}
trap gpu_clean EXIT
export CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID TMPDIR=$W/tmp MAX_JOBS=${MAX_JOBS:-8} \
  TORCH_EXTENSIONS_DIR=$W/ext SI_MOE_GEMM_DIR=$D/superinfer/kernels/moe_gemm \
  PYTHONPATH=$SP:$D:$D/superinfer/kernels/moe_gemm:$D/superinfer/bench${R29F_PYTHONPATH:+:$R29F_PYTHONPATH}
log "R29F START gpu=$GPU uuid=$UUID"
(cd "$D" && SITE_PACKAGES=$SP bash superinfer/align/node_check.sh --overlay) > "$OUT/node_check.log" 2>&1
grep -q '^ALIGN-NODE PASS' "$OUT/node_check.log" || {
  log "R29F ALIGN FAIL: checked private tree $SP copied from vllm=$SRC dist-info=$SRCD against the bundled image baseline; see $OUT/node_check.log"
  log "R29F ALIGN HINT: if image files differ before overlay, the source may have been reinstalled/modified by an earlier batch (fallback uses the interpreter's installed vllm). Run first on a pristine image or provide pristine R29F_VLLM and R29F_VLLM_DIST copies."
  exit 1
}
"$PY" -c 'import sys, vllm; print(vllm.__file__); assert vllm.__file__.startswith(sys.argv[1] + "/vllm/")
from superinfer.kernels.moe_gemm import dock; print(dock.__file__)
assert dock.__file__.startswith(sys.argv[2] + "/superinfer/kernels/moe_gemm/"), dock.__file__' \
  "$SP" "$D" > "$OUT/import.log" 2>&1 || { log "R29F REFUSE: vllm/superinfer not from $SP/$D"; exit 2; }
build='import moe_gemm; moe_gemm.load_stream_extension()'
(cd "$W" && SI_MOE_DIAG=SI_STAMPS timeout 300 "$PY" -c "$build" > "$OUT/build_stamps.log" 2>&1) &
bpid=$!
(cd "$W" && timeout 300 "$PY" -c "$build") > "$OUT/build.log" 2>&1
log "R29F build rc=$?"
(cd "$W" && timeout 240 "$PY" "$H/flush_ab.py" --out "$OUT/flush_ab.json") > "$OUT/flush_ab.log" 2>&1
rc_a=$?
log "R29F flush_ab rc=$rc_a: $(grep -aE '^(MEASURED|R29F)' "$OUT/flush_ab.log" | tr '\n' ';' | cut -c1-900)"
wait "$bpid"; log "R29F build_stamps rc=$?"
(cd "$W" && SI_MOE_DIAG=SI_STAMPS timeout 120 "$PY" "$H/w13_stamps.py" --out "$OUT/w13_stamps.json") \
  > "$OUT/w13_stamps.log" 2>&1
rc_b=$?
log "R29F w13_stamps rc=$rc_b: $(grep -aE '^(MEASURED|R29F)' "$OUT/w13_stamps.log" | tr '\n' ';' | cut -c1-900)"
gpu_clean
log "R29F DONE flush_ab=rc$rc_a w13_stamps=rc$rc_b: pull $OUT"
(cd "$OUT" && find . -type f ! -name PULL_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > PULL_SHA256SUMS) || exit 1
[ "$rc_a" = 0 ] && [ "$rc_b" = 0 ]
