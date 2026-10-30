#!/usr/bin/env bash
# h200_prefill_ab.sh OUT_DIR: prefill A/B for the attention-flag TTFT regression on
# 4xH200. DeepSeek-V4.1-Flash, TP4, the pinned serve args (speculation included),
# a fixed 4096-token prompt, output length 1, prefix caching off.
# Run inside the pinned vllm/vllm-openai container from an extracted
# `pack_overlay.sh <rev>` tarball of main + #462, with the weights in HF_HOME.
#   0  node_check.sh --overlay, and the overlay must carry #462's flag
#   1  build the attention extension once (fails loud)
#   2  flags off: prefill_ab.py under nsys, timed iterations + one profiled
#   3  SUPERINFER_ATTN_LAYER=1 (6d's flags): same, and every rank must report
#      layer-kernel attention layers or the side fails
#   4  SUPERINFER_ATTN_BACK_HALF=1 only, if >= 12 min of BUDGET remain
#   5  prefill_kernels.py: kernel-level deltas off vs each flagged side
set -u
cd "$(dirname "$0")/../.." || exit 1
KIT=$PWD
OUT=${1:?usage: h200_prefill_ab.sh OUT_DIR}
BUDGET=${BUDGET:-2400}
DEADLINE=$(( $(date +%s) + BUDGET ))
SP=${SITE_PACKAGES:-/usr/local/lib/python3.12/dist-packages}
mkdir -p "$OUT"
export HF_HOME=${HF_HOME:-/workspace/hf} TMPDIR=${TMPDIR:-/tmp} HF_HUB_OFFLINE=1
export PYTHONSAFEPATH=1 PYTHONUNBUFFERED=1 VLLM_ALLOW_INSECURE_SERIALIZATION=1
export SUPERINFER_ATTN_BUILD=$OUT/attn-build
export SUPERINFER_MOE_GEMM=0 SUPERINFER_MHC_SM90=0  # on by default on SM90; attention only here
ARGS=(--model deepseek-ai/DeepSeek-V4.1-Flash
  --revision 314113f8a7dadb388215396ba5fbee2c610a04d6
  --tensor-parallel-size 4 --language-model-only --tokenizer-mode deepseek_v41
  --engram-config '{"cpu_offload":true}'
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51,"enable_adaptive_verification":false}'
  --max-model-len 1048576 --max-cudagraph-capture-size 64
  --max-num-batched-tokens 4096 --max-num-seqs 16
  --safetensors-load-strategy prefetch
  --input-len 4096 --output-len 1 --num-iters-warmup 3 --num-iters 10
  --profile --profiler-config '{"profiler":"cuda"}')
# Dry runs only: other engine args (one per line) and relaxed expectations.
[ -n "${ARGS_FILE:-}" ] && mapfile -t ARGS < "$ARGS_FILE"
EXPECT_LAYER=${EXPECT_LAYER:-layer} EXPECT_BACK_HALF=${EXPECT_BACK_HALF:-back_half}
log() { echo "$(date +%T) $*"; }
left() { echo $(( DEADLINE - $(date +%s) )); }

find_nsys() {
  local f
  for f in /opt/nvidia/nsight-systems*/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys \
    /usr/local/bin/nsys /usr/bin/nsys; do
    [ -x "$f" ] && { echo "$f"; return; }
  done
}

gpu_free() {
  for _ in $(seq 60); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return
    sleep 5
  done
}

run_side() {  # run_side NAME EXPECT [ENV=VAL...]
  local name=$1 expect=$2 dir=$OUT/$1 rc
  shift 2
  mkdir -p "$dir"
  log "$name: prefill_ab (expect $expect, $(( $(left) / 60 )) min left) $*"
  env "$@" PYTHONPATH="$KIT" timeout --kill-after=30 "$(left)" \
    "$NSYS" profile -o "$dir/trace" --force-overwrite true -t cuda,nvtx \
    --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --trace-fork-before-exec=true --sample=none --cpuctxsw=none \
    python3 "$KIT/superinfer/bench/prefill_ab.py" "${ARGS[@]}" --expect "$expect" \
    --output-json "$dir/latency.json" > "$dir/run.log" 2>&1
  rc=$?
  grep -aE '^(FLAGS|LATENCY|PROFILED)|FLAGS-FAIL|Error' "$dir/run.log" | cut -c1-400
  gpu_free
  if [ $rc -ne 0 ] || ! grep -q '^PROFILED' "$dir/run.log"; then
    log "$name FAILED rc=$rc"; return 1
  fi
  "$NSYS" export --type sqlite --force-overwrite true -o "$dir/trace.sqlite" \
    "$dir/trace.nsys-rep" > /dev/null 2>&1 || { log "$name: no trace"; return 1; }
}

log "== 0 node_check --overlay"
bash superinfer/align/node_check.sh --overlay > "$OUT/0-overlay.log" 2>&1
grep -E '^ALIGN-NODE' "$OUT/0-overlay.log" | grep -q PASS \
  || { tail -5 "$OUT/0-overlay.log"; log "ALIGN FAIL"; exit 1; }
grep -q 'SUPERINFER_ATTN_LAYER' "$SP/vllm/models/deepseek_v41/nvidia/flashmla.py" \
  || { log "overlay lacks #462 (SUPERINFER_ATTN_LAYER)"; exit 1; }
NSYS=${NSYS:-$(find_nsys)}
if [ -z "$NSYS" ]; then
  log "installing nsys"
  ( apt-get update -qq \
    && pkg=$(apt-cache search --names-only '^nsight-systems-20' | awk '{print $1}' \
      | sort -V | tail -1) \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      --no-install-recommends "$pkg" ) > "$OUT/nsys-install.log" 2>&1
  NSYS=$(find_nsys)
fi
[ -x "$NSYS" ] || { log "no nsys"; exit 1; }
log "nsys $("$NSYS" --version)"

log "== 1 attention extension build"
PYTHONPATH=$KIT python3 -c \
  "from superinfer.kernels.attn_layer import back_half; back_half._ext(); print('ATTN-BUILD OK')" \
  > "$OUT/1-build.log" 2>&1
grep -q 'ATTN-BUILD OK' "$OUT/1-build.log" || { tail -20 "$OUT/1-build.log"; exit 1; }

run_side off off SUPERINFER_ATTN_LAYER=0 SUPERINFER_SHARE_MLA_PLAN=0 || exit 1
run_side layer "$EXPECT_LAYER" SUPERINFER_ATTN_LAYER=1 SUPERINFER_SHARE_MLA_PLAN=1 || exit 1
sides=(layer)
if [ "$(left)" -ge 720 ]; then
  run_side back_half "$EXPECT_BACK_HALF" SUPERINFER_ATTN_BACK_HALF=1 SUPERINFER_ATTN_LAYER=0 \
    SUPERINFER_SHARE_MLA_PLAN=1 \
    && sides+=(back_half)
else
  log "back_half side SKIPPED: $(( $(left) / 60 )) min left"
fi
for s in "${sides[@]}"; do
  python3 -I "$KIT/superinfer/bench/prefill_kernels.py" "$OUT/off/trace.sqlite" \
    "$OUT/$s/trace.sqlite" > "$OUT/kernels-off-vs-$s.txt" 2>&1
  python3 -I - "$OUT/off/latency.json" "$OUT/$s/latency.json" "$s" <<'EOF'
import json, sys
off, on = (json.load(open(p))["p50_ms"] for p in sys.argv[1:3])
print(f"RESULT {sys.argv[3]}: prefill latency p50 off {off:.2f} ms, on {on:.2f} ms, "
      f"on-off {on - off:+.2f} ms ({(on - off) / off * 100:+.2f}%)")
EOF
  head -12 "$OUT/kernels-off-vs-$s.txt"
  grep 'decode-attention launches' "$OUT/kernels-off-vs-$s.txt"
done
log "DONE"
