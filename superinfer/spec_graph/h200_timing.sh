#!/usr/bin/env bash
# h200_timing.sh OUT_DIR: 1xH200 timing of the DSpark post-forward graph on the
# reduced dummy DSv4.1 (same fixture as h200_dummy.sh). Run inside the pinned
# vllm/vllm-openai container from an extracted `pack_overlay.sh <rev>` tarball.
#   0  node_check.sh --overlay
#   1  flag off: TIMING (wall per decode step)
#   2  flag on:  TIMING, then REGION (CUDA events + host clock, stock vs graph on
#      identical inputs inside the A/B) and CAPTURE-PASS
# NSYS=1 also records both timed sections with nsys (cudaProfilerApi range).
set -u
cd "$(dirname "$0")/../.." || exit 1
OUT=${1:?usage: h200_timing.sh OUT_DIR}
mkdir -p "$OUT"
BUDGET=${BUDGET:-900}
DEADLINE=$(( $(date +%s) + BUDGET ))
BENCH=superinfer/bench/spec_graph_v41.py
ARGS=(--config superinfer/spec_graph/v41_dummy --timing-tokens 256 --timing-repeats 3)
export TMPDIR=${TMPDIR:-/tmp} PYTHONSAFEPATH=1 VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_GPU_SYNC_CHECK=error VLLM_ALLOW_INSECURE_SERIALIZATION=1 HF_HUB_OFFLINE=1

step() {  # step NAME CMD...
  local name=$1 left=$(( DEADLINE - $(date +%s) ))
  shift
  if [ "$left" -le 60 ]; then
    echo "CHECKPOINT: ${BUDGET}s budget reached before $name"; exit 3
  fi
  echo "== $name ($left s left)"
  timeout --kill-after=30 "$left" "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  grep -hE '^(ALIGN-NODE|SCALES|TIMING|REGION|CAPTURE|IDS|BASELINE)|Error' \
    "$OUT/$name.log" | cut -c1-400
  echo "== $name rc=$rc"
  return $rc
}

nsys_prefix() {  # nsys_prefix NAME: optional nsys wrapper for the timed range
  if [ "${NSYS:-0}" = 1 ]; then
    echo nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi \
      --capture-range-end=stop -f true -o "$OUT/$1"
  fi
}

step 0-overlay bash superinfer/align/node_check.sh --overlay || exit 1
# shellcheck disable=SC2046
VLLM_DSPARK_POST_FORWARD_GRAPH=0 step 1-off $(nsys_prefix off) python3 -I $BENCH \
  "${ARGS[@]}" --output "$OUT/off.json" || exit 1
# shellcheck disable=SC2046
VLLM_DSPARK_POST_FORWARD_GRAPH=1 step 2-on $(nsys_prefix on) python3 -I $BENCH \
  "${ARGS[@]}" --ab-steps 4 --output "$OUT/on.json" --compare "$OUT/off.json" \
  || exit 1
python3 -I - "$OUT/off.json" "$OUT/on.json" <<'EOF'
import json, sys
off, on = (json.load(open(p))["timing"]["median_step_ms"] for p in sys.argv[1:])
print(f"STEP-DELTA: off {off:.3f} ms, on {on:.3f} ms, on-off {on - off:+.3f} ms "
      f"({(on - off) / off * 100:+.2f}%), dummy model, wall clock")
EOF
echo "DONE"
