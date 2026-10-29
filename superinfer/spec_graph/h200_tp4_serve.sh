#!/usr/bin/env bash
# h200_tp4_serve.sh OUT_DIR [DURATION]: end-to-end b1 throughput of the DSpark
# post-forward graph on 4xH200: DeepSeek-V4.1-Flash TP4 with the pinned run-ix
# serve command, agentx conc1 on cc-traces-weka-062126. Run inside the pinned
# vllm/vllm-openai container from an extracted `pack_overlay.sh <rev>` tarball,
# after run-ix.sh set up the weights (HF_HOME) and the agentx venv (AX).
#   0  node_check.sh --overlay
#   1  flag on: serve, agentx DURATION s, per-user tok/s p50. The first AB_STEPS
#      replays on every rank are checked by the in-process A/B (draft KV only).
#   2  flag off: same (SKIP_OFF=1 skips it)
# RESULT is printed only if every rank captured, every rank passed the A/B and
# the graph replayed; otherwise RESULT-INVALID.
set -u
cd "$(dirname "$0")/../.." || exit 1
OUT=${1:?usage: h200_tp4_serve.sh OUT_DIR [DURATION]}
DUR=${2:-900}
AB_STEPS=${AB_STEPS:-8}
AX=${AX:-/workspace/ax}
MODEL=deepseek-ai/DeepSeek-V4.1-Flash
mkdir -p "$OUT"
export HF_HOME=${HF_HOME:-/workspace/hf} TMPDIR=${TMPDIR:-/tmp}
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
log() { echo "$(date +%T) $*"; }

run() {  # run NAME FLAG AB_STEPS
  local name=$1 dir=$OUT/$1 spid rc
  mkdir -p "$dir"
  log "$name: serve (flag $2, A/B steps $3)"
  VLLM_DSPARK_POST_FORWARD_GRAPH=$2 SUPERINFER_DSPARK_AB_STEPS=$3 \
    vllm serve $MODEL --host 0.0.0.0 --port 8000 \
    --served-model-name $MODEL --tensor-parallel-size 4 --language-model-only \
    --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice --reasoning-parser deepseek_v41 \
    --engram-config '{"cpu_offload":true}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51,"enable_adaptive_verification":false}' \
    --max-model-len 1048576 --max-cudagraph-capture-size 64 \
    --max-num-batched-tokens 4096 --max-num-seqs 16 \
    --safetensors-load-strategy prefetch --disable-uvicorn-access-log \
    > "$dir/serve.log" 2>&1 &
  spid=$!
  until curl -sf localhost:8000/health > /dev/null; do
    if ! kill -0 "$spid" 2>/dev/null; then
      log "$name: server died"; tail -30 "$dir/serve.log"; return 1
    fi
    sleep 10
  done
  log "$name: agentx conc1 ${DUR}s"
  "$AX/bin/agentx" profile --url http://localhost:8000 --model $MODEL \
    --tokenizer $MODEL --concurrency 1 --benchmark-duration "$DUR" \
    --tokenizer-trust-remote-code --server-metrics http://localhost:8000/metrics \
    --output-artifact-dir "$dir/aiperf_artifacts" \
    --public-dataset semianalysis_cc_traces_weka_062126 > "$dir/benchmark.log" 2>&1
  rc=$?
  kill "$spid"
  wait "$spid"
  for _ in $(seq 60); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
    sleep 5
  done
  log "$name: agentx rc=$rc"
  grep -aE 'SpecDecoding metrics' "$dir/serve.log" | tail -1 | grep -oE 'Mean acceptance length: [0-9.]+'
  grep -aE 'DSpark post-forward graph (disabled|:)|Captured DSpark|DSpark A/B' \
    "$dir/serve.log" | tail -8 | cut -c1-400
  python3 -I - "$dir" "$name" <<'EOF'
import json, sys
d, name = sys.argv[1:]
m = json.load(open(f"{d}/aiperf_artifacts/profile_export_aiperf.json"))
t = m["output_token_throughput_per_user"]
print(f"TPUT {name}: per-user tok/s p50 {t['p50']:.1f} avg {t['avg']:.1f} "
      f"n {t['count']}, ITL p50 {m['inter_token_latency']['p50']:.3f} ms")
json.dump(t, open(f"{d}/tput.json", "w"))
EOF
  return $rc
}

log "== 0-overlay"
bash superinfer/align/node_check.sh --overlay > "$OUT/0-overlay.log" 2>&1
grep -E '^ALIGN-NODE' "$OUT/0-overlay.log" || { tail -5 "$OUT/0-overlay.log"; exit 1; }
run 1-on 1 "$AB_STEPS" || exit 1
on=$OUT/1-on/serve.log
captured=$(grep -ac 'Captured DSpark post-forward graph' "$on")
passed=$(grep -ac 'DSpark A/B PASS' "$on")
failed=$(grep -ac 'DSpark A/B FAIL' "$on")
replays=$(grep -aoE 'graph: [0-9]+ replays' "$on" | tail -1 | grep -oE '[0-9]+')
echo "STATE: captured ranks $captured/4, A/B PASS ranks $passed/4, FAIL $failed," \
  "rank-0 replays ${replays:-0}"
if [ "${SKIP_OFF:-0}" != 1 ]; then
  run 2-off 0 0 || exit 1
fi
if [ "$captured" -eq 4 ] && [ "$passed" -eq 4 ] && [ "$failed" -eq 0 ] \
  && [ "${replays:-0}" -gt 0 ]; then
  python3 -I - "$OUT" <<'EOF'
import json, os, sys
out = sys.argv[1]
on = json.load(open(f"{out}/1-on/tput.json"))["p50"]
if os.path.exists(f"{out}/2-off/tput.json"):
    off = json.load(open(f"{out}/2-off/tput.json"))["p50"]
    print(f"RESULT: per-user tok/s p50 on {on:.1f}, off {off:.1f}, "
          f"on-off {on - off:+.1f} ({(on - off) / off * 100:+.2f}%)")
else:
    print(f"RESULT: per-user tok/s p50 on {on:.1f} (no off run)")
EOF
else
  echo "RESULT-INVALID: the flag-on run did not capture, replay and pass the A/B" \
    "on every rank"
  exit 2
fi
