#!/usr/bin/env bash
# h200_tp4_timeline.sh OUT_DIR: host vs GPU timeline of real TP4 decode steps,
# per side in SIDES (default "off on"): off = stock, on = DSpark post-forward
# graph, prep = graph + next-step preparation (SUPERINFER_DSPARK_PREPARE_NEXT=1).
# Sides on and prep run AB_STEPS in-process A/B steps (KV-less) at server start.
# Same server command as h200_tp4_serve.sh under nsys (CUDA API + graph nodes),
# recording MAX_IT engine iterations (vLLM --profiler-config cuda) WARM seconds
# into an agentx conc1 run, pinned revision, the default (SM90) serving stack.
# Run inside the pinned vllm/vllm-openai container from an extracted
# `pack_overlay.sh <rev>` tarball, after run-ix.sh set up HF_HOME and AX.
# Per flag: OUT/<flag>/timeline.txt (step_timeline.py on device 0) and the
# sqlite export, and the graph's replay/prepared/fallback counts. About 15 min a
# side, less once the weights are in the page cache.
set -u
cd "$(dirname "$0")/../.." || exit 1
KIT=$PWD
OUT=${1:?usage: h200_tp4_timeline.sh OUT_DIR}
MAX_IT=${MAX_IT:-300} WARM=${WARM:-150} SIDES=${SIDES:-off on} AB_STEPS=${AB_STEPS:-0}
AX=${AX:-/workspace/ax}
MODEL=deepseek-ai/DeepSeek-V4.1-Flash
REVISION=314113f8a7dadb388215396ba5fbee2c610a04d6
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export HF_HOME=${HF_HOME:-/workspace/hf} TMPDIR=${TMPDIR:-/tmp}
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$KIT${PYTHONPATH:+:$PYTHONPATH}
export SUPERINFER_ATTN_BUILD=$OUT/attn-build TORCH_EXTENSIONS_DIR=$OUT/torch-ext
log() { echo "$(date +%T) $*"; }

bash superinfer/align/node_check.sh --overlay > "$OUT/0-overlay.log" 2>&1
grep -E '^ALIGN-NODE' "$OUT/0-overlay.log" || { tail -5 "$OUT/0-overlay.log"; exit 1; }
find_nsys() {
  local f
  for f in /opt/nvidia/nsight-systems*/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys \
    /usr/local/bin/nsys /usr/bin/nsys; do
    [ -x "$f" ] && { echo "$f"; return; }
  done
}
NSYS=$(find_nsys)
if [ -z "$NSYS" ]; then
  log "installing nsys"
  ( apt-get update -qq \
    && pkg=$(apt-cache search --names-only '^nsight-systems-20' | awk '{print $1}' \
      | sort -V | tail -1) \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      --no-install-recommends "$pkg" ) > "$OUT/nsys-install.log" 2>&1
  NSYS=$(find_nsys)
fi
[ -x "$NSYS" ] || { log "no nsys"; tail -5 "$OUT/nsys-install.log"; exit 1; }
log "nsys $("$NSYS" --version)"

run() {  # run NAME FLAG PREPARE
  local dir=$OUT/$1 spid apid
  mkdir -p "$dir"
  log "$1: serve under nsys (flag $2, prepare $3)"
  VLLM_DSPARK_POST_FORWARD_GRAPH=$2 SUPERINFER_DSPARK_PREPARE_NEXT=$3 \
    SUPERINFER_DSPARK_AB_STEPS=$(( $2 ? AB_STEPS : 0 )) "$NSYS" profile -o "$dir/trace" \
    --force-overwrite true -t cuda,nvtx --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    --trace-fork-before-exec=true --sample=none --cpuctxsw=none \
    vllm serve $MODEL --revision $REVISION --host 0.0.0.0 --port 8000 \
    --served-model-name $MODEL --tensor-parallel-size 4 --language-model-only \
    --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice --reasoning-parser deepseek_v41 \
    --engram-config '{"cpu_offload":true}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51,"enable_adaptive_verification":false}' \
    --max-model-len 1048576 --max-cudagraph-capture-size 64 \
    --max-num-batched-tokens 4096 --max-num-seqs 16 \
    --safetensors-load-strategy prefetch --disable-uvicorn-access-log \
    --profiler-config "{\"profiler\":\"cuda\",\"max_iterations\":$MAX_IT}" \
    > "$dir/serve.log" 2>&1 &
  spid=$!
  until curl -sf localhost:8000/health > /dev/null; do
    if ! kill -0 "$spid" 2>/dev/null; then
      log "$1: server died"; tail -30 "$dir/serve.log"; return 1
    fi
    sleep 10
  done
  "$AX/bin/agentx" profile --url http://localhost:8000 --model $MODEL \
    --tokenizer $MODEL --concurrency 1 --benchmark-duration 900 \
    --tokenizer-trust-remote-code --output-artifact-dir "$dir/aiperf_artifacts" \
    --public-dataset semianalysis_cc_traces_weka_062126 > "$dir/benchmark.log" 2>&1 &
  apid=$!
  sleep "$WARM"
  log "$1: start_profile ($MAX_IT iterations)"
  curl -s -X POST localhost:8000/start_profile -w ' http %{http_code}\n'
  sleep 30
  curl -s -X POST localhost:8000/stop_profile -w ' http %{http_code}\n'
  kill "$apid"
  wait "$apid"
  kill -INT "$spid"
  for _ in $(seq 120); do kill -0 "$spid" 2>/dev/null || break; sleep 5; done
  for _ in $(seq 60); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
    sleep 5
  done
  grep -aE 'Captured DSpark|DSpark A/B' "$dir/serve.log" | tail -5 | cut -c1-400
  # Last cumulative count line (rank 0, logged at most once a minute).
  grep -a 'DSpark post-forward graph:' "$dir/serve.log" | tail -1 \
    | sed -E 's/.*DSpark post-forward graph: /FALLBACKS: /' | cut -c1-600 \
    | awk '{ print; if ($2 > 0) printf "PREPARED: %d of %d replays (%.1f%%)\n", $4, $2, 100 * $4 / $2 }' \
    | tee "$dir/fallbacks.txt"
  "$NSYS" export --type sqlite --force-overwrite true -o "$dir/trace.sqlite" \
    "$dir/trace.nsys-rep" > /dev/null 2>&1 || { log "$1: no trace"; return 1; }
  python3 -I "$KIT/superinfer/spec_graph/step_timeline.py" "$dir/trace.sqlite" \
    > "$dir/timeline.txt" 2>&1
  head -40 "$dir/timeline.txt"
}

for side in $SIDES; do
  case $side in
    off) run off 0 0 ;;
    on) run on 1 0 ;;
    prep) run prep 1 1 ;;
    *) log "unknown side $side"; false ;;
  esac || exit 1
done
log "DONE"
