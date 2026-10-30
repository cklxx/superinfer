#!/usr/bin/env bash
# h200_rejection_ab.sh OUT_DIR: decode-step timeline of the serving stack on
# 4xH200 TP4, synthetic (AL 3.51) vs standard (real) rejection: whether real
# rejection costs GPU time per step. Same server and load as
# h200_tp4_timeline.sh (nsys over MAX_IT engine iterations WARM s into an
# agentx conc1 run), pinned revision, no SUPERINFER_* flag set, i.e. the
# default serving stack on SM90. Per side OUT/<side>/: timeline.txt
# (step_timeline.py --graph-kernels, device 0), al.txt (spec-decode counters
# over the profiled window) and the sqlite export. Run inside the pinned image
# from an extracted `pack_overlay.sh <rev>` tarball, after run-ix.sh set up
# HF_HOME and AX. About 30 min. Env: SIDES (default "synthetic standard").
set -u
cd "$(dirname "$0")/../.." || exit 1
KIT=$PWD
OUT=${1:?usage: h200_rejection_ab.sh OUT_DIR}
MAX_IT=${MAX_IT:-300} WARM=${WARM:-150} SIDES=${SIDES:-synthetic standard}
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
env | grep -E '^SUPERINFER_' | grep -vE '^SUPERINFER_ATTN_BUILD=' \
  && { log "unset the SUPERINFER_* flags above: both sides run the default stack"; exit 1; }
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

run() {  # run SIDE
  local dir=$OUT/$1 spid apid spec
  mkdir -p "$dir"
  spec='"rejection_sample_method":"standard"'
  [ "$1" = synthetic ] \
    && spec='"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51'
  log "$1: serve under nsys"
  "$NSYS" profile -o "$dir/trace" \
    --force-overwrite true -t cuda,nvtx --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    --trace-fork-before-exec=true --sample=none --cpuctxsw=none \
    vllm serve $MODEL --revision $REVISION --host 0.0.0.0 --port 8000 \
    --served-model-name $MODEL --tensor-parallel-size 4 --language-model-only \
    --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice --reasoning-parser deepseek_v41 \
    --engram-config '{"cpu_offload":true}' \
    --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"draft_sample_method\":\"probabilistic\",$spec,\"enable_adaptive_verification\":false}" \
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
  curl -s localhost:8000/metrics > "$dir/metrics-a.txt"
  log "$1: start_profile ($MAX_IT iterations)"
  curl -s -X POST localhost:8000/start_profile -w ' http %{http_code}\n'
  sleep 30
  curl -s -X POST localhost:8000/stop_profile -w ' http %{http_code}\n'
  curl -s localhost:8000/metrics > "$dir/metrics-b.txt"
  kill "$apid"
  wait "$apid"
  kill -INT "$spid"
  for _ in $(seq 120); do kill -0 "$spid" 2>/dev/null || break; sleep 5; done
  for _ in $(seq 60); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
    sleep 5
  done
  grep -aoE 'SUPERINFER_[A-Z0-9_]+ [^,]{0,60}' "$dir/serve.log" | sort | uniq -c | head -12
  python3 -I - "$dir" "$1" <<'EOF' | tee "$dir/al.txt"
import re, sys
d, side = sys.argv[1:]
pat = re.compile(r"^vllm:spec_decode_num_(drafts|accepted_tokens)(?:_total)?(?:\{[^}]*\})? (\S+)$")
def read(name):
    out = {}
    for line in open(f"{d}/{name}"):
        if m := pat.match(line.strip()):
            out[m[1]] = out.get(m[1], 0.0) + float(m[2])
    return out
a, b = read("metrics-a.txt"), read("metrics-b.txt")
drafts = b.get("drafts", 0) - a.get("drafts", 0)
acc = b.get("accepted_tokens", 0) - a.get("accepted_tokens", 0)
al = 1 + acc / drafts if drafts else float("nan")
print(f"AL {side}: {al:.3f} over {drafts:.0f} drafts in the profiled window")
EOF
  "$NSYS" export --type sqlite --force-overwrite true -o "$dir/trace.sqlite" \
    "$dir/trace.nsys-rep" > /dev/null 2>&1 || { log "$1: no trace"; return 1; }
  python3 -I "$KIT/superinfer/spec_graph/step_timeline.py" "$dir/trace.sqlite" \
    --graph-kernels > "$dir/timeline.txt" 2>&1
  head -40 "$dir/timeline.txt"
}

for side in $SIDES; do
  run "$side" || exit 1
done
log "DONE"
