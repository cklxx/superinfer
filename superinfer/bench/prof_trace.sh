#!/usr/bin/env bash
# prof_trace.sh TAG: one nsys capture of the pinned server on the default stack (no SUPERINFER_*
# or VLLM_DSPARK_* set), agentx cc-traces at concurrency 1, DSpark k=5, synthetic AL 3.51 - the
# run 15 prof-flag2.sh server and load. TRACE=graph runs graph_steps.py; TRACE=node runs
# step_breakdown.py, moe_timeline.py and dock_calls.py. Needs: the overlay installed
# (node_check --overlay), weights in /workspace/hf, nsys, /workspace/ax.
# Env: ROOT (unpacked pack), TOOLS (this dir), OUT (text outputs), TRACE, WARM, WINDOW, MAX_IT.
set -u
TAG=${1:?usage: prof_trace.sh TAG}
ROOT=${ROOT:?} TOOLS=${TOOLS:?} OUT=${OUT:?} TRACE=${TRACE:?graph or node}
WARM=${WARM:-120} WINDOW=${WINDOW:-40} MAX_IT=${MAX_IT:-300}
PY=${PROF_PY:-$ROOT/.venv/bin/python}
[ -x "$PY" ] || { echo 'FAIL: set PROF_PY to a uv-created venv interpreter'; exit 1; }
log() { echo "$(date +%T) [$TAG] $*"; }
if env | grep -qE '^(SUPERINFER_|VLLM_DSPARK_)'; then
  log "FAIL: not the default stack: $(env | grep -E '^(SUPERINFER_|VLLM_DSPARK_)' | tr '\n' ' ')"; exit 1
fi
export HF_HOME=/workspace/hf TMPDIR=/workspace/tmp PYTHONPATH=$ROOT SUPERINFER_ATTN_BUILD=/workspace/attn-build-$TAG
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
# shellcheck disable=SC2012
NSYS=$(ls /opt/nvidia/nsight-systems*/bin/nsys /usr/local/bin/nsys /usr/bin/nsys 2>/dev/null | head -1)
[ -x "$NSYS" ] || { log "FAIL: no nsys"; exit 1; }
[ -x /workspace/ax/bin/agentx ] || { log "FAIL: no client venv"; exit 1; }
P=/workspace/prof-$TAG; mkdir -p "$P" "$OUT" /workspace/tmp; cd /workspace || exit 1
MODEL=deepseek-ai/DeepSeek-V4.1-Flash
"$NSYS" profile -o "$P/$TAG" --force-overwrite true -t cuda,nvtx --cuda-graph-trace="$TRACE" \
  --capture-range=cudaProfilerApi --capture-range-end=stop --trace-fork-before-exec=true --sample=none --cpuctxsw=none \
  vllm serve $MODEL --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 --host 0.0.0.0 --port 8000 \
  --served-model-name $MODEL --tensor-parallel-size 4 --language-model-only \
  --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 --engram-config '{"cpu_offload":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51,"enable_adaptive_verification":false}' \
  --max-model-len 1048576 --max-cudagraph-capture-size 64 --max-num-batched-tokens 4096 --max-num-seqs 16 \
  --safetensors-load-strategy prefetch --disable-uvicorn-access-log \
  --profiler-config "{\"profiler\":\"cuda\",\"max_iterations\":$MAX_IT}" > "$OUT/serve-$TAG.log" 2>&1 &
spid=$!
until curl -sf localhost:8000/health > /dev/null; do
  kill -0 $spid 2>/dev/null || { log "FAIL: server died"; tail -20 "$OUT/serve-$TAG.log"; exit 1; }
  sleep 10
done
log "server ready"
/workspace/ax/bin/agentx profile --url http://localhost:8000 --model $MODEL --tokenizer $MODEL --concurrency 1 \
  --benchmark-duration $((WARM + WINDOW + 60)) --tokenizer-trust-remote-code --server-metrics http://localhost:8000/metrics \
  --output-artifact-dir "$P/aiperf_artifacts" --public-dataset semianalysis_cc_traces_weka_062126 \
  --unsafe-override > "$OUT/agentx-$TAG.log" 2>&1 &
apid=$!
sleep "$WARM"
log "start_profile $(curl -s -X POST localhost:8000/start_profile -w 'http %{http_code}')"
sleep "$WINDOW"
log "stop_profile $(curl -s -X POST localhost:8000/stop_profile -w 'http %{http_code}')"
kill $apid 2>/dev/null; wait $apid 2>/dev/null
grep -aE 'SpecDecoding metrics' "$OUT/serve-$TAG.log" | tail -3 > "$OUT/spec-$TAG.txt"
kill -INT $spid 2>/dev/null; for _ in $(seq 120); do kill -0 $spid 2>/dev/null || break; sleep 5; done
# shellcheck disable=SC2012
rep=$(ls "$P"/*.nsys-rep 2>/dev/null | head -1)
[ -n "$rep" ] || { log "FAIL: no nsys report"; exit 1; }
"$NSYS" export --type sqlite --force-overwrite true -o "$P/$TAG.sqlite" "$rep" > "$OUT/export-$TAG.log" 2>&1 || exit 1
if ! { gzip -1 -c "$P/$TAG.sqlite" > "$OUT/$TAG.sqlite.gz.part" && \
  gzip -t "$OUT/$TAG.sqlite.gz.part" && \
  mv "$OUT/$TAG.sqlite.gz.part" "$OUT/$TAG.sqlite.gz"; }; then
  log 'FAIL: retaining SQLite'; exit 1
fi
sha256sum "$OUT/$TAG.sqlite.gz" > "$OUT/$TAG.sqlite.gz.sha256" || exit 1
log "SQLITE-RETAINED $OUT/$TAG.sqlite.gz"
sha256sum "$ROOT/superinfer/bench/step_breakdown.py" "$TOOLS/graph_steps.py" \
  "$TOOLS/moe_timeline.py" "$TOOLS/dock_calls.py" > "$OUT/parsers-$TAG.sha256" || exit 1
log 'Legacy moe_timeline/dock_calls summaries are provisional; use process-qualified step CSVs and retained SQLite.'
m() { grep -ac "$1" "$OUT/serve-$TAG.log"; }
marks="mhc_all_reduce=$(m 'Lamport all-reduce fused with mHC') mhc_in_attention=$(m 'layer launch computes the mHC coefficients') draft_prep=$(m 'Enabled DSpark post-forward graph')"
log "markers: $marks"
if [ "$TRACE" = graph ]; then
  "$PY" -I "$TOOLS/graph_steps.py" "$P/$TAG.sqlite" 0 > "$OUT/graph_steps.txt" 2>&1
  tail -1 "$OUT/graph_steps.txt"
  grep -q '^verify graph' "$OUT/graph_steps.txt" || { log "FAIL: graph_steps.py found no verify graph"; exit 1; }
else
  "$PY" -I "$ROOT/superinfer/bench/step_breakdown.py" "$P/$TAG.sqlite" --steps-csv "$OUT/steps-$TAG.csv" --launches-csv "$OUT/launches-$TAG.csv" > "$OUT/step_breakdown_node.txt" 2>&1
  "$PY" -I "$TOOLS/moe_timeline.py" "$P/$TAG.sqlite" 0 > "$OUT/moe_timeline.txt" 2>&1
  "$PY" -I "$TOOLS/dock_calls.py" "$P/$TAG.sqlite" 0 > "$OUT/dock_calls.txt" 2>&1
  tail -1 "$OUT/step_breakdown_node.txt"
  grep -q 'STEP-BREAKDOWN DONE' "$OUT/step_breakdown_node.txt" || { log "FAIL: step_breakdown.py"; exit 1; }
  grep -q 'WARNING: probe on' "$OUT/step_breakdown_node.txt" && { log "FAIL: D_LOG probe kernels in the capture"; exit 1; }
fi
for k in mhc_all_reduce mhc_in_attention draft_prep; do
  [[ " $marks " = *" $k=0 "* ]] && { log "FAIL: $k marker missing, not the default stack"; exit 1; }
done
log "PROF-TRACE PASS"
