#!/usr/bin/env bash
# h200_real_al.sh OUT_DIR: real speculative acceptance of the serving stack on
# 4xH200 TP4, DeepSeek-V4.1-Flash, b1 DSpark k5. Same serve command and agentx
# cc-traces conc1 load as the pinned e2e, but rejection_sample_method standard
# (real rejection) instead of synthetic AL 3.51. Run inside the pinned image
# from an extracted `pack_overlay.sh <rev>` tarball, after run-ix.sh set up the
# weights (HF_HOME) and the agentx venv (AX).
# Per side, one server: A probabilistic drafts, B the same with adaptive
# verification, G greedy (argmax) drafts.
#   L1  (L1=1) agentx cc-traces DUR s: REAL-AL from /metrics around the run,
#       per-user tok/s p50/avg and ITL p50 (profile_export_aiperf.json)
#   L2  (L2=1) real_al_client.py on the coding-agent sessions, temperature as
#       the server default (3 seeds) and 0; skipped when under 8 min remain
# Env: STACK (extra serving env; default none, i.e. the SM90 default stack),
# SIDES (default "A B"), DUR (900), L1 (1), L2 (1), BUDGET_MIN (60).
set -u
cd "$(dirname "$0")/../.." || exit 1
KIT=$PWD
OUT=${1:?usage: h200_real_al.sh OUT_DIR}
DUR=${DUR:-900} L1=${L1:-1} L2=${L2:-1} SIDES=${SIDES:-A B}
STACK=${STACK:-}
DEADLINE=$(( $(date +%s) + ${BUDGET_MIN:-60} * 60 ))
AX=${AX:-/workspace/ax}
MODEL=deepseek-ai/DeepSeek-V4.1-Flash
REVISION=314113f8a7dadb388215396ba5fbee2c610a04d6
CLIENT="python3 -I $KIT/superinfer/bench/real_al_client.py"
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export HF_HOME=${HF_HOME:-/workspace/hf} TMPDIR=${TMPDIR:-/tmp}
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$KIT${PYTHONPATH:+:$PYTHONPATH}
export SUPERINFER_ATTN_BUILD=$OUT/attn-build TORCH_EXTENSIONS_DIR=$OUT/torch-ext
log() { echo "$(date +%T) $*"; }

run() {  # run SIDE ADAPTIVE DRAFT_SAMPLE_METHOD
  local dir=$OUT/$1 spid url=http://localhost:8000 override=()
  [ "$DUR" -lt 900 ] && override=(--unsafe-override)
  mkdir -p "$dir"
  log "$1: serve (adaptive $2, $3 drafts, ${STACK:-default stack})"
  read -ra stack <<< "$STACK"
  env "${stack[@]}" vllm serve $MODEL --revision $REVISION --host 0.0.0.0 --port 8000 \
    --served-model-name $MODEL --tensor-parallel-size 4 --language-model-only \
    --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice --reasoning-parser deepseek_v41 \
    --engram-config '{"cpu_offload":true}' \
    --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"draft_sample_method\":\"$3\",\"rejection_sample_method\":\"standard\",\"enable_adaptive_verification\":$2}" \
    --max-model-len 1048576 --max-cudagraph-capture-size 64 \
    --max-num-batched-tokens 4096 --max-num-seqs 16 \
    --safetensors-load-strategy prefetch --disable-uvicorn-access-log \
    > "$dir/serve.log" 2>&1 &
  spid=$!
  until curl -sf $url/health > /dev/null; do
    if ! kill -0 "$spid" 2>/dev/null; then
      log "$1: server died"; tail -30 "$dir/serve.log"; return 1
    fi
    sleep 10
  done
  if [ "$L1" = 1 ]; then
    log "$1: L1 agentx conc1 ${DUR}s"
    $CLIENT snapshot $url "$dir/l1-a.json"
    "$AX/bin/agentx" profile --url $url --model $MODEL \
      --tokenizer $MODEL --concurrency 1 --benchmark-duration "$DUR" \
      --tokenizer-trust-remote-code --server-metrics $url/metrics \
      --output-artifact-dir "$dir/aiperf_artifacts" \
      --public-dataset semianalysis_cc_traces_weka_062126 \
      "${override[@]}" > "$dir/benchmark.log" 2>&1
    log "$1: agentx rc=$?"
    $CLIENT snapshot $url "$dir/l1-b.json"
    $CLIENT delta "$dir/l1-a.json" "$dir/l1-b.json" "$1-L1" | tee "$dir/real_al.txt"
    python3 -I - "$dir" "$1" <<'EOF' | tee -a "$dir/real_al.txt"
import json, sys
d, name = sys.argv[1:]
m = json.load(open(f"{d}/aiperf_artifacts/profile_export_aiperf.json"))
t, itl = m["output_token_throughput_per_user"], m["inter_token_latency"]
keys = sorted(
    (r["metadata"]["request_start_ns"], r["metadata"]["conversation_id"],
     r["metadata"]["turn_index"])
    for r in map(json.loads, open(f"{d}/aiperf_artifacts/profile_export.jsonl"))
    if r["metadata"]["benchmark_phase"] == "profiling"
)
json.dump([k[1:] for k in keys], open(f"{d}/request_keys.json", "w"))
print(f"TPUT {name}-L1: per-user tok/s p50 {t['p50']:.1f} avg {t['avg']:.1f} "
      f"n {t['count']}, ITL p50 {itl['p50']:.3f} ms, {len(keys)} profiling requests")
EOF
  else
    log "$1: L1 skipped"
  fi
  if [ "$L2" = 1 ] && [ $(( DEADLINE - $(date +%s) )) -gt 480 ]; then
    log "$1: L2 coding-agent sessions"
    $CLIENT run $url "$dir/l2" "$1-L2-default" --seeds 0 1 2 | tee -a "$dir/real_al.txt"
    $CLIENT run $url "$dir/l2" "$1-L2-t0" --temperature 0 | tee -a "$dir/real_al.txt"
  else
    log "$1: L2 skipped (L2=$L2, $(( (DEADLINE - $(date +%s)) / 60 )) min left)"
  fi
  grep -aE 'SpecDecoding metrics' "$dir/serve.log" | tail -1 | cut -c1-400
  kill "$spid"
  wait "$spid"
  for _ in $(seq 60); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
    sleep 5
  done
}

log "== 0-overlay"
bash superinfer/align/node_check.sh --overlay > "$OUT/0-overlay.log" 2>&1
grep -E '^ALIGN-NODE' "$OUT/0-overlay.log" || { tail -5 "$OUT/0-overlay.log"; exit 1; }
find "$HF_HOME" -name generation_config.json -path '*V4.1-Flash*' 2>/dev/null | head -1 \
  | xargs -r cat > "$OUT/generation_config.json"
if [ -s "$OUT/generation_config.json" ]; then
  echo "generation_config: $(tr -d '\n ' < "$OUT/generation_config.json")"
else
  echo "generation_config: none in the checkpoint, vLLM's neutral sampling defaults apply"
fi
for side in $SIDES; do
  case $side in
    A) run A false probabilistic ;;
    B) run B true probabilistic ;;
    G) run G false greedy ;;
    *) log "unknown side $side"; false ;;
  esac || exit 1
done
if [ -f "$OUT/A/request_keys.json" ] && [ -f "$OUT/B/request_keys.json" ]; then
  python3 -I - "$OUT" <<'EOF'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/{s}/request_keys.json")) for s in "AB")
n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
paired = n == min(len(a), len(b))
print(f"{'PAIRED' if paired else 'UNPAIRED'}: A and B share their first {n} "
      f"requests in order (of {len(a)} vs {len(b)})")
EOF
fi
cat "$OUT"/*/real_al.txt
log "DONE"
