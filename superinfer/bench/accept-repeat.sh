#!/usr/bin/env bash
# accept-repeat.sh OUT_DIR: three interleaved repeats per arm of the real-AL
# acceptance measurement, for the 11-01 rows that rest on one run each.
#
# The log's draft-prep-graph row is AL 3.9042 (graph off) vs 3.8621 / 3.8676
# (on), +0.042, one run each (run 24), against a 0.078 threshold. One run per
# arm cannot separate 0.042 from run-to-run spread; the shipped repeat spread
# is 0.0056 (log 11-01, block row). This runs each arm three times as ABABAB,
# on a fixed prompt set, fixed seeds and a fixed temperature, and prints one
# ACCEPT-REPEAT verdict line.
#
# Arms (MODE):
#   block      block vs standard rejection. Block rejection turns the draft-prep
#              graph off, and the log's +0.0127 (3.9169 vs 3.9042) compares it
#              with standard *also* graph-off. Without PREP_OFF_ENV the standard
#              arm is the shipped one (graph on), so the reference is block vs
#              shipped: 3.9169 - mean(3.8621, 3.8676) = +0.0520 (run 24). With
#              PREP_OFF_ENV it is the isolated +0.0127.
#
# Every reference is arm A minus arm B, which is what the report computes.
#   prepgraph  standard rejection with the draft-prep graph off vs on. The
#              off side has no shipped switch: `post_forward_cudagraphs` is
#              hard-coded True on the V4.1 model state and run 24's arm
#              disabled the whole post-forward region. Supply the switch in
#              PREP_OFF_ENV or this script refuses to run.
#
# Env: MODE (block|prepgraph, required), REPEATS (3), OUT_DIR (arg 1),
#      TEMPERATURE (0.7), SEEDS ("0 1 2"), MAX_TOKENS (1024),
#      PREP_OFF_ENV (required for prepgraph, optional for block), BUDGET_MIN (240).
#
# Run inside the pinned image from an extracted `pack_overlay.sh <rev>`
# tarball, after the weights and venv are set up, like h200_real_al.sh.
set -u
cd "$(dirname "$0")/../.." || exit 1
KIT=$PWD
OUT=${1:?usage: accept-repeat.sh OUT_DIR}
MODE=${MODE:?set MODE=block or MODE=prepgraph}
REPEATS=${REPEATS:-3}
TEMPERATURE=${TEMPERATURE:-0.7}
SEEDS=${SEEDS:-0 1 2}
MAX_TOKENS=${MAX_TOKENS:-1024}
DEADLINE=$(( $(date +%s) + ${BUDGET_MIN:-240} * 60 ))
MODEL=deepseek-ai/DeepSeek-V4.1-Flash
REVISION=314113f8a7dadb388215396ba5fbee2c610a04d6
CLIENT="python3 -I $KIT/superinfer/bench/real_al_client.py"
log() { echo "$(date +%T) $*"; }
die() { echo "ACCEPT-REPEAT: REFUSED, $*" >&2; exit 2; }

# -- Arm definitions. Each arm is (name, extra serving env, spec-config fields).
case $MODE in
  block)
    A_NAME=block;    A_ENV=""; A_SPEC='"rejection_sample_method":"block"'
    B_NAME=standard; B_ENV="${PREP_OFF_ENV:-}"; B_SPEC='"rejection_sample_method":"standard"'
    REFERENCE=${PREP_OFF_ENV:+0.0127}
    REFERENCE=${REFERENCE:-0.0520}
    ;;
  prepgraph)
    [ -n "${PREP_OFF_ENV:-}" ] || die \
      "MODE=prepgraph needs PREP_OFF_ENV, the switch that turns the draft-prep
  graph off. Run 24's arm disabled the whole post-forward region and the repo
  records no env var for it (post_forward_cudagraphs is hard-coded True in
  vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/model_state.py).
  Until that switch exists this row is not reproducible. Supply it as e.g.
  PREP_OFF_ENV='SUPERINFER_DSPARK_POST_FORWARD_GRAPH=0'."
    A_NAME=graph-off; A_ENV="$PREP_OFF_ENV"; A_SPEC='"rejection_sample_method":"standard"'
    B_NAME=graph-on;  B_ENV="";              B_SPEC='"rejection_sample_method":"standard"'
    REFERENCE=0.042
    ;;
  *) die "unknown MODE=$MODE, want block or prepgraph" ;;
esac

# -- Refuse without a device. This measures acceptance on a served model; there
# -- is no CPU path and a fabricated number would be worse than no number.
command -v nvidia-smi > /dev/null || die "no nvidia-smi: this needs a GPU node"
GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
[ "${GPUS:-0}" -ge 4 ] || die "found ${GPUS:-0} GPUs, this serves TP4 and needs 4"
command -v vllm > /dev/null || die "no vllm on PATH: run inside the pinned image"

mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export HF_HOME=${HF_HOME:-/workspace/hf} TMPDIR=${TMPDIR:-/tmp}
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$KIT${PYTHONPATH:+:$PYTHONPATH}
export SUPERINFER_ATTN_BUILD=$OUT/attn-build TORCH_EXTENSIONS_DIR=$OUT/torch-ext

# One measurement: serve the arm, replay the fixed prompt set, read the counters.
# Every repeat of an arm uses the same prompts, seeds and temperature, so the
# only thing that varies between repeats of one arm is the run itself.
measure() {  # measure NAME ENV SPEC REP
  local name=$1 extra=$2 spec=$3 rep=$4
  local dir=$OUT/$name-r$rep url=http://localhost:8000 spid
  mkdir -p "$dir"
  log "$name rep $rep: serve"
  read -ra env_extra <<< "$extra"
  env "${env_extra[@]}" vllm serve $MODEL --revision $REVISION \
    --host 0.0.0.0 --port 8000 --served-model-name $MODEL \
    --tensor-parallel-size 4 --language-model-only \
    --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice --reasoning-parser deepseek_v41 \
    --engram-config '{"cpu_offload":true}' \
    --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"draft_sample_method\":\"probabilistic\",$spec}" \
    --max-model-len 1048576 --max-cudagraph-capture-size 64 \
    --max-num-batched-tokens 4096 --max-num-seqs 16 \
    --safetensors-load-strategy prefetch --disable-uvicorn-access-log \
    > "$dir/serve.log" 2>&1 &
  spid=$!
  until curl -sf $url/health > /dev/null; do
    if ! kill -0 "$spid" 2>/dev/null; then
      log "$name rep $rep: server died"; tail -30 "$dir/serve.log"; return 1
    fi
    sleep 10
  done
  # shellcheck disable=SC2086
  $CLIENT run $url "$dir" "$name-r$rep" \
    --temperature "$TEMPERATURE" --seeds $SEEDS --max-tokens "$MAX_TOKENS" \
    | tee "$dir/real_al.txt"
  kill "$spid"; wait "$spid" 2>/dev/null
  for _ in $(seq 60); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
    sleep 5
  done
}

log "== overlay check"
bash superinfer/align/node_check.sh --overlay > "$OUT/0-overlay.log" 2>&1
grep -E '^ALIGN-NODE' "$OUT/0-overlay.log" || { tail -5 "$OUT/0-overlay.log"; exit 1; }

log "== $MODE: $A_NAME vs $B_NAME, $REPEATS repeats interleaved, T=$TEMPERATURE seeds=$SEEDS"
for rep in $(seq 1 "$REPEATS"); do
  if [ $(( DEADLINE - $(date +%s) )) -lt 1200 ]; then
    log "stopping before rep $rep: under 20 min of budget left"
    break
  fi
  measure "$A_NAME" "$A_ENV" "$A_SPEC" "$rep" || exit 1
  measure "$B_NAME" "$B_ENV" "$B_SPEC" "$rep" || exit 1
done

python3 -I "$KIT/superinfer/bench/accept_repeat_report.py" \
  "$OUT" "$A_NAME" "$B_NAME" "$REFERENCE" | tee "$OUT/ACCEPT-REPEAT.txt"
