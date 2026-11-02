#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Usage: q1_gsm8k.sh /absolute/fresh-output-dir "ON_ENV" ["OFF_ENV"] (inside the pinned
# image, from an unpacked overlay that also holds tests/evals/gsm8k/gsm8k_eval.py).
# Q1 accuracy gate: run-ix.sh's server without --speculative-config, three times
# (env OFF_ENV, ON_ENV, OFF_ENV; e.g. "FLAG=1 FLAG2=1", OFF_ENV default empty), GSM8K on
# each, then q1_gsm8k.py gate. Weights in HF_HOME.
# Q1_S1=1 serves with DSpark speculative decoding and checks the draft-prep graph ran on the
# on arm only; Q1_S1_ALL_ARMS=1 requires it on every arm (it is default-on since #496).
# Fails if a run did not load exactly the paths its effective flags select (MHC_SM90,
# ATTN_LAYER/BACK_HALF, MOE_GEMM, CANDIDATE_DECODE_TOPK, ATTN_INDEXER): FLAG=1/FLAG=0 in
# its env, else DEFAULT_ON.
# Q1_TASK=longctx: long-context key-value retrieval (longctx_gate.py) instead of GSM8K.
# Q1_SPEC=1: DSpark on, one request at a time (Q1_S1=1 also checks the draft-prep graph).
# Q1_ON2="ENV": a second flag-on run (on2) against the same two flag-off runs.
# Q1_TEMPERATURE=T: GSM8K sampled at T (seeded) instead of greedy, e.g. 0.6 or 0.7.
export TMPDIR=/data/tmp
set -euo pipefail
ROOT=$(dirname "$(dirname "$(dirname "$(realpath "$0")")")")
# flags vLLM turns on (SM90) when the env leaves them unset; stated, not probed
DEFAULT_ON="SUPERINFER_ATTN_LAYER SUPERINFER_SHARE_MLA_PLAN SUPERINFER_MOE_GEMM SUPERINFER_MHC_SM90 SUPERINFER_ATTN_MHC_STATS SUPERINFER_CANDIDATE_DECODE_TOPK"
want() {  # FLAG ENV... -> success if FLAG is on for a server started with ENV
  [[ " ${*:2} " = *" $1=1 "* ]] && return 0
  [[ " ${*:2} " = *" $1=0 "* ]] && return 1
  [[ " $DEFAULT_ON " = *" $1 "* ]]
}
mapped() {  # SESSION_PID PATTERN -> number of the session's processes mapping a library
  # grep -l exits 1 for a process that does not map it: with pipefail that would
  # fail the pipeline, and set -e would end the script, on every flag-off run
  for p in $(pgrep -s "$1"); do grep -l "$2" "/proc/$p/maps" 2>/dev/null || true; done | wc -l
}
if [ "${1:-}" = --self-check ]; then  # mapped() must count 0, not abort, when nothing maps
  setsid sleep 30 &
  sid=$!
  n=$(mapped "$sid" no-such-library-q1) && [ "$n" -eq 0 ] && ok=1 || ok=0
  kill "$sid"
  DEFAULT_ON="A B"  # explicit env wins over the default, either way
  want A && ! want A A=0 && want C C=1 && ! want C && ! want C B=1 || ok=0
  (( ok )) && { echo "Q1-SELFCHECK PASS"; exit 0; }
  echo "Q1-SELFCHECK FAIL"
  exit 1
fi
OUT=${1:?usage: q1_gsm8k.sh /absolute/fresh-output-dir "ON_ENV" ["OFF_ENV"]}
ON_ENV=${2?usage: q1_gsm8k.sh /absolute/fresh-output-dir "ON_ENV" ["OFF_ENV"]}
OFF_ENV=${3:-}
EVAL=$ROOT/tests/evals/gsm8k/gsm8k_eval.py
runner=q1_gsm8k.py
[ "${Q1_TASK:-gsm8k}" = longctx ] && runner=longctx_gate.py
PYTHON=${Q1_PYTHON:-python3}  # pinned image interpreter; override for a local venv
server_args=()
eval_args=()
if [ "${Q1_S1:-0}" = 1 ] || [ "${Q1_SPEC:-0}" = 1 ]; then
  server_args=(--speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"standard","enable_adaptive_verification":false}')
  eval_args=(--max-concurrency 1)
fi
[ -n "${Q1_TEMPERATURE:-}" ] && [ "$runner" = q1_gsm8k.py ] && eval_args+=(--temperature "$Q1_TEMPERATURE")
[[ "$OUT" = /* && ! -e "$OUT" ]] || { printf 'Use a fresh absolute output directory\n' >&2; exit 1; }
[ -f "$EVAL" ] || { printf 'missing %s\n' "$EVAL" >&2; exit 1; }
mkdir -p "$OUT/tmp"
export TMPDIR="$OUT/tmp" HF_HOME=${HF_HOME:-/workspace/hf}
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
log() { echo "$(date +%T) $*" | tee -a "$OUT/q1.log"; }
bash "$ROOT/superinfer/align/node_check.sh" --overlay | tee "$OUT/node_check.log"
grep -q '^ALIGN-NODE PASS' "$OUT/node_check.log"

serve_and_score() {  # LABEL [ENV...]
  local label=$1 spid
  shift
  log "$label: serve with env [$*]"
  # Same server in all three arms; only the requested environment changes.
  setsid env "$@" vllm serve deepseek-ai/DeepSeek-V4.1-Flash \
    --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 "${server_args[@]}" --host 0.0.0.0 --port 8000 \
    --served-model-name deepseek-ai/DeepSeek-V4.1-Flash --tensor-parallel-size 4 --language-model-only \
    --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
    --reasoning-parser deepseek_v41 --engram-config '{"cpu_offload":true}' \
    --max-model-len 1048576 --max-cudagraph-capture-size 64 --max-num-batched-tokens 4096 --max-num-seqs 16 \
    --safetensors-load-strategy prefetch --disable-uvicorn-access-log > "$OUT/serve-$label.log" 2>&1 &
  spid=$!
  trap 'kill -TERM -- "-$spid" 2>/dev/null || true' EXIT
  until curl -sf localhost:8000/health > /dev/null; do
    kill -0 "$spid" 2>/dev/null || { log "$label: server died"; tail -30 "$OUT/serve-$label.log"; exit 1; }
    sleep 10
  done
  log "$label: server ready"
  "$PYTHON" -I "$ROOT/superinfer/bench/$runner" run --eval "$EVAL" --label "$label" \
    --output "$OUT/$label.json" "${eval_args[@]}" | tee -a "$OUT/q1.log"
  # evidence the flagged paths ran: vLLM's fused all-reduce + mHC log line, the attention launch's
  # mHC-coefficients log line, server processes mapping the attention-layer and routed-expert extensions
  local mhc mhc_stats back_half moe_gemm topk index
  mhc=$(grep -c 'Lamport all-reduce fused with mHC' "$OUT/serve-$label.log" || true)
  mhc_stats=$(grep -c 'layer launch computes the mHC coefficients' "$OUT/serve-$label.log" || true)
  topk=$(grep -c 'candidate blocks via top_k_per_row_decode' "$OUT/serve-$label.log" || true)
  index=$(grep -c 'the layer launch runs the indexer' "$OUT/serve-$label.log" || true)
  back_half=$(mapped "$spid" attn_back_half)
  moe_gemm=$(mapped "$spid" superinfer_moe_gemm)
  log "$label: MARK mhc_all_reduce_log=$mhc mhc_stats_log=$mhc_stats back_half_procs=$back_half moe_gemm_procs=$moe_gemm topk_log=$topk index_log=$index"
  kill -TERM -- "-$spid"
  wait "$spid" || true
  trap - EXIT
  for _ in $(seq 60); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
    sleep 5
  done
  log "$label: server stopped"
  if [ "${Q1_S1:-0}" = 1 ]; then
    local captures prepared
    captures=$(grep -c 'Captured DSpark post-forward graph' "$OUT/serve-$label.log" || true)
    prepared=$(grep -cE '[1-9][0-9]* prepared steps' "$OUT/serve-$label.log" || true)
    if ! grep -qE 'Accepted: [1-9][0-9]* tokens' "$OUT/serve-$label.log" \
        || { { [ "$label" = on ] || [ "${Q1_S1_ALL_ARMS:-0}" = 1 ]; } && (( captures != 4 || prepared == 0 )); } \
        || { [ "$label" != on ] && [ "${Q1_S1_ALL_ARMS:-0}" != 1 ] && (( captures != 0 || prepared != 0 )); }; then
      log "Q1-S1-EXERCISED FAIL: $label captures=$captures prepared_lines=$prepared"
      exit 1
    fi
    log "Q1-S1-EXERCISED PASS: $label captures=$captures prepared_lines=$prepared accepted_tokens>0"
  fi
  # a flag-on run on stock paths would pass the gate trivially; every run must load its flags
  local want_mhc=0 want_mhc_stats=0 want_back_half=0 want_moe_gemm=0 want_topk=0 want_index=0
  want SUPERINFER_CANDIDATE_DECODE_TOPK "$@" && want_topk=1
  want SUPERINFER_ATTN_INDEXER "$@" && want SUPERINFER_ATTN_LAYER "$@" && want_index=1
  want SUPERINFER_MHC_SM90 "$@" && want_mhc=1
  { want SUPERINFER_ATTN_LAYER "$@" || want SUPERINFER_ATTN_BACK_HALF "$@"; } && want_back_half=1
  want SUPERINFER_MOE_GEMM "$@" && want_moe_gemm=1
  # the launch hosts the coefficients only as the one-launch layer beside the mHC side stream
  want SUPERINFER_ATTN_MHC_STATS "$@" && want SUPERINFER_ATTN_LAYER "$@" && (( want_mhc )) && want_mhc_stats=1
  if (( (mhc > 0) != want_mhc || (mhc_stats > 0) != want_mhc_stats
        || (topk > 0) != want_topk || (index > 0) != want_index
        || (back_half >= 4) != want_back_half || (back_half > 0 && !want_back_half)
        || (moe_gemm >= 4) != want_moe_gemm || (moe_gemm > 0 && !want_moe_gemm) )); then
    log "Q1-GATE FAIL: $label loaded the wrong paths (mhc_all_reduce_log=$mhc mhc_stats_log=$mhc_stats" \
      "back_half_procs=$back_half moe_gemm_procs=$moe_gemm topk_log=$topk index_log=$index; expected" \
      "mhc=$want_mhc mhc_stats=$want_mhc_stats topk=$want_topk index=$want_index" \
      "back_half=$want_back_half moe_gemm=$want_moe_gemm on all 4 ranks)"
    exit 1
  fi
}

read -ra on_env <<< "$ON_ENV"
read -ra off_env <<< "$OFF_ENV"
serve_and_score off_a "${off_env[@]}"
serve_and_score on "${on_env[@]}"
if [ -n "${Q1_ON2:-}" ]; then
  read -ra on2_env <<< "$Q1_ON2"
  serve_and_score on2 "${on2_env[@]}"
fi
serve_and_score off_b "${off_env[@]}"
rc=0
for on in on ${Q1_ON2:+on2}; do
  echo "== $on" | tee -a "$OUT/q1.log"
  "$PYTHON" -I "$ROOT/superinfer/bench/q1_gsm8k.py" gate "$OUT/off_a.json" "$OUT/off_b.json" \
    "$OUT/$on.json" | tee -a "$OUT/q1.log" || rc=1
done
exit $rc
