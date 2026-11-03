#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Usage: VENV_PY=<runtime venv>/bin/python q1_gsm8k.sh /absolute/fresh-output-dir "ON_ENV" ["OFF_ENV"]
# (inside the pinned image, from an unpacked pack that also holds tests/evals/gsm8k/gsm8k_eval.py; docs/b-base.md).
# Q1 accuracy gate: the recipe's server without --speculative-config, three times (env OFF_ENV, ON_ENV, OFF_ENV;
# e.g. "FLAG=1 FLAG2=1", OFF_ENV default empty), GSM8K on each, then q1_gsm8k.py gate. Weights in HF_HOME.
# Every arm serves with --additional-config decode_backend=latency_specialized and must log vllm#64893's
# executor-on line; Q1_EXECUTOR=0 serves without it (stock decode) and requires the line to be absent.
# Q1_TASK=longctx: long-context key-value retrieval (longctx_gate.py) instead of GSM8K.
# Q1_SPEC=1: DSpark on, one request at a time.
# Q1_ON2="ENV": a second flag-on run (on2) against the same two flag-off runs.
export TMPDIR=/data/tmp
set -euo pipefail
ROOT=$(dirname "$(dirname "$(dirname "$(realpath "$0")")")")
OUT=${1:?usage: q1_gsm8k.sh /absolute/fresh-output-dir "ON_ENV" ["OFF_ENV"]}
ON_ENV=${2?usage: q1_gsm8k.sh /absolute/fresh-output-dir "ON_ENV" ["OFF_ENV"]}
OFF_ENV=${3:-}
VENV_PY=${VENV_PY:?set VENV_PY to the runtime venv python}
VLLM=$(dirname "$VENV_PY")/vllm
EVAL=$ROOT/tests/evals/gsm8k/gsm8k_eval.py
runner=q1_gsm8k.py
[ "${Q1_TASK:-gsm8k}" = longctx ] && runner=longctx_gate.py
PYTHON=${Q1_PYTHON:-python3}  # client interpreter (stdlib + aiohttp); the server runs from VENV_PY's venv
server_args=()
eval_args=()
if [ "${Q1_SPEC:-0}" = 1 ]; then
  server_args=(--speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"standard","enable_adaptive_verification":false}')
  eval_args=(--max-concurrency 1)
fi
EXECUTOR=${Q1_EXECUTOR:-1}
[ "$EXECUTOR" = 1 ] && server_args+=(--additional-config '{"decode_backend":"latency_specialized"}')
[[ "$OUT" = /* && ! -e "$OUT" ]] || { printf 'Use a fresh absolute output directory\n' >&2; exit 1; }
[ -f "$EVAL" ] || { printf 'missing %s\n' "$EVAL" >&2; exit 1; }
[ -x "$VLLM" ] || { printf 'missing %s\n' "$VLLM" >&2; exit 1; }
mkdir -p "$OUT/tmp"
export TMPDIR="$OUT/tmp" HF_HOME=${HF_HOME:-/workspace/hf}
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
log() { echo "$(date +%T) $*" | tee -a "$OUT/q1.log"; }
VENV_PY=$VENV_PY bash "$ROOT/superinfer/align/node_check.sh" --overlay | tee "$OUT/node_check.log"
grep -q '^ALIGN-NODE PASS' "$OUT/node_check.log"

serve_and_score() {  # LABEL [ENV...]
  local label=$1 spid
  shift
  log "$label: serve with env [$*]"
  # Same server in all three arms; only the requested environment changes.
  setsid env "$@" "$VLLM" serve deepseek-ai/DeepSeek-V4.1-Flash \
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
  local executor
  executor=$(grep -c 'specialized decode on, for FULL-graph decode steps' "$OUT/serve-$label.log" || true)
  log "$label: MARK executor_log=$executor"
  kill -TERM -- "-$spid"
  wait "$spid" || true
  trap - EXIT
  for _ in $(seq 60); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
    sleep 5
  done
  log "$label: server stopped"
  # a run on the wrong decode path would pass the gate trivially
  if (( (executor > 0) != (EXECUTOR == 1) )); then
    log "Q1-GATE FAIL: $label executor_log=$executor, expected executor=$EXECUTOR"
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
