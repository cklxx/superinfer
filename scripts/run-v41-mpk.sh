#!/usr/bin/env bash
# The one command for a V4.1-on-MPK node session (operator sheet: docs/mpk-v41-run.md; contract: its §10 I-6).
#
#   scripts/run-v41-mpk.sh <model-dir> [--ref-url URL]     # on the 8xH200 node
#   scripts/run-v41-mpk.sh [<model-dir>] --dry-run         # no GPU
#
# Steps, in order, stopping at the first that fails:
#   preflight   clean tree, venv, checkpoint, 8x H200, ports free
#   deepinfer   DeepInfer server --ep 8 (8 GPUs), lab/run.py lab/configs/s3_serve.yaml, stop, collect
#   mpk         MPK server on GPU 0, wait /health, scripts/blackbox.py, lab/run.py lab/configs/s3_mpk.yaml, stop, collect
#   ref         the same load against --ref-url (an OpenAI-compatible vLLM/SGLang server), lab --backend ref
#   compare     lab/compare.py --rows deepinfer,mpk,ref
# Each prints `STEP <name> exit=<n> <s>s PASS|FAIL`. Every log stays under lab/runs/ (gitignored):
#   lab/runs/v41-mpk-<stamp>-<sha7>/     session.log, comparison.txt
#   lab/runs/<engine>-<stamp>-<sha7>/    run.jsonl, server.log, lab output, summary.json, records.jsonl
#
# --dry-run: steps deepinfer and ref are `pending device` (their commands are printed, not run). Step mpk runs on
# FakeRuntime against a synthetic checkpoint generated into its run directory; until MPKWEIGHT
# (superinfer.mpk.builders.weights) and MPKBIND (superinfer.mpk.builders.bind) are on this branch it reports
# `FAIL (dependency absent: <module>)`, records a pending run, and the session continues. With --ref-url the ref
# step runs for real against that URL (a CPU stand-in such as `--engine stub` works) and records device cpu.
# Exit 0 when the comparison prints.
#
# Environment: PY (default .venv/bin/python), RUNS (default lab/runs), DEEPINFER_PORT (30000), MPK_PORT (30001),
# HEALTH_TIMEOUT_S (420), LAB_TIMEOUT_S (720).

set -uo pipefail

usage() { echo "usage: scripts/run-v41-mpk.sh <model-dir> [--ref-url URL] [--dry-run]" >&2; exit 2; }

MODEL="" REF_URL="" DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --ref-url) [ $# -ge 2 ] || usage; REF_URL=$2; shift ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    -*) usage ;;
    *) [ -z "$MODEL" ] || usage; MODEL=$1 ;;
  esac
  shift
done
[ $DRY = 1 ] || [ -n "$MODEL" ] || usage

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 2
PY=${PY:-$ROOT/.venv/bin/python}
RUNS=${RUNS:-$ROOT/lab/runs}
DEEPINFER_PORT=${DEEPINFER_PORT:-30000}
MPK_PORT=${MPK_PORT:-30001}
HEALTH_TIMEOUT_S=${HEALTH_TIMEOUT_S:-420}
LAB_TIMEOUT_S=${LAB_TIMEOUT_S:-720}
SHA=$(git rev-parse HEAD 2>/dev/null || echo nogit)
TAG=$(date -u +%Y%m%dT%H%M%SZ)-${SHA:0:7}
SESSION=$RUNS/v41-mpk-$TAG
DI_DIR=$RUNS/deepinfer-$TAG
MPK_DIR=$RUNS/mpk-$TAG
REF_DIR=$RUNS/ref-$TAG
mkdir -p "$SESSION" || exit 2
exec > >(tee -a "$SESSION/session.log") 2>&1

SERVER_PID=""
DI_ROW=pending MPK_ROW=pending REF_ROW=pending

stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill "$SERVER_PID" 2>/dev/null
  for _ in $(seq 60); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
  kill -9 "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  SERVER_PID=""
}
trap stop_server EXIT

# start_server <log> <env assignments...> -- <server args...>
start_server() {
  local log=$1; shift
  local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done
  shift
  echo "+ ${envs[*]} $PY -m superinfer.server $*"
  env "${envs[@]}" "$PY" -m superinfer.server "$@" > "$log" 2>&1 &
  SERVER_PID=$!
}

wait_health() {  # <port>: 0 once /health answers 200, 1 if the server exits or the timeout passes
  local port=$1 waited=0
  until curl -sf --noproxy '*' "http://127.0.0.1:$port/health" > /dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "server exited before /health (see its server.log)"; return 1; fi
    if [ $waited -ge "$HEALTH_TIMEOUT_S" ]; then echo "/health not 200 within ${HEALTH_TIMEOUT_S}s"; return 1; fi
    sleep 5; waited=$((waited + 5))
  done
  echo "/health 200 after ~${waited}s"
}

lab_run() {  # <config> <url> <out> [backend]: the lab run; prints its run directory on the last line
  local config=$1 url=$2 out=$3 backend=${4:-serve} rc
  timeout "$LAB_TIMEOUT_S" "$PY" lab/run.py "$config" --backend "$backend" --url "$url" --out "$out" \
    | tee "$out.txt" >&2  # the console to the session log; stdout carries only the run directory
  rc=${PIPESTATUS[0]}
  [ $rc = 0 ] || { echo "lab/run.py exit $rc (1 rule failed, 2 aborted, 3 refused, 124 timeout)"; return $rc; }
  ls -d "$out"/*/ | head -n1
}

has_module() { "$PY" -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('$1') is None)" 2>/dev/null; }

DEP_ABSENT=10  # a step's return code when code it needs is not on this branch: FAIL, row pending, session goes on
NOT_RUN=11     # a step that the dry run records as pending device without executing it
ABSENT=""
step() {  # step <name> <function>: run it, print the STEP line; stop the session on failure
  local name=$1 fn=$2 t0 rc
  echo "=== $name"
  t0=$(date +%s)
  "$fn"; rc=$?
  stop_server
  if [ $rc = 0 ]; then
    echo "STEP $name exit=0 $(( $(date +%s) - t0 ))s PASS"
  elif [ $rc = $NOT_RUN ]; then
    echo "STEP $name exit=0 $(( $(date +%s) - t0 ))s PASS (not executed: row pending device)"
  elif [ $rc = $DEP_ABSENT ]; then
    echo "STEP $name exit=$rc $(( $(date +%s) - t0 ))s FAIL (dependency absent: $ABSENT); row pending device, continuing"
  else
    echo "STEP $name exit=$rc $(( $(date +%s) - t0 ))s FAIL"
    echo "FAILED at step $name. Logs kept: $SESSION and $RUNS/*-$TAG"
    exit "$rc"
  fi
}

# ------------------------------------------------------------------------------------------------------------------

preflight() {
  [ -x "$PY" ] || { echo "no python at $PY (link or create .venv)"; return 1; }
  "$PY" -c "import httpx, yaml, jsonschema" || { echo "venv lacks httpx/yaml/jsonschema"; return 1; }
  local dirty; dirty=$(git status --porcelain)
  if [ -n "$dirty" ]; then echo "git tree is dirty:"; echo "$dirty" | head -n5; return 1; fi
  echo "commit $SHA, tree clean"
  if [ $DRY = 1 ]; then echo "dry run: no device checks"; return 0; fi
  [ -f "$MODEL/config.json" ] || { echo "no $MODEL/config.json"; return 1; }
  sha256sum "$MODEL/config.json" | tee "$SESSION/model-config.sha256"
  nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv | tee "$SESSION/gpus.csv" \
    || { echo "nvidia-smi failed"; return 1; }
  local h200; h200=$(grep -c 'H200' "$SESSION/gpus.csv")
  [ "$h200" -ge 8 ] || { echo "need 8 H200, found $h200"; return 1; }
  for port in "$DEEPINFER_PORT" "$MPK_PORT"; do
    if curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$port/health"; then echo "port $port is in use"; return 1; fi
  done
}

deepinfer_row() {
  local server=(--engine deepinfer --model "${MODEL:-<model-dir>}" --ep 8 --max-model-len 4096 --max-num-seqs 4 --draft-tokens 0
                --port "$DEEPINFER_PORT" --log-format json)
  if [ $DRY = 1 ]; then
    echo "pending device: would run, on 8 GPUs:"
    echo "  $PY -m superinfer.kernels.probe --platform sm90 --json > $DI_DIR/kernels-probe.jsonl"
    echo "  $PY -m superinfer.server ${server[*]} > $DI_DIR/server.log"
    echo "  $PY lab/run.py lab/configs/s3_serve.yaml --backend serve --url http://127.0.0.1:$DEEPINFER_PORT --out $DI_DIR/lab"
    return $NOT_RUN
  fi
  mkdir -p "$DI_DIR"
  "$PY" -m superinfer.kernels.probe --platform sm90 --json > "$DI_DIR/kernels-probe.jsonl" || { echo "kernel probe failed"; return 1; }
  start_server "$DI_DIR/server.log" CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -- "${server[@]}"
  wait_health "$DEEPINFER_PORT" || { tail -n 5 "$DI_DIR/server.log"; return 1; }
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv > "$DI_DIR/mem-after-load.csv"
  local lab; lab=$(lab_run lab/configs/s3_serve.yaml "http://127.0.0.1:$DEEPINFER_PORT" "$DI_DIR/lab" | tail -n1) || return 1
  stop_server
  "$PY" -m superinfer.logs.run_log collect "$DI_DIR" --engine deepinfer --runtime deepinfer --model "$MODEL" --gpus 8 \
    --lab "$lab" --server-log "$DI_DIR/server.log" --probe "$DI_DIR/kernels-probe.jsonl" || return 1
  DI_ROW=$DI_DIR
}

mpk_row() {
  local model=$MODEL envs=(CUDA_VISIBLE_DEVICES=0) collect=(--engine mpk --gpus 1)
  if [ $DRY = 1 ]; then
    local missing=""
    for mod in superinfer.mpk.builders.weights superinfer.mpk.builders.bind; do
      has_module "$mod" || missing="${missing:+$missing, }$mod"
    done
    if [ -n "$missing" ]; then
      echo "the fake-runtime MPK server cannot start on this branch; recording a pending run"
      "$PY" -m superinfer.logs.run_log collect "$MPK_DIR" "${collect[@]}" --runtime fake --revision synthetic \
        --config lab/configs/s3_mpk.yaml --not-run || return 1
      MPK_ROW=$MPK_DIR ABSENT=$missing
      return $DEP_ABSENT
    fi
    mkdir -p "$MPK_DIR"
    model=$MPK_DIR/checkpoint
    "$PY" -m superinfer.mpk.builders.weights --synthetic "$model" || { echo "synthetic checkpoint failed"; return 1; }
    envs+=(SUPERINFER_MPK_RUNTIME=fake)
    collect+=(--runtime fake --revision synthetic)
  else
    collect+=(--runtime mirage)
  fi
  mkdir -p "$MPK_DIR"
  start_server "$MPK_DIR/server.log" "${envs[@]}" -- --engine mpk --model "$model" --max-model-len 4096 \
    --mpk-max-batch-size 1 --port "$MPK_PORT" --log-format json
  wait_health "$MPK_PORT" || { tail -n 5 "$MPK_DIR/server.log"; return 1; }
  [ $DRY = 1 ] || nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv > "$MPK_DIR/mem-after-load.csv"
  curl -sf --noproxy '*' "http://127.0.0.1:$MPK_PORT/generate" -H 'X-Request-Id: v41-mpk-first' -H 'Content-Type: application/json' \
    -d '{"input_ids": [0, 100, 200, 300], "sampling": {"max_new_tokens": 32, "temperature": 0}}' > "$MPK_DIR/first.json" \
    || { echo "/generate failed"; return 1; }
  "$PY" -c "import json, sys; n = len(json.load(open(sys.argv[1]))['output_ids']); print('first request:', n, 'output ids'); sys.exit(n != 32)" \
    "$MPK_DIR/first.json" || return 1
  "$PY" scripts/blackbox.py --url "http://127.0.0.1:$MPK_PORT" --timeout 120 | tee "$MPK_DIR/blackbox.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "blackbox failed"; return 1; }
  local lab; lab=$(lab_run lab/configs/s3_mpk.yaml "http://127.0.0.1:$MPK_PORT" "$MPK_DIR/lab" | tail -n1) || return 1
  stop_server  # mpk_kernels is also emitted at shutdown
  "$PY" -m superinfer.logs.run_log collect "$MPK_DIR" "${collect[@]}" --model "$model" --lab "$lab" \
    --server-log "$MPK_DIR/server.log" || return 1
  MPK_ROW=$MPK_DIR
}

ref_row() {
  if [ -z "$REF_URL" ]; then echo "no --ref-url: ref row pending device"; return $NOT_RUN; fi
  # The S3 load (s3_serve.yaml) through lab/backends.py RefBackend: /v1/completions only, no /server_info.
  # The operator starts the reference server on the same checkpoint; its model facts are this session's.
  local model=$MODEL extra=()
  if [ $DRY = 1 ]; then
    # No device: the URL is a CPU stand-in (e.g. --engine stub). It has no checkpoint, so the row borrows the mpk
    # row's synthetic model facts to be comparable, and records device cpu.
    model=$MPK_DIR/checkpoint extra=(--revision synthetic --not-run)
  fi
  mkdir -p "$REF_DIR"
  local lab; lab=$(lab_run lab/configs/s3_serve.yaml "$REF_URL" "$REF_DIR/lab" ref | tail -n1) || return 1
  "$PY" -m superinfer.logs.run_log collect "$REF_DIR" --engine ref --runtime external --model "$model" --gpus 8 \
    --lab "$lab" "${extra[@]}" || return 1
  REF_ROW=$REF_DIR
}

compare() {
  local rc
  "$PY" lab/compare.py --rows deepinfer,mpk,ref "$DI_ROW" "$MPK_ROW" "$REF_ROW" | tee "$SESSION/comparison.txt"
  rc=${PIPESTATUS[0]}
  echo "comparison: $SESSION/comparison.txt"
  [ $rc = 3 ] && return 3  # refused: a setup error, not a verdict
  return 0                 # 0 KEEP or pending device, 1 STOP: both are results
}

echo "run-v41-mpk: commit $SHA$( [ $DRY = 1 ] && echo ' DRY RUN' )  model ${MODEL:-none}  session $SESSION"
step preflight preflight
step deepinfer deepinfer_row
step mpk mpk_row
step ref ref_row
step compare compare
echo "run-v41-mpk: done. rows: deepinfer=$DI_ROW mpk=$MPK_ROW ref=$REF_ROW"
