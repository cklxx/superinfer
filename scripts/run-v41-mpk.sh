#!/usr/bin/env bash
# The one command for a V4.1-on-MPK node session (operator sheet: docs/mpk-v41-run.md; contract: its §10 I-6).
#
#   scripts/run-v41-mpk.sh <model-dir> [--ref-url URL]     # on the 8xH200 node
#   scripts/run-v41-mpk.sh [<model-dir>] --dry-run         # no GPU
#   scripts/run-v41-mpk.sh --smoke                         # T6: 1 GPU, superinfer.mpk.adapters.mirage.wire --smoke, 8 tokens
#   ... --after-fix COMMIT                                  # lifts a stop rule once COMMIT (in HEAD) fixes its cause
#   ... --drop-engram-layers 1,14                           # explicit subset, audited by table and rank before loading
#
# Before anything runs, `lab/optimise.py ledger-check` refuses (exit 3, naming the rule) a smoke or full run when
# (a) the last two smoke rows failed with the same line, (b) the last full run failed before /health, or (c) the
# last two `lab/optimise.py judge` rows were REVERT. Every run, whatever ends it, appends one row to
# lab/runs/ledger.jsonl: stamp, kind, commit, step reached, failed step and line, GPU-min charged at the caps, verdict.
#
# Steps, in order, stopping at the first that fails:
#   preflight   venv, Engram plan refusal, clean tree, checkpoint, ports free, then H200 inventory
#               smoke: generate the synthetic checkpoint, audit Engram/head plan and weight budget, import native
#               Mirage and check tools before the first device query (1 H200 for smoke, 8 for full)
#   deepinfer   DeepInfer server --ep 8 (8 GPUs), lab/run.py lab/configs/s3_serve.yaml, stop, collect
#   mpk         the planned device weight bytes against MPK_WEIGHT_BUDGET_GB (refused above it, before anything loads),
#               MPK server on GPU 0, wait /health, scripts/blackbox.py, lab/run.py lab/configs/s3_mpk.yaml, stop, collect
#   ref         the same load against --ref-url (an OpenAI-compatible vLLM/SGLang server), lab --backend ref
#   compare     lab/compare.py --rows deepinfer,mpk,ref
# Each prints `STEP <name> exit=<n> <s>s PASS|FAIL`. Every log stays under lab/runs/ (gitignored):
#   lab/runs/v41-mpk-<stamp>-<sha7>/     session.log, comparison.txt
#   lab/runs/<engine>-<stamp>-<sha7>/    run.jsonl, server.log, lab output, summary.json, records.jsonl
#
# --dry-run: steps deepinfer and ref are `pending device` (their commands are printed, not run). Step mpk runs on
# the CPU adapter (real torch maths) against a tiny 4-layer synthetic checkpoint generated into its run directory;
# until MPKWEIGHT
# (superinfer.mpk.builders.weights) and MPKBIND (superinfer.mpk.builders.bind) are on this branch it reports
# `FAIL (dependency absent: <module>)`, records a pending run, and the session continues. With --ref-url the ref
# step runs for real against that URL (a CPU stand-in such as `--engine stub` works) and records device cpu.
# Exit 0 when the comparison prints.
#
# Environment: PY (default .venv/bin/python), RUNS (default lab/runs), DEEPINFER_PORT (30000), MPK_PORT (30001),
# HEALTH_TIMEOUT_S (420), LAB_TIMEOUT_S (720), MPK_WEIGHT_BUDGET_GB (66: the G3 fixture's ruled peak at 2048 + 256).

set -uo pipefail

usage() { echo "usage: scripts/run-v41-mpk.sh <model-dir> [--ref-url URL] [--dry-run | --smoke] [--after-fix COMMIT] [--drop-engram-layers [LAYERS]]" >&2; exit 2; }

MODEL="" REF_URL="" DRY=0 SMOKE=0 AFTER_FIX="" DROP_ENGRAM=0 DROP_ENGRAM_LAYERS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --smoke) SMOKE=1 ;;
    --drop-engram-layers)
      DROP_ENGRAM=1
      if [[ ${2:-} =~ ^[0-9,]+$ ]]; then DROP_ENGRAM_LAYERS=$2; shift; fi ;;
    --ref-url) [ $# -ge 2 ] || usage; REF_URL=$2; shift ;;
    --after-fix) [ $# -ge 2 ] || usage; AFTER_FIX=$2; shift ;;
    -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
    -*) usage ;;
    *) [ -z "$MODEL" ] || usage; MODEL=$1 ;;
  esac
  shift
done
[ $((DRY + SMOKE)) -le 1 ] || usage
[ $((DROP_ENGRAM + SMOKE)) -le 1 ] || usage  # the head-only smoke contains no decoder lookups to drop
[ $SMOKE = 0 ] || [ -z "$MODEL$REF_URL" ] || usage  # smoke always generates its own checkpoint; no server/reference
[ $DRY = 1 ] || [ $SMOKE = 1 ] || [ -n "$MODEL" ] || usage
KIND=full; [ $DRY = 1 ] && KIND=dry; [ $SMOKE = 1 ] && KIND=smoke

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
LEDGER=$RUNS/ledger.jsonl
# The ledger itself needs this interpreter. Do not misreport a missing venv as a stop-rule refusal (exit 3).
[ -x "$PY" ] || { echo "no python at $PY (link or create .venv)" >&2; exit 1; }
# T12 stop rules, before anything is spent: lab/optimise.py ledger-check names the rule it enforces.
"$PY" lab/optimise.py ledger-check --kind "$KIND" --ledger "$LEDGER" ${AFTER_FIX:+--after-fix "$AFTER_FIX"}
ledger_rc=$?
[ "$ledger_rc" = 0 ] || exit "$ledger_rc"
mkdir -p "$SESSION" || exit 2
exec > >(tee -a "$SESSION/session.log") 2>&1

SERVER_PID=""
DROPPED_ENGRAM_LAYERS=()
DI_ROW=pending MPK_ROW=pending REF_ROW=pending
STEP_REACHED="" FAILED_STEP="" FAILURE="" VERDICT="" BEFORE_HEALTH=0 GPU_MIN=0
DEVICE_REFUSAL=""

charge() {  # charge <gpus> <minutes>: GPU-minutes by the caps, booked when a step starts
  GPU_MIN=$("$PY" -c "import sys; print(round(float(sys.argv[1]) + int(sys.argv[2]) * float(sys.argv[3]), 2))" "$GPU_MIN" "$1" "$2")
}

ledger_row() {  # one row per run, whatever ended it (lab/optimise.py ledger-add)
  local rc=$1
  [ -n "$VERDICT" ] || { VERDICT=FAIL; FAILED_STEP=${FAILED_STEP:-$STEP_REACHED}; FAILURE=${FAILURE:-"ended before a verdict (exit $rc, signal or interrupt)"}; }
  "$PY" lab/optimise.py ledger-add --ledger "$LEDGER" --kind "$KIND" --stamp "$TAG" --commit "$SHA" \
    --step-reached "$STEP_REACHED" --failed-step "$FAILED_STEP" --failure "$FAILURE" --verdict "$VERDICT" \
    --gpu-min "$GPU_MIN" ${AFTER_FIX:+--after-fix "$AFTER_FIX"} $( [ $BEFORE_HEALTH = 1 ] && echo --before-health ) \
    > /dev/null && echo "ledger: $KIND $VERDICT ${GPU_MIN} GPU-min -> $LEDGER"
}

stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill "$SERVER_PID" 2>/dev/null
  for _ in $(seq 60); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
  kill -9 "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  SERVER_PID=""
}
on_exit() {
  local rc=$?
  stop_server
  ledger_row "$rc"
  # Keep the hardware boundary as the final console/log line, after housekeeping.
  [ -z "$DEVICE_REFUSAL" ] || echo "$DEVICE_REFUSAL"
  return "$rc"
}
trap on_exit EXIT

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
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then BEFORE_HEALTH=1; echo "server exited before /health (see its server.log)"; return 1; fi
    if [ $waited -ge "$HEALTH_TIMEOUT_S" ]; then BEFORE_HEALTH=1; echo "/health not 200 within ${HEALTH_TIMEOUT_S}s"; return 1; fi
    sleep 5; waited=$((waited + 5))
  done
  echo "/health 200 after ~${waited}s"
}

cpu_lab_config() {  # <source> <destination>: keep the load, record the CPU rehearsal's outer time cap
  "$PY" - "$1" "$2" "$LAB_TIMEOUT_S" <<'PY'
import sys
from pathlib import Path
import yaml

source, destination, timeout = sys.argv[1:]
config = yaml.safe_load(Path(source).read_text())
config.setdefault("abort", {})["max_minutes"] = float(timeout) / 60
Path(destination).write_text(yaml.safe_dump(config, sort_keys=False))
PY
}

lab_run() {  # <config> <url> <out> [backend]: the lab run; prints its run directory on the last line
  local config=$1 url=$2 out=$3 backend=${4:-serve} rc
  if [ $DRY = 1 ]; then
    local rehearsal=$SESSION/$(basename "$config")
    cpu_lab_config "$config" "$rehearsal" || return 1
    config=$rehearsal
  fi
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
  STEP_REACHED=$name
  t0=$(date +%s)
  "$fn" > >(tee "$SESSION/step-$name.txt") 2>&1; rc=$?
  wait $! 2>/dev/null  # the tee has flushed the step's output
  stop_server
  if [ $rc = 0 ]; then
    echo "STEP $name exit=0 $(( $(date +%s) - t0 ))s PASS"
  elif [ $rc = $NOT_RUN ]; then
    echo "STEP $name exit=0 $(( $(date +%s) - t0 ))s PASS (not executed: row pending device)"
  elif [ $rc = $DEP_ABSENT ]; then
    echo "STEP $name exit=$rc $(( $(date +%s) - t0 ))s FAIL (dependency absent: $ABSENT); row pending device, continuing"
  elif [ $rc = 3 ]; then
    echo "STEP $name exit=3 $(( $(date +%s) - t0 ))s REFUSED"
    FAILED_STEP=$name VERDICT=REFUSED
    FAILURE=$(grep -v '^[[:space:]]*$' "$SESSION/step-$name.txt" | tail -n1)
    echo "Logs kept: $SESSION and $RUNS/*-$TAG"
    exit 3
  else
    echo "STEP $name exit=$rc $(( $(date +%s) - t0 ))s FAIL"
    FAILED_STEP=$name VERDICT=FAIL
    FAILURE=$(grep -v '^[[:space:]]*$' "$SESSION/step-$name.txt" | tail -n1)
    echo "FAILED at step $name: $FAILURE"
    echo "Logs kept: $SESSION and $RUNS/*-$TAG"
    exit "$rc"
  fi
}

# ------------------------------------------------------------------------------------------------------------------

ports_free() {
  "$PY" - "$DEEPINFER_PORT" "$MPK_PORT" <<'PY'
import socket
import sys

try:
    ports = [int(value) for value in sys.argv[1:]]
    if len(set(ports)) != len(ports) or any(not 1 <= port <= 65535 for port in ports):
        raise ValueError("DEEPINFER_PORT and MPK_PORT must be distinct ports in 1..65535")
except ValueError as exc:
    print(f"ports refused: {exc}")
    sys.exit(1)
for port in ports:
    # Probe the bind the servers need; HTTP reachability misses non-HTTP listeners and can hang.
    with socket.socket() as sock:
        try:
            sock.bind(("0.0.0.0", port))
        except OSError as exc:
            print(f"port {port} is in use or unavailable: {exc}")
            sys.exit(1)
    print(f"port {port} free (TCP bind)")
PY
}

smoke_preflight() {
  local model=$MPK_DIR/checkpoint gxx tool
  for tool in timeout nvcc g++; do
    command -v "$tool" >/dev/null || { echo "smoke prerequisite missing: $tool"; return 1; }
  done
  gxx=$(g++ -dumpversion | cut -d. -f1)
  if [ "$gxx" -gt 14 ] && command -v g++-14 > /dev/null; then
    export NVCC_CCBIN=g++-14
    echo "NVCC_CCBIN=g++-14 (g++ is $gxx)"
  fi
  command -v "${NVCC_CCBIN:-g++}" >/dev/null || { echo "no host compiler: ${NVCC_CCBIN:-g++}"; return 1; }
  echo "smoke tools: timeout, nvcc, host compiler ${NVCC_CCBIN:-g++} available"
  "$PY" - <<'PY' || return 1
import torch
from superinfer.mpk.adapters.mirage.runtime import persistent_kernel
from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu

assert not torch.cuda.is_initialized(), "native import initialized CUDA before the device guard"
print("smoke native Mirage import PASS (CUDA not initialized)")
PY
  mkdir -p "$MPK_DIR" || return 1
  "$PY" -m superinfer.mpk.builders.weights --synthetic "$model" --layers 4 --experts 8 --seed 0 \
    || { echo "synthetic checkpoint failed"; return 1; }
  "$PY" -m superinfer.mpk.adapters.mirage.run_preflight --smoke-checkpoint "$model" \
    --budget-gb "${MPK_WEIGHT_BUDGET_GB:-66}" --record "$SESSION/plan.json"
}

require_h200() {
  local need=$(( SMOKE ? 1 : 8 )) h200 rc
  nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv | tee "$SESSION/gpus.csv"
  rc=${PIPESTATUS[0]}
  if [ "$rc" != 0 ]; then
    DEVICE_REFUSAL="REFUSED device: nvidia-smi exit $rc; need $need H200"
  else
    h200=$(grep -c 'H200' "$SESSION/gpus.csv")
    if [ "$h200" -lt "$need" ]; then
      DEVICE_REFUSAL="REFUSED device: need $need H200, found $h200"
    elif [ "$SMOKE" = 1 ] && ! sed -n '2p' "$SESSION/gpus.csv" | grep -q 'H200'; then
      DEVICE_REFUSAL="REFUSED device: smoke uses CUDA_VISIBLE_DEVICES=0; GPU 0 must be H200"
    fi
  fi
  if [ -n "$DEVICE_REFUSAL" ]; then echo "$DEVICE_REFUSAL"; return 3; fi
  echo "device inventory PASS ($need H200 required)"
}

preflight() {
  [ -x "$PY" ] || { echo "no python at $PY (link or create .venv)"; return 1; }
  "$PY" -c "import httpx, yaml, jsonschema" || { echo "venv lacks httpx/yaml/jsonschema"; return 1; }
  echo "venv PASS ($PY; httpx/yaml/jsonschema)"
  if [ $SMOKE = 0 ]; then
    local engram_args=(--record "$SESSION/plan.json") rc
    if [ $DRY = 1 ]; then engram_args+=(--dry-run); fi
    if [ $DROP_ENGRAM = 1 ]; then
      engram_args+=(--drop-engram-layers)
      if [ -n "$DROP_ENGRAM_LAYERS" ]; then engram_args+=("$DROP_ENGRAM_LAYERS"); fi
    fi
    if [ -n "$MODEL" ]; then
      [ -f "$MODEL/config.json" ] || { echo "no $MODEL/config.json"; return 1; }
      engram_args+=(--config "$MODEL/config.json")
    fi
    "$PY" -m superinfer.mpk.adapters.mirage.run_preflight "${engram_args[@]}"; rc=$?
    [ $rc = 0 ] || return "$rc"
    read -r -a DROPPED_ENGRAM_LAYERS <<< "$("$PY" -c 'import json, sys; print(*json.load(open(sys.argv[1]))["dropped_engram_layers"])' "$SESSION/plan.json")"
  fi
  local dirty; dirty=$(git status --porcelain)
  if [ -n "$dirty" ]; then echo "git tree is dirty:"; echo "$dirty" | head -n5; return 1; fi
  echo "commit $SHA, tree clean"
  if [ $DRY = 1 ]; then echo "dry run: no device checks"; return 0; fi
  if [ $SMOKE = 0 ]; then
    [ -f "$MODEL/config.json" ] || { echo "no $MODEL/config.json"; return 1; }
    sha256sum "$MODEL/config.json" | tee "$SESSION/model-config.sha256"
  fi
  ports_free || return 1
  if [ $SMOKE = 1 ]; then smoke_preflight || return $?; fi
  require_h200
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
  charge 8 $(( (HEALTH_TIMEOUT_S + LAB_TIMEOUT_S) / 60 ))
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
  local model=$MODEL envs=(CUDA_VISIBLE_DEVICES=0) collect=(--engine mpk --gpus 1) subset_args=()
  if [ $DROP_ENGRAM = 1 ]; then
    subset_args+=(--drop-engram-layers)
    if [ -n "$DROP_ENGRAM_LAYERS" ]; then subset_args+=("$DROP_ENGRAM_LAYERS"); fi
  fi
  if [ ${#DROPPED_ENGRAM_LAYERS[@]} -gt 0 ]; then collect+=(--excluded-engram-layers "${DROPPED_ENGRAM_LAYERS[@]}"); fi
  if [ $DRY = 1 ]; then
    local missing=""
    for mod in superinfer.mpk.builders.weights superinfer.mpk.builders.bind; do
      has_module "$mod" || missing="${missing:+$missing, }$mod"
    done
    if [ -n "$missing" ]; then
      echo "the CPU-adapter MPK server cannot start on this branch; recording a pending run"
      "$PY" -m superinfer.logs.run_log collect "$MPK_DIR" "${collect[@]}" --runtime cpu --revision synthetic \
        --config lab/configs/s3_mpk.yaml --not-run || return 1
      MPK_ROW=$MPK_DIR ABSENT=$missing
      return $DEP_ABSENT
    fi
    mkdir -p "$MPK_DIR"
    model=$MPK_DIR/checkpoint
    "$PY" -m superinfer.mpk.builders.weights --synthetic "$model" --layers 4 --tiny \
      || { echo "synthetic checkpoint failed"; return 1; }
    envs+=(SUPERINFER_MPK_RUNTIME=cpu)
    collect+=(--runtime cpu --revision synthetic)
  else
    collect+=(--runtime mirage)
  fi
  mkdir -p "$MPK_DIR"
  # The weights the run will hold on the device, laid out as MirageRuntime loads them (one copy, PlanWeightBuffers)
  # plus the FP8 row-scale expansion; above the budget the step fails here, before the server or a GPU-minute.
  "$PY" -m superinfer.mpk.adapters.mirage.budget "$model" --max-model-len 4096 \
    --budget-gb "${MPK_WEIGHT_BUDGET_GB:-66}" | tee "$MPK_DIR/weight-budget.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || { tail -n 1 "$MPK_DIR/weight-budget.txt"; return 1; }
  [ $DRY = 1 ] || charge 1 $(( (HEALTH_TIMEOUT_S + LAB_TIMEOUT_S) / 60 ))
  start_server "$MPK_DIR/server.log" "${envs[@]}" -- --engine mpk --model "$model" --max-model-len 4096 \
    --mpk-max-batch-size 1 --port "$MPK_PORT" --log-format json "${subset_args[@]}"
  wait_health "$MPK_PORT" || { tail -n 5 "$MPK_DIR/server.log"; return 1; }
  [ $DRY = 1 ] || nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv > "$MPK_DIR/mem-after-load.csv"
  printf '%s\n' '{"input_ids": [0, 100, 200, 300], "sampling": {"max_new_tokens": 32, "temperature": 0}}' \
    > "$MPK_DIR/first.request.json"
  curl -sf --noproxy '*' "http://127.0.0.1:$MPK_PORT/generate" -H 'X-Request-Id: v41-mpk-first' -H 'Content-Type: application/json' \
    --data-binary "@$MPK_DIR/first.request.json" > "$MPK_DIR/first.json" \
    || { echo "/generate failed"; return 1; }
  "$PY" -c "import json, sys; n = len(json.load(open(sys.argv[1]))['output_ids']); print('first request:', n, 'output ids'); sys.exit(n != 32)" \
    "$MPK_DIR/first.json" || return 1
  if [ $DRY = 1 ]; then
    "$PY" - "$MPK_DIR" "$MPK_PORT" <<'PY' || return 1
import json
import sys
from pathlib import Path

import httpx

directory, port = Path(sys.argv[1]), sys.argv[2]
first_body = json.loads((directory / "first.request.json").read_text())
second_body = {**first_body, "input_ids": [9]}
(directory / "second.request.json").write_text(json.dumps(second_body) + "\n")
response = httpx.post(f"http://127.0.0.1:{port}/generate", json=second_body,
                      headers={"X-Request-Id": "v41-mpk-second"}, timeout=120, trust_env=False)
response.raise_for_status()
(directory / "second.json").write_text(json.dumps(response.json()) + "\n")
outputs = [json.loads((directory / name).read_text())["output_ids"] for name in ("first.json", "second.json")]
for index, (body, ids) in enumerate(zip((first_body, second_body), outputs, strict=True), 1):
    print(f"request {index} body: {json.dumps(body)}", flush=True)
    print(f"request {index} output_ids: {json.dumps(ids)}", flush=True)
assert all(len(ids) == 32 for ids in outputs), outputs
assert outputs[0] != outputs[1], "CPU rehearsal returned identical IDs for different prompts"
print("two-prompt HTTP check: PASS", flush=True)
PY
  fi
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
  [ $DRY = 1 ] || charge 8 $(( LAB_TIMEOUT_S / 60 ))  # the reference server holds the node while it is measured
  local lab; lab=$(lab_run lab/configs/s3_serve.yaml "$REF_URL" "$REF_DIR/lab" ref | tail -n1) || return 1
  "$PY" -m superinfer.logs.run_log collect "$REF_DIR" --engine ref --runtime external --model "$model" --gpus 8 \
    --lab "$lab" "${extra[@]}" || return 1
  REF_ROW=$REF_DIR
}

compare() {
  local rc
  "$PY" lab/compare.py --rows deepinfer,mpk,ref "$DI_ROW" "$MPK_ROW" "$REF_ROW" | tee "$SESSION/comparison.txt" \
    | sed '/^ENGRAM-FREE SUBSET:/d'  # already printed once in this session's preflight
  rc=${PIPESTATUS[0]}
  echo "comparison: $SESSION/comparison.txt"
  [ $rc = 3 ] && return 3  # refused: a setup error, not a verdict
  return 0                 # 0 KEEP or pending device, 1 STOP: both are results
}

smoke() {  # T6 on lead3: MPKWIRE's head-only smoke, 1 GPU, a 4-layer synthetic checkpoint, 8 tokens, cap 5 min
  # The full 4-layer plan refuses at bind (unwired op kinds), so it cannot pass a served smoke. The wire smoke shows
  # that refusal, then launches the head-only subplan through bind_runtime(device="mirage") and checks the ids
  # against an fp32 reference (docs/boot-execution.md §B).
  local model=$MPK_DIR/checkpoint rc
  # All device-free preparation ran in preflight; charge only when the device step is about to begin.
  charge 1 5
  CUDA_VISIBLE_DEVICES=0 timeout 5m "$PY" -m superinfer.mpk.adapters.mirage.wire --smoke "$model" --tokens 8 2>&1 \
    | tee "$MPK_DIR/smoke.txt"
  rc=${PIPESTATUS[0]}
  local missing=""
  grep -q '^SMOKE runtime mirage$' "$MPK_DIR/smoke.txt" || missing="$missing 'SMOKE runtime mirage'"
  grep -q '^SMOKE PASS$' "$MPK_DIR/smoke.txt" || missing="$missing 'SMOKE PASS'"
  grep -Eq '^SMOKE launches 2( |$)' "$MPK_DIR/smoke.txt" || missing="$missing 'SMOKE launches 2'"
  if [ $rc = 0 ] && [ -z "$missing" ]; then MPK_ROW=$MPK_DIR; return 0; fi
  # The ledger's failure line (rule (a) compares it): the first real cause. The full plan's refusal is expected
  # and the other SMOKE lines are informational, so they are not causes.
  # Most specific first: an exception line (a bare "Traceback" header is the same for every crash), a wrong runtime,
  # SMOKE FAIL, any error line, then the Traceback header.
  local cause="" pattern
  for pattern in '^[A-Za-z_.]+(Error|Exception)\b' '^SMOKE runtime ' '^SMOKE FAIL' '[Ee]rror' 'Traceback'; do
    cause=$(grep -E "$pattern" "$MPK_DIR/smoke.txt" | grep -v -e '^SMOKE full plan' -e '^SMOKE runtime mirage$' | head -n1)
    [ -n "$cause" ] && break
  done
  echo "smoke: exit $rc, missing:${missing:- none}"
  echo "${cause:-smoke exit $rc, missing:$missing}"
  return 1
}

echo "run-v41-mpk: commit $SHA  $KIND run  model ${MODEL:-none}  session $SESSION${AFTER_FIX:+  after fix $AFTER_FIX}"
step preflight preflight
if [ $SMOKE = 1 ]; then
  step smoke smoke
  VERDICT=PASS
  echo "run-v41-mpk: smoke passed: $MPK_DIR/smoke.txt"
  exit 0
fi
step deepinfer deepinfer_row
step mpk mpk_row
step ref ref_row
step compare compare
VERDICT=$(sed -n 's/^VERDICT: \([A-Za-z ]*\).*/\1/p' "$SESSION/comparison.txt" | tail -n1 | sed 's/ *$//')
VERDICT=${VERDICT:-PASS}
echo "run-v41-mpk: done. rows: deepinfer=$DI_ROW mpk=$MPK_ROW ref=$REF_ROW"
