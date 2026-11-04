#!/usr/bin/env bash
# capture.sh OUT_PREFIX SECONDS -- SERVE_CMD...: start SERVE_CMD under `nsys launch` with the L3b
# host-path ranges on (VLLM_NVTX_SCOPES_FOR_PROFILING=1), wait for /health on $PORT (default 8000),
# then record one bounded window when $START_FILE appears (the load driver creates it after warm-up;
# default: right away). Leaves the server running; stop it with `nsys shutdown --session=$SESSION`.
# Export and parse: nsys export --type sqlite OUT_PREFIX.nsys-rep; python -I parse.py OUT_PREFIX.sqlite DIR
set -u
OUT=${1:?usage: capture.sh OUT_PREFIX SECONDS -- SERVE_CMD...} SECS=${2:?} ; shift 2
[ "${1:-}" = -- ] && shift
NSYS=${NSYS:-nsys} SESSION=${SESSION:-l3b} PORT=${PORT:-8000} START_FILE=${START_FILE:-}
"$NSYS" launch --session="$SESSION" --trace=cuda,nvtx,osrt --python-sampling=true --python-sampling-frequency=1000 --cuda-graph-trace=graph \
  --trace-fork-before-exec=true env VLLM_NVTX_SCOPES_FOR_PROFILING=1 "$@" &
until curl -sf "localhost:$PORT/health" >/dev/null; do sleep 2; done
if [ -n "$START_FILE" ]; then until [ -e "$START_FILE" ]; do sleep 1; done; fi
"$NSYS" start --session="$SESSION" --sample=process-tree --cpuctxsw=process-tree -o "$OUT" -f true
sleep "$SECS"
"$NSYS" stop --session="$SESSION"
echo "CAPTURED $OUT.nsys-rep ($SECS s)"
