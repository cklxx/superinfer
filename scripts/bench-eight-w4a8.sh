#!/usr/bin/env bash
# CPU: scripts/bench-eight-w4a8.sh --dry-run
# Fetch just one rank: scripts/bench-eight-w4a8.sh --fetch-only --rank 0 --model DIR
# Full Engram is currently refused by the adapter. W4A8_DROP_ENGRAM=1 selects
# the existing explicitly reduced scope; inspect plan.json for omitted features.
# W4A8_ENGRAM_HOST=1 (--world 4 only, not with W4A8_DROP_ENGRAM): Engram with its tables in host memory, each rank
# mapping the unsharded tables of W4A8_LOCAL_DIR (one copy per node); the dry run prints the ENGRAM-TABLES bytes.
# HF_ENDPOINT, HTTPS_PROXY, HF_TOKEN are inherited. No proxy credentials are logged.
# Node: W4A8_LOCAL_DIR=/workspace/src scripts/bench-eight-w4a8.sh --model /workspace/rank-cache  (links, 0 B copied)
set -euo pipefail
trap 'rc=$?; if [ "$rc" -ne 0 ]; then echo "BENCH-eight-W4A8: FAIL shell setup exited $rc"; fi' EXIT
if [ -d /data ]; then export TMPDIR=/data/tmp; else export TMPDIR=${TMPDIR:-/workspace/tmp}; fi  # a node has no /data
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
# LAUNCH_CAP_MIN (default 90) caps the whole run, fetch or link included; TERM reaches mpirun through the process
# group, and the wrapper's handler prints "BENCH-eight-W4A8: FAIL InterruptedError: signal 15".
exec timeout --signal=TERM --kill-after=60 "${LAUNCH_CAP_MIN:-90}m" "${PY:-$ROOT/.venv/bin/python}" -m scripts.bench_eight_w4a8 "$@"
