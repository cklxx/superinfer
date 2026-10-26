#!/usr/bin/env bash
# CPU: scripts/bench-eight-w4a8.sh --dry-run
# Fetch just one rank: scripts/bench-eight-w4a8.sh --fetch-only --rank 0 --model DIR
# Full Engram is currently refused by the adapter. W4A8_DROP_ENGRAM=1 selects
# the existing explicitly reduced scope; inspect plan.json for omitted features.
# HF_ENDPOINT, HTTPS_PROXY, HF_TOKEN are inherited. No proxy credentials are logged.
# Node: scripts/bench-eight-w4a8.sh --model /workspace/w4a8-eight
set -euo pipefail
trap 'rc=$?; if [ "$rc" -ne 0 ]; then echo "BENCH-eight-W4A8: FAIL shell setup exited $rc"; fi' EXIT
export TMPDIR=/workspace/tmp
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
exec "${PY:-$ROOT/.venv/bin/python}" -m scripts.bench_eight_w4a8 "$@"
