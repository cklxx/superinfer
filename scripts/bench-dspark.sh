#!/usr/bin/env bash
# CPU rehearsal: scripts/bench-dspark.sh --dry-run
# Recorded device steps: scripts/bench-dspark.sh --observations steps.json
# Protocol and reporting live beside single_card.py, in dspark_bench.py.
# PY, RUNS and DSPARK_CAP_MIN have the same roles as in smoke-w4a8.sh.
set -uo pipefail
if [ -d /data ]; then export TMPDIR=/data/tmp; else export TMPDIR=${TMPDIR:-/workspace/tmp}; fi  # a node has no /data
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 1
PY=${PY:-$ROOT/.venv/bin/python}
RUNS=${RUNS:-$ROOT/lab/runs}
OUT=$(mktemp -d "$RUNS/bench-dspark-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX" 2>/dev/null) || {
  mkdir -p "$RUNS" && OUT=$(mktemp -d "$RUNS/bench-dspark-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX") || {
    echo 'DSPARK-BENCH: FAIL cannot create the run directory'; exit 1;
  }
}
CONSOLE=$OUT/console.txt
fail() { echo "DSPARK-BENCH: FAIL $*" | tee -a "$CONSOLE"; }
for sig in INT TERM HUP; do
  trap "fail 'interrupted by SIG$sig'; exit 1" "$sig"
done
echo "bench-dspark: logs $OUT" >&2
# This entry point is CPU only, including report reduction; it never discovers or launches a card.
CUDA_VISIBLE_DEVICES='' timeout --signal=TERM --kill-after=10 "${DSPARK_CAP_MIN:-90}m" \
  "$PY" -m superinfer.mpk.adapters.mirage.dspark_bench --report "$OUT/report.jsonl" "$@" 2>&1 | tee "$CONSOLE"
rc=${PIPESTATUS[0]}
last=$(tail -n1 "$CONSOLE")
if [[ "$last" == 'DSPARK-BENCH: FAIL '* ]]; then exit 1; fi
if [ "$rc" != 0 ]; then
  fail "benchmark process exited $rc"
  exit 1
fi
if [[ "$last" != 'DSPARK-BENCH: PASS '* ]]; then
  fail 'benchmark process did not produce a verdict'
  exit 1
fi
