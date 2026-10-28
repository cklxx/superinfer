#!/usr/bin/env bash
# The CPU-only act_quant experiment (scripts/cpu_act_quant.py) on the reference-check cuts, without and with the
# reference's activation quant side by side (THREADS/2 torch threads each):
#   scripts/cpu-act-quant.sh            # the newest L2-P64-* run in RUNS, then L4-P1100-* if its estimate fits
# With KV_FP4=1 (the default) the L4 pair runs again with the reference's compressed-KV FP4 (SI_CPU_KV_FP4=1, L4-kv-*;
# the L2 cut has no compressed layers).
# The L4 estimate is the L2 per-row time x 2 (layers) x 1.5 (the compressed layers' extra work) x its rows; it runs when
# that is at most LIMIT_MIN, or with FORCE_L4=1. Writes OUT/L<N>[-kv]-aq<0|1>.json and .log; the last lines are the runs'
# CPU-ACT-QUANT summaries.
# REL [/workspace/DeepSeek-V4.1-Flash-1017]; RUNS [/workspace/ref-check/runs]; OUT [$RUNS/act-quant-<time>];
# THREADS [nproc]; WORLD [4]; LIMIT_MIN [60]; KV_FP4 [1]; PY [.venv/bin/python].
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 2
REL=${REL:-/workspace/DeepSeek-V4.1-Flash-1017}
RUNS=${RUNS:-/workspace/ref-check/runs}
OUT=${OUT:-$RUNS/act-quant-$(date -u +%Y%m%dT%H%M%SZ)}
THREADS=${THREADS:-$(nproc)}
WORLD=${WORLD:-4}
LIMIT_MIN=${LIMIT_MIN:-60}
KV_FP4=${KV_FP4:-1}
PY=${PY:-.venv/bin/python}
mkdir -p "$OUT" || exit 2

pair() {  # $1 the run dir, $2 the label, $3 SI_CPU_KV_FP4 [0]: without and with act_quant, at once
  local run=$1 label=$2 kv=${3:-0} pids=() rc=0
  for aq in 0 1; do
    SI_CPU_ACT_QUANT=$aq SI_CPU_KV_FP4=$kv PYTHONPATH=$ROOT "$PY" scripts/cpu_act_quant.py "$REL" "$run" "$OUT/$label-aq$aq.json" \
      --world "$WORLD" --threads $((THREADS / 2)) >"$OUT/$label-aq$aq.log" 2>&1 &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
  for aq in 0 1; do tail -n 1 "$OUT/$label-aq$aq.log"; done
  return $rc
}

l2=$(ls -d "$RUNS"/L2-P64-* 2>/dev/null | sort | tail -n 1)
l4=$(ls -d "$RUNS"/L4-P1100-* 2>/dev/null | sort | tail -n 1)
[ -n "$l2" ] || { echo "CPU-ACT-QUANT: FAIL no L2-P64-* run in $RUNS"; exit 1; }
pair "$l2" L2 || { echo "CPU-ACT-QUANT: FAIL L2 (logs in $OUT)"; exit 1; }
[ -n "$l4" ] || { echo "CPU-ACT-QUANT: no L4-P1100-* run in $RUNS, L2 only"; exit 0; }
est=$("$PY" -c "
import json, sys
a = json.load(open(sys.argv[1])); r = json.load(open(sys.argv[2]))
rows = len(r['prompt']) + len(r['steps']) - 1
per = max(a['wall_s'] / (a['prompt'] + len(a['steps']) - 1), 0)
print(round((a['load_s'] * 2 + per * 2 * 1.5 * rows) / 60))" "$OUT/L2-aq0.json" "$l4/reference.json")
echo "CPU-ACT-QUANT: L4 estimate ${est} min (limit $LIMIT_MIN)"
if [ "$est" -le "$LIMIT_MIN" ] || [ "${FORCE_L4:-0}" = 1 ]; then
  pair "$l4" L4 || { echo "CPU-ACT-QUANT: FAIL L4 (logs in $OUT)"; exit 1; }
  if [ "$KV_FP4" = 1 ]; then
    pair "$l4" L4-kv 1 || { echo "CPU-ACT-QUANT: FAIL L4-kv (logs in $OUT)"; exit 1; }
  fi
else
  echo "CPU-ACT-QUANT: L4 skipped, over the limit (FORCE_L4=1 runs it)"
fi
