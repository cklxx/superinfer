#!/usr/bin/env bash
# The single-card W4A8 smoke (docs/checklist-w4a8-mpk.md G5/G6): superinfer.mpk.adapters.mirage.single_card on the
# G3 fixture.
#
#   scripts/smoke-w4a8.sh [--fixture DIR]      # one H200: the fixed G6 protocol, REPORT line, one verdict line
#   scripts/smoke-w4a8.sh --dry-run            # no device: the fixture plan on the CPU, the protocol on the CPU runtime
#
# The protocol is fixed in superinfer/mpk/adapters/mirage/single_card.py PROTOCOL: batch 1, in 2048, out 256, greedy,
# 100 warmup, 3 reps; reported: TTFT, ITL p50/p95, tok/s, peak HBM, the first 32 ids, engine, runtime, the plan's dtypes.
# The fixture is written into ~/.cache/superinfer/w4a8-fixture (57.7 GiB) when absent, after the device check.
# Output goes to lab/runs/smoke-w4a8-<stamp>-<sha7>/ (console.txt, report.jsonl). The last line is the verdict:
# SMOKE-W4A8: PASS ... | SMOKE-W4A8: DRY-RUN PASS ... | SMOKE-W4A8: FAIL <reason>. Exit 0 only on PASS.
# Environment: PY (default .venv/bin/python), RUNS (default lab/runs).
set -uo pipefail
KIND=${W4A8_KIND:-smoke}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 2
PY=${PY:-$ROOT/.venv/bin/python}
RUNS=${RUNS:-$ROOT/lab/runs}
SHA=$(git rev-parse HEAD 2>/dev/null || echo nogit)
OUT=$RUNS/$KIND-w4a8-$(date -u +%Y%m%dT%H%M%SZ)-${SHA:0:7}
mkdir -p "$OUT" || exit 2
gxx=$(g++ -dumpversion 2>/dev/null | cut -d. -f1)
if [ -n "$gxx" ] && [ "$gxx" -gt 14 ] && command -v g++-14 > /dev/null; then
  export NVCC_CCBIN=${NVCC_CCBIN:-g++-14}  # nvcc 12.8 rejects gcc 15
fi
echo "$KIND-w4a8: commit $SHA, logs $OUT" >&2
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} "$PY" -m superinfer.mpk.adapters.mirage.single_card "$KIND" --report "$OUT/report.jsonl" "$@" \
  2>&1 | tee "$OUT/console.txt"
exit "${PIPESTATUS[0]}"
