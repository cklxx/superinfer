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
# SMOKE-W4A8: PASS ... | SMOKE-W4A8: DRY-RUN PASS ... | SMOKE-W4A8: REFUSED <what goes unmeasured> |
# SMOKE-W4A8: FAIL <reason>. Exit 0 on PASS and on REFUSED (the wiring refuses part of the model, e.g. the Engram
# lookups; nothing broke), 1 on FAIL.
# Environment: PY (default .venv/bin/python), RUNS (default lab/runs), W4A8_CAP_MIN (default 90: the wall-clock cap;
# reaching it is the verdict "FAIL wall-clock cap ...").
# Whatever ends the run, the last line is a verdict: a crash (CUDA error, out of memory, a native abort), a Python
# exception, a signal to the run or to this script, a nonzero exit or no verdict at all each print
# "SMOKE-W4A8: FAIL <reason>" (tests/mpk/test_smoke_script.py).
set -uo pipefail
KIND=${W4A8_KIND:-smoke}
TAG=${KIND^^}-W4A8
# Cover setup failures too (bad log path, cd, missing utilities, or a shell error).
on_exit() {
  local rc=$? last=""
  if [ "$rc" != 0 ]; then
    if [ -r "${CONSOLE:-}" ]; then last=$(tail -n1 "$CONSOLE"); fi
    if [[ "$last" != "$TAG: FAIL "* ]]; then
      echo "$TAG: FAIL wrapper exited $rc before completing the run"
      if [ -w "${CONSOLE:-}" ]; then echo "$TAG: FAIL wrapper exited $rc before completing the run" >> "$CONSOLE"; fi
    fi
  fi
}
trap on_exit EXIT
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 2
DROP_ENGRAM=${W4A8_DROP_ENGRAM:-0}  # 1 = run the recorded Engram-free subset
export W4A8_DROP_ENGRAM=$DROP_ENGRAM
PY=${PY:-$ROOT/.venv/bin/python}
RUNS=${RUNS:-$ROOT/lab/runs}
SHA=""
if [ -r "$ROOT/SOURCE_REVISION" ]; then IFS= read -r SHA < "$ROOT/SOURCE_REVISION"; fi
if [[ ! "$SHA" =~ ^[0-9a-fA-F]{40}$ ]]; then SHA=$(git rev-parse HEAD 2>/dev/null || true); fi
if [[ ! "$SHA" =~ ^[0-9a-fA-F]{40}$ ]]; then SHA=${SUPERINFER_SOURCE_COMMIT:-unknown}; fi
CAP_MIN=${W4A8_CAP_MIN:-90}  # the whole run, fixture write and compile included: docs/reports/g6-single-card-protocol.md
OUT=$RUNS/$KIND-w4a8-$(date -u +%Y%m%dT%H%M%SZ)-${SHA:0:7}
mkdir -p "$OUT" || exit 2
gxx=$(g++ -dumpversion 2>/dev/null | cut -d. -f1)
if [ -n "$gxx" ] && [ "$gxx" -gt 14 ] && command -v g++-14 > /dev/null; then
  export NVCC_CCBIN=${NVCC_CCBIN:-g++-14}  # nvcc 12.8 rejects gcc 15
fi
TAG=${KIND^^}-W4A8
CONSOLE=$OUT/console.txt
: > "$CONSOLE"
verdict() {  # the one verdict line, always the last line of the console and of stdout
  echo "$TAG: FAIL $*" | tee -a "$CONSOLE"
}
# A signal to this script (Ctrl-C, the node's TERM, a lost session) is a verdict too.
on_signal() { trap - INT TERM HUP; verdict "interrupted by SIG$1 (the run did not finish); see $CONSOLE"; exit 1; }
for sig in INT TERM HUP; do trap "on_signal $sig" "$sig"; done

echo "$KIND-w4a8: commit $SHA, logs $OUT" >&2
T0=$(date +%s)
entry=(-m superinfer.mpk.adapters.mirage.single_card "$KIND")
if [ "$KIND" = bench ]; then entry=(-m scripts.bench_w4a8); fi
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} timeout --signal=INT --kill-after=60 "${CAP_MIN}m" \
  "$PY" "${entry[@]}" --report "$OUT/report.jsonl" "$@" 2>&1 | tee -a "$CONSOLE"
pipe_rc=("${PIPESTATUS[@]}")
rc=${pipe_rc[0]}
if [ "${pipe_rc[1]}" != 0 ]; then
  verdict "console logging failed (tee exit ${pipe_rc[1]}); see $CONSOLE"
  exit 1
fi
ELAPSED=$(( $(date +%s) - T0 ))

# What the run itself said last, if anything, and whether the console shows a crash the run did not report.
said=$(grep -E "^$TAG: (PASS|DRY-RUN PASS|REFUSED|FAIL)( |$)" "$CONSOLE" | tail -n1)
crash=$(grep -m1 -iE 'out of memory|CUDA error|cudaError|illegal (memory|address|instruction)|Segmentation fault|core dumped|Aborted|Killed|terminate called|unspecified launch failure|NCCL error|nvshmem.*(error|fail)' "$CONSOLE")
exc=$(grep -E '^[A-Za-z_][A-Za-z0-9_.]*(Error|Exception|Interrupt)(:|$)' "$CONSOLE" | tail -n1)
reason=""
if [ "$rc" = 124 ] || { [ "$rc" = 137 ] && [ "$ELAPSED" -ge $(( ${CAP_MIN%.*} * 60 )) ]; }; then
  reason="wall-clock cap of $CAP_MIN min reached (W4A8_CAP_MIN)"
elif [ -n "$crash" ] && [[ "$said" != "$TAG: FAIL"* ]]; then
  reason="$crash"
  [[ "$crash" =~ [Oo]ut\ of\ memory ]] && reason="out of memory: $crash"
elif [ "$rc" != 0 ] && [[ "$said" != "$TAG: FAIL"* ]]; then
  if [ "$rc" -gt 128 ]; then
    reason="killed by signal $(( rc - 128 )) ($(kill -l $(( rc - 128 )) 2>/dev/null || echo '?'))${exc:+ after $exc}"
  else
    reason="exit $rc without a verdict${exc:+: $exc}"
  fi
elif [ -z "$said" ]; then
  reason="exit $rc without a verdict line"
fi
if [ -n "$reason" ]; then
  verdict "$reason; see $CONSOLE"
  exit 1
fi
# The run's own verdict stands; make sure it is the last line even if something printed after it.
[ "$(tail -n1 "$CONSOLE")" = "$said" ] || echo "$said" | tee -a "$CONSOLE"
[[ "$said" == "$TAG: FAIL"* ]] && exit 1
exit "$rc"
