#!/usr/bin/env bash
# The device profile of one short world-4 launch, on the node after node-run.sh's setup (one command, about 20 min:
# run 2 loaded in 374-389 s and compiled in 295 s before its first token):
#
#   bash scripts/node-profile.sh
#
# One profiling build (MPK_PROFILE=1: -DMPK_ENABLE_PROFILING) runs prompt 64 + out 32 for BENCH_WARMUP [1] + BENCH_REPS
# [2] launches; wire.WiredKernel records every other launch (off, on, off, ...), so the profiler's own cost is the
# difference of their ms per position. superinfer.mpk.adapters.mirage.mpk_profile then decodes each rank's last
# recorded launch: per-iteration wall time, the critical path (exec, queue, latency) and its top op kinds, the
# per-layer budget. REL / RANK_CACHE / MODEL_DIR as node-run.sh; MPK_PROFILE_MB [2048] sizes the buffer (about 1 MB
# per iteration per rank; a full buffer stops recording); PROFILE_CAP_MIN [25] caps the bench.
# Last line: `MPK-PROFILE: PASS <off> ms off, <on> ms on per position (<+x%>); <rank 0's critical path>; <run dir>`
# or `MPK-PROFILE: FAIL <why>`.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 2
source scripts/node-env.sh
MODEL_DIR=${MODEL_DIR:-/workspace}
export W4A8_LOCAL_DIR=${REL:-$MODEL_DIR/DeepSeek-V4.1-Flash-1017}
RANK_CACHE=${RANK_CACHE:-$MODEL_DIR/rank-cache}
export W4A8_DROP_ENGRAM=${W4A8_DROP_ENGRAM:-1} MPK_PROFILE=1 MPK_PROFILE_MB=${MPK_PROFILE_MB:-2048}
export BENCH_PROMPT=64 BENCH_OUT=32 BENCH_WARMUP=${BENCH_WARMUP:-1} BENCH_REPS=${BENCH_REPS:-2}
export RUNS=${NODE_RUNS:-$REPO/lab/runs}/node-profile-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$RUNS" || { echo "MPK-PROFILE: FAIL cannot create $RUNS"; exit 1; }
fail() { echo "MPK-PROFILE: FAIL $*"; exit 1; }

timeout --signal=INT --kill-after=60 "${PROFILE_CAP_MIN:-25}m" \
  bash scripts/bench-eight-w4a8.sh --world 4 --model "$RANK_CACHE" > "$RUNS/bench.txt" 2>&1
rc=$?
bench=$(ls -d "$RUNS"/bench-eight-w4a8-* 2>/dev/null | tail -n 1)
[[ -n "$bench" ]] || fail "no bench directory in $RUNS (exit $rc; $RUNS/bench.txt)"
# "MPK-PROFILE launch N rank 0 recording on|off: P positions in S s, X ms per position", rank 0's medians
read -r off on < <(grep -h "^MPK-PROFILE launch [0-9]* rank 0 recording" "$bench"/rank-0.stdout 2>/dev/null | "$PY" -c '
import re, statistics, sys
ms = {"off": [], "on": []}
for line in sys.stdin:
    m = re.search(r"recording (on|off): .* ([0-9.]+) ms per position", line)
    if m:
        ms[m[1]].append(float(m[2]))
print(*(f"{statistics.median(ms[k]):.3f}" if ms[k] else "-" for k in ("off", "on")))')
[[ "${off:--}" != - && "${on:--}" != - ]] \
  || fail "no recording off/on launch pair in $bench/rank-0.stdout (bench exit $rc; $RUNS/bench.txt)"
"$PY" -m superinfer.mpk.adapters.mirage.mpk_profile "$bench" > "$RUNS/profile.txt" 2>&1
last=$(tail -n 1 "$RUNS/profile.txt")
[[ "$last" == "MPK-PROFILE: PASS"* ]] || fail "decode: ${last:-no output} ($RUNS/profile.txt)"
path=$(grep -m 1 "^MPK-PROFILE rank 0: median iteration" "$RUNS/profile.txt" | sed 's/^MPK-PROFILE rank 0: //')
cost=$("$PY" -c "print(f'{100 * ($on - $off) / $off:+.1f}%')")
echo "MPK-PROFILE: PASS $off ms off, $on ms on per position ($cost); rank 0 $path; $RUNS"
