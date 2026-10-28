#!/usr/bin/env bash
# The device profile of one short world-4 launch, on the node after node-run.sh's setup (one command, about 20 min:
# run 2 loaded in 374-389 s and compiled in 295 s before its first token):
#
#   bash scripts/node-profile.sh
#   bash scripts/node-profile.sh --dspark   # the DSpark step graph instead (node-dspark.sh, DSPARK_BASE=0)
#   bash scripts/node-profile.sh --launch-cost rank-0.stdout  # CPU replay of off/on medians; no node work
#
# One profiling build (MPK_PROFILE=1: -DMPK_ENABLE_PROFILING) runs prompt 64 + out 32 for BENCH_WARMUP [1] + BENCH_REPS
# [2] launches; wire.WiredKernel records every other launch (off, on, off, ...). Launch 0 is warm-up and excluded
# from both medians; at least one later off and on launch is required. The profiler's own cost is the
# difference of their ms per position. superinfer.mpk.adapters.mirage.mpk_profile then decodes each rank's last
# recorded launch: per-iteration wall time, the critical path (exec, queue, latency) and its top op kinds, every
# kind's medians over the iterations (exec per task, per iteration, on the path; `kind <name> x<n>: ...`), the
# per-layer budget. REL / RANK_CACHE / MODEL_DIR as node-run.sh; MPK_PROFILE_MB [2048] sizes the buffer (about 1 MB
# per iteration per rank; a full buffer stops recording); PROFILE_CAP_MIN [25] caps the bench.
# Rank 0's raw profile goes to the run dir as raw-rank0.tar.zst (.tar.gz without zstd) for an offline replay
# (event_audit / mpk_profile on the desktop): task_graph_rank0.json and profile_rank0.bin cut to its written entries
# (plus one zero row a worker, so a decoder does not read the cut as a full buffer); node-collect leaves the full
# profile_rank<N>.bin buffers out. `MPK-PROFILE raw: <file> <bytes> <md5>` before the last line.
# Last line: `MPK-PROFILE: PASS <off> ms off, <on> ms on per position (<+x%>); <rank 0's critical path>; <run dir>`
# or `MPK-PROFILE: FAIL <why>`.
# --dspark profiles the DSpark step graph the same way: node-dspark.sh with DSPARK_BASE=0 and DSPARK_OUT [64] on its
# prompts, one launch a prompt, so prompts 2, 4, 6 are recorded (its run dir, the rank logs and the kernel dirs, under
# <run dir>); an "iteration" is then one verify-and-draft pass. Its lines read `MPK-PROFILE dspark: ...`.
# PROFILE_TAG=<name> names a variant the same way (`MPK-PROFILE <name>: ...`, node-<name>-profile-<time>): the env it
# runs under is the variant, e.g. MPK_NEXT_PREFETCH=1 PROFILE_TAG=prefetch. The PASS line is kept as <run dir>/verdict.txt.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 2
source scripts/node-env.sh
launch_cost() {  # rank-0.stdout -> off on cost; launch 0 never contributes
  "$PY" - "$1" <<'PY'
import math, re, statistics, sys
from pathlib import Path
try:
    ms = {"off": [], "on": []}
    for line in Path(sys.argv[1]).read_text().splitlines():
        m = re.search(r"^MPK-PROFILE launch ([0-9]+) rank 0 recording (on|off): .* ([0-9.]+) ms per position", line)
        if m and int(m[1]) > 0:
            value = float(m[3])
            if not math.isfinite(value) or value <= 0:
                raise ValueError("non-positive or non-finite launch duration")
            ms[m[2]].append(value)
    if not all(ms.values()):
        raise ValueError("no warm recording off/on launch pair after excluding launch 0")
    off, on = (statistics.median(ms[k]) for k in ("off", "on"))
    print(f"{off:.3f} {on:.3f} {100 * (on - off) / off:+.1f}%")
except (OSError, ValueError) as exc:
    print(str(exc), file=sys.stderr)
    sys.exit(1)
PY
}
# CPU replay of the exact launch medians used below; no benchmark, MPI or GPU.
if [[ "${1:-}" == --launch-cost ]]; then
  [[ $# -eq 2 ]] || { echo "usage: $0 --launch-cost rank-0.stdout" >&2; exit 2; }
  values=$(launch_cost "$2") || { echo "MPK-PROFILE-COST: FAIL $2"; exit 1; }
  read -r off on cost <<< "$values"
  echo "MPK-PROFILE-COST: PASS $off ms off, $on ms on per position ($cost); excluding launch 0"
  exit 0
fi
DSPARK=0
case "${1:-}" in --dspark) DSPARK=1 ;; "") ;; *) echo "usage: $0 [--dspark]" >&2; exit 2 ;; esac
NAME=$( ((DSPARK)) && echo dspark || echo "${PROFILE_TAG:-}")  # PROFILE_TAG: a variant's name (MPK_NEXT_PREFETCH=1: prefetch)
TAG=MPK-PROFILE${NAME:+ $NAME}
MODEL_DIR=${MODEL_DIR:-/workspace}
export W4A8_LOCAL_DIR=${REL:-$MODEL_DIR/DeepSeek-V4.1-Flash-1017}
RANK_CACHE=${RANK_CACHE:-$MODEL_DIR/rank-cache}
export W4A8_DROP_ENGRAM=${W4A8_DROP_ENGRAM:-1} MPK_PROFILE=1 MPK_PROFILE_MB=${MPK_PROFILE_MB:-2048}
export BENCH_PROMPT=64 BENCH_OUT=32 BENCH_WARMUP=${BENCH_WARMUP:-1} BENCH_REPS=${BENCH_REPS:-2}
export RUNS=${NODE_RUNS:-$REPO/lab/runs}/node-${NAME:+$NAME-}profile-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$RUNS" || { echo "$TAG: FAIL cannot create $RUNS"; exit 1; }
fail() { echo "$TAG: FAIL $*"; exit 1; }

if ((DSPARK)); then  # node-dspark.sh caps itself (DSPARK_CAP_MIN), and prints its verdict when capped
  NODE_RUNS=$RUNS DSPARK_BASE=0 DSPARK_OUT=${DSPARK_OUT:-64} \
    DSPARK_CAP_MIN=${PROFILE_CAP_MIN:-25} bash scripts/node-dspark.sh > "$RUNS/bench.txt" 2>&1
  rc=$?
  bench=$RUNS  # the launch logs (node-dspark-*/rank-<r>.stdout) and the kernel dirs both sit under it
else
  timeout --signal=INT --kill-after=60 "${PROFILE_CAP_MIN:-25}m" \
    bash scripts/bench-eight-w4a8.sh --world 4 --model "$RANK_CACHE" > "$RUNS/bench.txt" 2>&1
  rc=$?
  bench=$(ls -d "$RUNS"/bench-eight-w4a8-* 2>/dev/null | tail -n 1)
fi
[[ -n "$bench" ]] || fail "no bench directory in $RUNS (exit $rc; $RUNS/bench.txt)"
rank0=$(find "$bench" -name rank-0.stdout 2>/dev/null | sort | tail -n 1)
values=$(launch_cost "${rank0:-$bench/rank-0.stdout}") \
  || fail "no valid warm recording off/on launch pair in ${rank0:-$bench/rank-0.stdout} (exit $rc; $RUNS/bench.txt)"
read -r off on cost <<< "$values"
"$PY" -m superinfer.mpk.adapters.mirage.mpk_profile "$bench" > "$RUNS/profile.txt" 2>&1
last=$(tail -n 1 "$RUNS/profile.txt")
[[ "$last" == "MPK-PROFILE: PASS"* ]] || fail "decode: ${last:-no output} ($RUNS/profile.txt)"
path=$(grep -m 1 "^MPK-PROFILE rank 0: median iteration" "$RUNS/profile.txt" | sed 's/^MPK-PROFILE rank 0: //')
graph=$(find "$bench" -name task_graph_rank0.json | head -n 1)
if [[ -n "$graph" && -f "${graph%/*}/profile_rank0.bin" ]]; then
  raw=$RUNS/raw-rank0 && rm -rf "$raw" && mkdir -p "$raw" && cp "$graph" "$raw/" && "$PY" - "${graph%/*}" "$raw" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
buf = np.memmap(src / "profile_rank0.bin", dtype=np.uint64, mode="r")
workers = int(json.loads((src / "profile_rank0.json").read_text()).get("workers", 128)) \
    if (src / "profile_rank0.json").exists() else 128
used, step = 0, 1 << 24  # the last written entry, scanning back a chunk at a time
for end in range(len(buf), 0, -step):
    nz = np.flatnonzero(buf[max(0, end - step):end])
    if len(nz):
        used = max(0, end - step) + int(nz[-1]) + 1
        break
row = 2 * workers  # one entry a worker and a scheduler group per row (mpk_profile.worker_records)
keep = min(len(buf), (-(-used // row) + 1) * row)
np.asarray(buf[:keep]).tofile(dst / "profile_rank0.bin")
for extra in src.glob("profile_rank0.json"):
    (dst / extra.name).write_bytes(extra.read_bytes())
PY
  if [ ! -s "$raw/profile_rank0.bin" ]; then echo "$TAG raw: FAIL could not cut ${graph%/*}/profile_rank0.bin"
  elif command -v zstd > /dev/null; then out=$RUNS/raw-rank0.tar.zst; tar -C "$RUNS" -I 'zstd -10 -T0' -cf "$out" raw-rank0
  else out=$RUNS/raw-rank0.tar.gz; tar -C "$RUNS" -czf "$out" raw-rank0; fi && rm -rf "$raw" &&
    echo "$TAG raw: $out $(stat -c %s "$out") $(md5sum "$out" | cut -d' ' -f1)"
else
  echo "$TAG raw: none (no task_graph_rank0.json with a profile_rank0.bin under $bench)"
fi
echo "$TAG: PASS $off ms off, $on ms on per position ($cost); rank 0 $path; $RUNS" | tee "$RUNS/verdict.txt"
