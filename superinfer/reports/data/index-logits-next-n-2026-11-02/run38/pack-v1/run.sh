#!/usr/bin/env bash
# CLAIMS.md record 1 on 1xH200, inside the pinned vLLM image:
#   bash run.sh [new-output-directory]   measurement (about 3 min)
#   bash run.sh --dry-run                 sums, build, grader self-test only
# No server, no private vLLM: imports the image's vLLM read-only (python -I -B)
# and builds next_n6.cu under a fresh TMPDIR work dir. Exit 0 = valid
# measurement (X1 exact and the mutant caught); the verdict is the last
# "NEXT-N6 VERDICT" line of OUT/slice.log. OUT/PULL_SHA256SUMS lists outputs.
set -uo pipefail
export TMPDIR=${TMPDIR:-/data/tmp} PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p "$TMPDIR"
B=$(cd "$(dirname "$0")" && pwd)
PY=${NEXT_N6_PY:-/usr/bin/python3}
(cd "$B" && sha256sum --quiet -c SHA256SUMS) || { echo "NEXT-N6 VERDICT INVALID: pack sums" >&2; exit 2; }
W=$(mktemp -d "$TMPDIR/next-n6-work.XXXXXX")
export SUPERINFER_INDEX_LOGITS_BUILD=$W/build XDG_CACHE_HOME=$W/cache \
  TRITON_CACHE_DIR=$W/triton VLLM_CACHE_ROOT=$W/vllm SUPERINFER_INDEX_LOGITS_NEXT_N6=1

BUILD="import sys; sys.path.insert(0, '$B'); import next_n6; next_n6._ext(); print('NEXT-N6 BUILD OK')"

if [ "${1:-}" = --dry-run ]; then
  "$PY" -I -B -c "$BUILD" || exit 1
  "$PY" -I -B "$B/grade_next_n6.py" --self-test || exit 1
  echo "NEXT-N6 DRY-RUN PASS"
  exit 0
fi

R=${1:-/workspace/out/next-n6}
[ ! -e "$R" ] || { echo "output directory already exists: $R" >&2; exit 1; }
mkdir -p "$R"; R=$(cd "$R" && pwd)
LOG=$R/slice.log
verdict() { echo "NEXT-N6 VERDICT $1" | tee -a "$LOG"; exit "$2"; }
# shellcheck disable=SC2329  # invoked by the EXIT trap
finish() {
  local rc=$?
  trap - EXIT
  echo "NEXT-N6 run.sh exit=$rc" >> "$LOG"
  # shellcheck disable=SC2094
  (cd "$R" && find . -type f ! -name PULL_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > PULL_SHA256SUMS)
  exit "$rc"
}
trap finish EXIT

cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES%%,*}" | tr -d ' ')
[ "$cap" = 9.0 ] || verdict "SKIPPED: compute capability $cap, not SM90" 1
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || verdict "SKIPPED: GPU busy at start" 1
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv > "$R/gpu.txt" 2>&1

timeout --kill-after=10s 300 "$PY" -I -B -c "$BUILD" > "$R/build.log" 2>&1 \
  || verdict "INVALID: build failed (build.log)" 1
timeout --kill-after=10s 600 "$PY" -I -B "$B/bench_next_n6.py" "$R/main" > "$R/main.log" 2>&1
main_rc=$?
grep -E '^(MEASURED|NEXT-N6)' "$R/main.log" >> "$LOG"
timeout --kill-after=10s 120 "$PY" -I -B "$B/bench_next_n6.py" "$R/mutant" --mutant --lens 76000 --samples 20 \
  > "$R/mutant.log" 2>&1
mut_rc=$?
grep -E '^NEXT-N6' "$R/mutant.log" | sed 's/^/mutant: /' >> "$LOG"
[ -s "$R/main/points.jsonl" ] || verdict "INVALID: no points (main rc=$main_rc, main.log)" 1
if [ "$mut_rc" != 1 ] || ! grep -q 'X1 FAIL' "$R/mutant.log"; then
  verdict "INVALID: mutant not caught (rc=$mut_rc)" 1
fi
"$PY" -I -B "$B/grade_next_n6.py" "$R/main/points.jsonl" > "$R/grade.txt" 2>&1
cat "$R/grade.txt" >> "$LOG"
line=$(tail -1 "$R/grade.txt")
case "$line" in
  "VERDICT "*) verdict "${line#VERDICT }" 0 ;;
  *) verdict "$line" 1 ;;
esac
