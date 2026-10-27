#!/usr/bin/env bash
# Black-box gate: public boundaries only (docs/reports/test-reduction.md). One `GATE PASS|FAIL <check>` line per check,
# then `GATE: PASS|FAIL at <sha> in <s> s`; exit 0 only on PASS. Device-free; target under 3 minutes on an idle box.
#   http-contract   scripts/blackbox.py: a real `python -m superinfer.server --engine stub` over HTTP, openapi schemas
#   smoke-*         scripts/black_box_smoke.py serve|short|speculation (SYNTHETIC; no device)
#   eight-dry-run   scripts/bench-eight-w4a8.sh --dry-run verdict
#   single-dry-run  W4A8_DROP_ENGRAM=1 scripts/smoke-w4a8.sh --dry-run verdict
#   pytest          the KEEP tests of docs/reports/artifacts/test-inventory.tsv (scripts and HTTP routes, black-box)
set -uo pipefail
export TMPDIR=${TMPDIR:-/data/tmp}
cd "$(dirname "$0")/.."
PY="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}"
export PY
export RUNS=${RUNS:-$(mktemp -d "$TMPDIR/gate-runs.XXXXXX")}
start=$SECONDS fail=0
run() {
  local name=$1 want=$2; shift 2
  local log="$RUNS/$name.log" t0=$SECONDS rc line
  "$@" > "$log" 2>&1; rc=$?
  line=$(grep -E "$want" "$log" | tail -n 1)
  if [ "$rc" -eq 0 ] && [ -n "$line" ]; then
    echo "GATE PASS $name ($((SECONDS - t0)) s): $line"
  else
    echo "GATE FAIL $name rc=$rc ($((SECONDS - t0)) s): $(tail -n 3 "$log" | tr '\n' ' ' | cut -c1-300)"
    fail=1
  fi
}
run http-contract '^blackbox: [0-9]+ passed, 0 failed' "$PY" scripts/blackbox.py
for s in serve short speculation; do run "smoke-$s" '"expectation": "PASS"' "$PY" scripts/black_box_smoke.py "$s"; done
run eight-dry-run '^BENCH-eight-W4A8: PASS dry-run' bash scripts/bench-eight-w4a8.sh --dry-run
run single-dry-run '^SMOKE-W4A8: (DRY-RUN PASS|REFUSED)' env W4A8_DROP_ENGRAM=1 bash scripts/smoke-w4a8.sh --dry-run
# one pytest process per file, GATE_JOBS at a time (default 6); each file's KEEP tests by node id
pytest_keep() {
  local dir="$RUNS/pytest" rc=0 log
  mkdir -p "$dir"
  awk -F'\t' '$3 == "KEEP" { print $1 "::" $2 }' docs/reports/artifacts/test-inventory.tsv | sort > "$dir/ids"
  cut -d: -f1 "$dir/ids" | uniq | GATE_DIR=$dir xargs -P "${GATE_JOBS:-6}" -I{} bash -c '
    log="$GATE_DIR/$(echo "$1" | tr / _).log"
    grep "^$1::" "$GATE_DIR/ids" | xargs "$PY" -m pytest -q -p no:cacheprovider > "$log" 2>&1 || echo "FAILED $1" >> "$GATE_DIR/failed"' _ {}
  for log in "$dir"/*.log; do tail -n 1 "$log"; done | python3 -c '
import re, sys
n = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
for line in sys.stdin:
    for count, kind in re.findall(r"(\d+) (passed|failed|errors?|skipped)", line):
        n[kind.rstrip("s") if kind.startswith("error") else kind] += int(count)
print("%(passed)d passed, %(failed)d failed, %(error)d errors, %(skipped)d skipped" % n)'
  [ -e "$dir/failed" ] && { cat "$dir/failed"; rc=1; }
  return $rc
}
run pytest ' passed, 0 failed, 0 errors' pytest_keep
echo "GATE: $([ "$fail" = 0 ] && echo PASS || echo FAIL) at $(git rev-parse --short HEAD)$(git status --porcelain --untracked-files=no | grep -q . && echo ' +uncommitted') in $((SECONDS - start)) s (logs $RUNS)"
exit "$fail"
