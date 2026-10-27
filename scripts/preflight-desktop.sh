#!/usr/bin/env bash
# Desktop preflight: everything that must hold before money is spent on STAGE. No device, no rental call.
# One row per check, `OK <name>: ...` or `FAIL <name>: ...`; every row runs; the last line is
# PREFLIGHT-DESKTOP <stage>: PASS | FAIL. Exit 0 only on PASS. One FAIL means: do not rent.
#
#   LAUNCH_BALANCE_USD=<balance> scripts/preflight-desktop.sh single|single-real|eight|dspark
#
# PREFLIGHT_PYTEST (default: the full suite) is the tests row's command; tests override it so they do not recurse.
# LAUNCH_TESTS_FLOOR (default 479) is the fewest passed tests that count as green (the count on 2026-10-27).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
STAGE=${1:-}
case "$STAGE" in single|single-real|eight|dspark) ;; *) echo "usage: $0 single|single-real|eight|dspark" >&2; exit 2 ;; esac
PY="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}"
export TMPDIR="${TMPDIR:-/data/tmp}"
mkdir -p "$TMPDIR"
LOG=$(mktemp -d)
trap 'rm -rf "$LOG"' EXIT
FAIL=0
row() { echo "$1 $2: $3"; [ "$1" = OK ] || FAIL=1; }
# check <name> <expected last-line regex> <command...>: OK when the command exits 0 and its output matches
check() {
  local name=$1 pattern=$2; shift 2
  "$@" > "$LOG/$name" 2>&1
  local rc=$? line
  line=$(grep -E "$pattern" "$LOG/$name" | tail -n1)
  if [ "$rc" = 0 ] && [ -n "$line" ]; then row OK "$name" "$line"
  else row FAIL "$name" "exit $rc; $(tail -n1 "$LOG/$name")"; fi
}

# 1. the tree is committed: the report's commit must name exactly what ran
dirty=$(git status --porcelain --untracked-files=normal | head -n3 | tr '\n' ' ')
if [ -z "$dirty" ]; then row OK tree "clean at $(git rev-parse HEAD)"
else row FAIL tree "uncommitted: ${dirty}— commit, then scripts/package-source.sh"; fi

# 2. the commit is on a remote, so a stranger can fetch the source a report names
remote=$(git branch -r --contains HEAD 2>/dev/null | head -n1 | tr -d ' ')
if [ -n "$remote" ]; then row OK pushed "HEAD is on $remote"
else row FAIL pushed "HEAD $(git rev-parse --short HEAD) is on no remote branch — git push"; fi

# 3. no other measurement holds main
if git cat-file -e "${LAUNCH_MAIN:-main}:FREEZE" 2>/dev/null; then
  row FAIL freeze "$(git show "${LAUNCH_MAIN:-main}:FREEZE" | head -n1) — wait for its MEASURED commit, or end it"
else row OK freeze "no FREEZE on ${LAUNCH_MAIN:-main}"; fi

# 4. the tests, with a floor on the passed count (a skip guard reverted shows up as fewer passed or as failed)
if [ -n "${PREFLIGHT_PYTEST:-}" ]; then bash -c "$PREFLIGHT_PYTEST" > "$LOG/tests" 2>&1; rc=$?
else "$PY" -m pytest -q -p no:cacheprovider tests > "$LOG/tests" 2>&1; rc=$?; fi
summary=$(grep -E '^[0-9]+ (passed|failed)|^=+ .*(passed|failed)' "$LOG/tests" | tail -n1 | tr -d '=')
passed=$(sed -nE 's/.*\b([0-9]+) passed.*/\1/p' <<< "$summary")
if [ "$rc" = 0 ] && [ "${passed:-0}" -ge "${LAUNCH_TESTS_FLOOR:-479}" ]; then row OK tests "$summary"
else row FAIL tests "exit $rc; ${summary:-no pytest summary}; need >= ${LAUNCH_TESTS_FLOOR:-479} passed and 0 failed"; fi

# 5. conversion: the release is already W4A8 (0 requantised groups), so no stage converts
check convert '^OK convert:' "$PY" -m scripts.launch_guard convert docs/reports/artifacts/v41-w4a8-dry-run-manifest.json

# 6. the stage's CPU rehearsal prints the verdict line the node run will print
case "$STAGE" in
  single) check rehearsal '^SMOKE-W4A8: DRY-RUN PASS' scripts/smoke-w4a8.sh --dry-run ;;
  single-real|eight) check rehearsal '^BENCH-eight-W4A8: PASS dry-run' scripts/bench-eight-w4a8.sh --dry-run ;;
  dspark) check rehearsal '^DSPARK-BENCH: PASS' scripts/bench-dspark.sh --dry-run ;;
esac

# 7. the stage has a device command, and the balance covers 1.25 x its envelope
check credit '^CREDIT-GUARD .*: PASS' "$PY" -m scripts.launch_guard credit "$STAGE"
grep -E '^FAIL' "$LOG/credit" | sed 's/^/    /'

echo
"$PY" -m scripts.launch_guard envelope "$STAGE"
if [ "$FAIL" = 0 ]; then echo "PREFLIGHT-DESKTOP $STAGE: PASS"; exit 0; fi
echo "PREFLIGHT-DESKTOP $STAGE: FAIL"
exit 1
