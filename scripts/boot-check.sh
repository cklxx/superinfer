#!/usr/bin/env bash
# Boot preflight: one command, one exit code, no GPU. Runs every check (never stops early), prints
# one PASS/FAIL line per check, then LOCAL-CHECK: PASS or FAIL. Exit 0 only when every check passes.
# LOCAL-CHECK is this laptop's verdict only; the rental decision is the RENTAL line of
# docs/readiness-to-boot.md (docs/vocabulary.md).
#
#   PYTHON=.venv/bin/python scripts/boot-check.sh
#
# BOOT_CHECK_GATE (default scripts/gate.sh): command for the gate row; tests override it so they
# do not recurse into the gate.
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}"
GATE="${BOOT_CHECK_GATE:-scripts/gate.sh}"
CKPT=tests/server/models/checkpoints
LOG=$(mktemp -d)
trap 'rm -rf "$LOG"' EXIT

names=()
results=()
record() {  # record <name> <PASS|FAIL>
    names+=("$1")
    results+=("$2")
}

run() {  # run <name> <cmd...>: PASS on exit 0
    local name=$1
    shift
    echo "== $name"
    "$@" >"$LOG/out" 2>&1
    local code=$?
    tail -n 5 "$LOG/out"
    record "$name" "$([ "$code" -eq 0 ] && echo PASS || echo FAIL)"
}

dry_run() {  # dry_run <family> <extra flags...>: writes the output to $LOG/out, returns the exit code
    local family=$1
    shift
    "$PY" -m superinfer.server --engine deepinfer --dry-run --model "$CKPT/$family" --platform sm90 "$@" >"$LOG/out" 2>&1
}

run gate bash -c "$GATE"
run blackbox "$PY" scripts/blackbox.py
run openapi "$PY" scripts/validate_openapi.py

for family in deepseek_v4_1 glm_5_3 kimi_k3; do
    name="precision:$family"
    echo "== $name"
    dry_run "$family"
    code=$?
    grep -E '^(OK|FAIL) precision|^MISSING:|^DRY-RUN:' "$LOG/out"
    # Config OK is exit 0 or 2: weights and kernel packages are absent here by design.
    record "$name" "$([ "$code" -eq 0 ] || [ "$code" -eq 2 ] && echo PASS || echo FAIL)"
done

name="fit:deepseek_v4_1@8xH200"
echo "== $name"
dry_run deepseek_v4_1 --ep 8
grep -E '^MEMORY:' "$LOG/out" || tail -n 3 "$LOG/out"
record "$name" "$(grep -q '^MEMORY: fits' "$LOG/out" && echo PASS || echo FAIL)"

echo
failed=()
for i in "${!names[@]}"; do
    echo "${results[$i]} ${names[$i]}"
    [ "${results[$i]}" = PASS ] || failed+=("${names[$i]}")
done
total=${#names[@]}
if [ ${#failed[@]} -eq 0 ]; then
    echo "LOCAL-CHECK: PASS — $total/$total checks passed"
    exit 0
fi
echo "LOCAL-CHECK: FAIL — ${#failed[@]}/$total failed: $(IFS=,; echo "${failed[*]}" | sed 's/,/, /g')"
exit 1
