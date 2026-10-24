#!/usr/bin/env bash
# Kernel numerics table for the boot report: runs `pytest -m numerics tests/server/kernels/numerics` and prints one
# markdown row per role check (role, kernel, tolerance, observed max error, pass/fail/skip, device) on stdout.
# pytest's own output goes to stderr. Exit status is pytest's.
# Python: $PYTHON, else .venv-gpu (CUDA torch, see docs/reports/kernel-numerics.md), else .venv.
set -uo pipefail
cd "$(dirname "$0")/.."
if [ -n "${PYTHON:-}" ]; then PY=$PYTHON
elif [ -x .venv-gpu/bin/python ]; then PY=.venv-gpu/bin/python
else PY=.venv/bin/python
fi

out=$(mktemp)
trap 'rm -f "$out"' EXIT
KERNEL_NUMERICS_OUT="$out" "$PY" -m pytest -q -m numerics tests/server/kernels/numerics -p no:cacheprovider 1>&2
status=$?

"$PY" - "$out" <<'PYEOF'
import json
import sys

rows = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    params = r["test"].partition("[")[2].rstrip("]")
    key = (r["row"] + (f"[{params}]" if params else ""), r["kernel"])
    seen = rows.setdefault(key, {**r, "observed": None, "results": []})
    seen["results"].append(r["result"])
    if r.get("observed") is not None:
        seen["observed"] = max(seen["observed"] or 0.0, r["observed"])

print("| role | kernel | tolerance | observed max error | obs/tol | result | device |")
print("|---|---|---|---|---|---|---|")
for (row, kernel), r in rows.items():
    result = "fail" if "fail" in r["results"] else "skip" if "skip" in r["results"] else "pass"
    tolerance = f"{r['tolerance']:.1e}" if r.get("tolerance") is not None else "-"
    observed = f"{r['observed']:.2e}" if r["observed"] is not None else "-"
    ratio = f"{r['observed'] / r['tolerance']:.2f}" if r["observed"] is not None else "-"
    if result == "skip":
        result = f"skip: {r['reason']}"
    print(f"| {row} | `{kernel}` | {tolerance} | {observed} | {ratio} | {result} | {r.get('device') or '-'} |")
PYEOF
exit $status
