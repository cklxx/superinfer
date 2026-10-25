#!/usr/bin/env bash
# Kernel numerics table for the boot report: runs `pytest -m numerics tests/server/kernels/numerics` and prints one
# markdown row per role check, joined by test function to docs/kernel-test-map.md, on stdout.
# pytest's own output goes to stderr. Preserve pytest failures; otherwise propagate rendering failures.
# Python: $PYTHON, else .venv-gpu (CUDA torch, see docs/reports/kernel-numerics.md), else .venv.
# Shared CUDA venv (no local venv needed):
# PYTHON=/home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python PYTHONPATH=$PWD scripts/kernel-numerics-report.sh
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
import re
import runpy
import sys
from collections import defaultdict
from pathlib import Path

# Share the checker's markdown parsing, including normalization of code-formatted cells.
tables = runpy.run_path("scripts/check_test_uniqueness.py")["tables"]
sections = tables(Path("docs/kernel-test-map.md").read_text())
map_rows = sections["Role rows"]
by_function = defaultdict(list)
by_option = {}
for index, row in enumerate(map_rows):
    by_function[row[4]].append(index)
    by_option["/".join(row[:3])] = index
extras = {row[1]: row[2] for row in sections.get("Other test functions in `numerics/`", [])}


def mapped_rows(function, kernel):
    """Join by function first; only legacy parametrizations need a kernel discriminator."""
    candidates = by_function.get(function, [])
    if candidates and (len(candidates) == 1 or kernel == "-"):
        return candidates
    if candidates:
        exact = [index for index in candidates if map_rows[index][2] == kernel]
        if exact:
            return exact
        # Legacy gate.gemm records bf16_gemm_nt, one stage of the mapped composition.
        return [index for index in candidates if kernel in map_rows[index][2].split("+")]
    # Supplementary legacy stages refer to their option in the map's Other table.
    return [by_option[reference] for reference in re.findall(r"`([^`]+)`", extras.get(function, ""))
            if reference in by_option]


def table_row(values):
    # Skip reasons and parametrization IDs may contain markdown delimiters or newlines.
    print("| " + " | ".join(str(value).replace("|", r"\|").replace("\n", " ") for value in values) + " |")


def table_header(values):
    table_row(values)
    print("|" + "---|" * len(values))

rows = {}
recorded = set()
with open(sys.argv[1]) as source:
    for line in source:
        r = json.loads(line)
        node, bracket, params = r["test"].partition("[")
        function = node.rsplit("::", 1)[-1]
        matches = mapped_rows(function, r["kernel"])
        recorded.update(matches)
        for index in matches or [None]:
            # Keep different test functions and parameters separate even when their row labels agree.
            key = (r["test"], r["row"], r["kernel"], index)
            seen = rows.setdefault(key, {**r, "observed": None, "results": [], "reasons": [],
                                         "function": function, "label": r["row"] + bracket + params})
            seen["results"].append(r["result"])
            if r.get("reason") and r["reason"] not in seen["reasons"]:
                seen["reasons"].append(r["reason"])
            if r.get("observed") is not None:
                seen["observed"] = max(seen["observed"] or 0.0, r["observed"])

table_header(["role", "kernel", "map row", "owner", "map status", "tolerance", "observed max error",
              "obs/tol", "result", "device"])
for (_, _, kernel, index), r in rows.items():
    if index is not None:
        mapped = map_rows[index]
        option, owner, map_status = "/".join(mapped[:3]), mapped[5], mapped[6]
    elif r["function"] in extras:
        option, owner, map_status = "-", "legacy", "not a role row"
    else:
        option, owner, map_status = "-", "-", "unmapped result"
    result = "fail" if "fail" in r["results"] else "skip" if "skip" in r["results"] else "pass"
    tolerance = f"{r['tolerance']:.1e}" if r.get("tolerance") is not None else "-"
    observed = f"{r['observed']:.2e}" if r["observed"] is not None else "-"
    ratio = f"{r['observed'] / r['tolerance']:.2f}" if r["observed"] is not None and r.get("tolerance") else "-"
    if result == "skip":
        result = ("skip (setup): " if kernel == "-" else "skip: ") + "; ".join(r["reasons"])
    table_row([r["label"], f"`{kernel}`", option, owner, map_status, tolerance, observed, ratio, result,
               r.get("device") or "-"])

print("\nMap rows with no recorded result in this run (not run):\n")
not_run = [row for index, row in enumerate(map_rows) if index not in recorded]
if not_run:
    table_header(["family", "role", "kernel", "test function", "owner", "map status", "result"])
    for family, role, kernel, _, function, owner, status in not_run:
        table_row([family, role, f"`{kernel}`", f"`{function}`", owner, status, "not run"])
else:
    print("None.")

print("\nMap gaps and their reasons:\n")
gaps = [row for row in map_rows if row[6].startswith("gap:")]
if gaps:
    table_header(["family", "role", "kernel", "owner", "reason"])
    for family, role, kernel, _, _, owner, status in gaps:
        table_row([family, role, f"`{kernel}`", owner, status.removeprefix("gap:").strip()])
else:
    print("None.")
PYEOF
render_status=$?
if [ "$status" -eq 0 ]; then status=$render_status; fi
exit $status
