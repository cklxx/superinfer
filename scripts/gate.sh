#!/usr/bin/env bash
# Round gate: import check, route table, kernel test map, vocabulary, server tests. No GPU needed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}"

echo "== import check"
"$PY" - <<'PYEOF'
import importlib, pkgutil, superinfer
names = [m.name for m in pkgutil.walk_packages(superinfer.__path__, "superinfer.")]
for name in names:
    importlib.import_module(name)
print(f"imported {len(names)} modules")
PYEOF

echo "== route table"
"$PY" - <<'PYEOF'
from superinfer.server.app import create_app, route_table
from superinfer.server.args import parse_args
from superinfer.server.launch import build_runtime
rt = build_runtime(parse_args([]))
rows = route_table(create_app(rt.engine, rt.tokenizer, rt.spec))
for method, path in rows:
    print(f"{method:5} {path}")
print(f"{len(rows)} routes")
PYEOF

echo "== kernel test map"
"$PY" scripts/check_test_uniqueness.py

echo "== vocabulary"
"$PY" scripts/check_vocabulary.py --known docs/reports/fact-lint.md

echo "== pytest"
"$PY" -m pytest -q tests/server
