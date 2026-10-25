# MORNING — 2026-10-26, main 5cd0008 (lead3 merged inside the 05:00-06:30 window)

G1 coverage: 901 ops, `plan_gaps 0`, `UNWIRED_GLUE {}`, `resolve` returns 901 steps — `PYTHONPATH=. .venv/bin/python -m pytest -q tests/mpk/test_wire.py -k "full_plan_resolves or left_unwireable"`
G2 launch path: `0` NotImplementedError in bind.py — `grep -c NotImplementedError superinfer/mpk/builders/bind.py`
G3 wall: `0` mirage hits outside adapters/mirage/, `84` inside — `grep -rn mirage superinfer/ --include=*.py | grep -vc adapters/mirage`
G4 two adapters: `fake 0`, portable `36 passed, 146 deselected` in 17.3 s — `grep -rni fake superinfer/ --include=*.py | wc -l` then `.venv/bin/python -m pytest -q -m portable`
G5 build env: `exit 1`, 3 REFUSED lines (CUDA 13.4 dim3, gcc 16.2.1 target_compile_features, ENV REFUSED summary) — `bash scripts/build-mirage-vendor.sh --check-env`
G6 CPU path: `2 passed` serve path, ids equal `Greedy` and differ by prompt; `--dry-run` exit 0, `run.jsonl` 2895 lines — `.venv/bin/python -m pytest -q tests/mpk/test_serve_path.py` then `bash scripts/run-v41-mpk.sh --dry-run`
G7 device smoke: not measured, BLOCKED needs device — `bash scripts/run-v41-mpk.sh --smoke` on 1xH200
G8 measured run: not measured, BLOCKED needs device — `bash scripts/run-v41-mpk.sh` on 8xH200
Suite: `bash scripts/gate.sh` exit 0 three times at 5cd0008, `109 passed, 73 skipped, 6 smoke PASS`.
Pushed: `da75d15..5cd0008` to origin (cklxx) and amd (metalopscloud). No branch is ahead of main.
Next: T6 needs one card. Rent 1xH200, run the smoke, then decide 8 cards on the numbers.
