# MORNING — MPK V4.1, 2026-10-27 06:30 CST
Shipped `1787dce`: main's one-`dry_run` bench architecture plus lead3's `release_cut`, and the eight-card bench automation.
G1 — 901 ops, 901 wired, 0 unwired, Engram named refusal: `python -m superinfer.mpk.adapters.mirage.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json`
G2 — 0: `grep -c NotImplementedError superinfer/mpk/builders/bind.py`
G3 — 0 hits outside adapters/mirage: `git grep -n mirage -- "superinfer/**/*.py" ":!superinfer/mpk/adapters/mirage/**" | wc -l`
G4 — `fake` 0; 479 passed, 103 skipped, 0 failed; portable 150 passed: `bash scripts/gate.sh`
G5 — exit 1 with 4 REFUSED (CUDA 13.4 dim3, gcc 16, no python 3.12 at /workspace/v312, no libz3): `bash scripts/build-mirage-vendor.sh --check-env`
G6 — serve path 2 passed, prompt-dependent ids: `pytest -q tests/mpk/test_serve_path.py`
G7 — plan half 4 passed only after `scripts/build-mirage-native.sh` installs the core; device half needs the card: `pytest -q tests/mpk/test_tma_native_plan.py`
G8 — the eight-card script landed, the four metrics need the cards: `bash scripts/bench-eight-w4a8.sh --dry-run`
Red on arrival, not from the merge: `scripts/build-mirage-native.sh` line 254 reads `$ROOT` and `$Z3LIB`, exits 1 before installing, so a fresh node cannot build the plan half.
Not ready: G7 device half and G8 wait on a rented 8xH200. Nothing rented, no checkpoint downloaded.
