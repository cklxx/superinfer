# STATUS — DeepSeek-V4.1 on MPK

Cycle 2026-10-27T01:39 CST. Integration head `lead3` @ `465c305`. Measurement host: desktop, no GPU.

| gate | number | threshold | pass | commit | when |
|---|---|---|---|---|---|
| G1 coverage | 901/901 wired, `unwired {}`, `plan_gaps {}` | every op mapped or named | PASS | 465c305 | 01:35 |
| G2 launch path | `grep -c NotImplementedError bind.py` = 0 | 0 | PASS | 465c305 | 01:35 |
| G3 wall | 0 mirage hits outside `adapters/mirage/` | 0 | PASS | 465c305 | 01:35 |
| G4 two adapters | `446 passed, 102 skipped, 0 failed` in 537.56 s; portable `150 passed`; `fake` 0 outside vendored deps | no failure, no new skip | PASS | 465c305 | 01:29 |
| G5 build env | `--check-env` exit 1, 4 measured reasons | refuses with the reason | PASS | 465c305 | 01:16 |
| G6 CPU path | dry-run exit 0; 2 prompts, 32 of 32 ids differ; `run.jsonl` 2927 lines | real ids, run log | PASS | e8f0e67 | 01:13 |
| G7 device smoke | — | tokens and `runtime == mirage` | BLOCKED: needs device | — | — |
| G8 measured run | — | metrics, kernel table, 32-token diff | BLOCKED: needs device | — | — |

## What changed this cycle

- `e86d34e` (CX1) merged into `lead3`: `scripts/build-mirage-native.sh` now installs `libcudart.so.12`
  beside the cython extension, so its `$ORIGIN/lib` runpath resolves the CUDA 12 dependency for CPU plan
  emission. Build run on `lead3`: exit 0, `libcudart.so.12` copied.
- The four `test_tma_native_plan.py` reds are gone by that build fix: they now RUN and pass, `4 passed in 7.01 s`.
  No skip was added.
- `a2a0b51` skipped those four tests as needs-a-device. That was wrong: the module needed a build step, not a
  card. Reverted on `main` as `e8f0e67`.
- `465c305` merges `cx-engram-plan-audit` (5 commits, +44 tests). Two additive conflicts resolved by keeping
  both sides.
- Suite on `lead3`: 337 passed/4 failed at `1a9c9c3` -> 446 passed/0 failed at `465c305`, +109.

## Known defects, not gated

- `--check-env` reports `no python at /workspace/v312/bin/python`. That path is stale; this box has
  `.venv/bin/python` at 3.12. One of its four reasons is false. `scripts/build-mirage-native.sh` is under
  cx-1's live edit, so the fix waits for that round.
- `grep -rni fake superinfer/` reads 225 on a built tree and 0 on a clean one: all 225 are upstream CUTLASS
  examples under the gitignored `runtime/deps/`. Our code is 0.
- The G1 coverage command now prints a plan-level `refused` line naming Engram: no wired n-gram hash producer,
  no row gather, no SM90 `engram_gather`. That is the T7 code gap, not a wiring gap.

## Reproduce

    .venv/bin/python -m superinfer.mpk.adapters.mirage.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json
    grep -c NotImplementedError superinfer/mpk/builders/bind.py
    grep -rn mirage superinfer/ --include='*.py' | grep -v 'adapters/mirage/' | wc -l
    .venv/bin/python -m pytest -q tests && .venv/bin/python -m pytest -q -m portable
    bash scripts/build-mirage-vendor.sh --check-env; echo exit=$?
    bash scripts/run-v41-mpk.sh --dry-run
