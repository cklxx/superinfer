# STATUS — MPK V4.1 gates

Supervisor cycle on `lead3`, 2026-10-26 18:19–18:31 CST (UTC+08:00). Integrated host hashing at `2c8ae2f`.
The commit column identifies the exact source revision measured, not a later documentation commit.
Commands use the existing Python 3.12 venv on PATH, `PY` set to that venv's Python, `PYTHONPATH=.`,
`SUPERINFER_RUN_GPU=0` and hidden CUDA devices. Every shell invocation starts with `export TMPDIR=/data/tmp`.

| gate | number | threshold / command | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `901/901` wired; `unwired={}`; `plan_gaps={}`; 4 unmodeled keys; Engram still refused | `export TMPDIR=/data/tmp; python -m superinfer.mpk.adapters.mirage.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json` — every emitted op mapped or named | PASS | fe4580c | 18:20 |
| G2 launch path | `0` | `export TMPDIR=/data/tmp; grep -c NotImplementedError superinfer/mpk/builders/bind.py` — count 0 (grep exits 1 for no match) | PASS | fe4580c | 18:20 |
| G3 wall | `0` lowercase Python hits outside the Mirage adapter | `export TMPDIR=/data/tmp; git grep -n mirage -- 'superinfer/**/*.py' ':!superinfer/mpk/adapters/mirage/**'` — no hits | PASS | fe4580c | 18:21 |
| G4 two real adapters | MPK `223 passed, 77 skipped` in 291.33 s, including the test that deletes the device adapter; portable `106 passed, 274 deselected` in 101.36 s; Python `fake` hits `0` | `export TMPDIR=/data/tmp; pytest tests/mpk -q` and `export TMPDIR=/data/tmp; pytest -q -m portable`; `export TMPDIR=/data/tmp; git grep -ni fake -- 'superinfer/**/*.py'` — suites green, no Python hits | PASS | 0a3c705 | 18:26–18:31 |
| G5 build env | exit `1`, 4 REFUSED: CUDA 13.4, gcc 16, missing `/workspace/v312/bin/python`, missing `libz3.so` | `export TMPDIR=/data/tmp; env -u PY bash scripts/build-mirage-vendor.sh --check-env` — explicit refusal for this environment | PASS (expected refusal) | fe4580c | 18:20 |
| G6 CPU path | `/health` 200; first request 32 IDs, `finish_reason=length`; blackbox `14 passed, 0 failed`; `run.jsonl` 490125 bytes / 2895 records; script exit `0`, ledger `0 GPU-min` | `export TMPDIR=/data/tmp; bash scripts/run-v41-mpk.sh --dry-run` in a clean detached checkout with CPU adapter — HTTP tokens and non-empty run log | PASS (CPU synthetic only) | fe4580c | 18:24–18:26 |
| G7 device smoke | `0` device runs this cycle; full Engram device support absent | `export TMPDIR=/data/tmp; bash scripts/run-v41-mpk.sh --smoke` on H200 — tokens return and runtime is the device adapter; not executed under CPU-only instruction | BLOCKED / escalated | fe4580c | 18:31 |
| G8 measured run | `0` 8-card measurements; release plan refuses Engram; tables fit at `82.10/111.62 GiB` per rank with `29.52 GiB` headroom | `export TMPDIR=/data/tmp; bash scripts/run-v41-mpk.sh <V4.1>` on 8 H200 — four metrics, per-kernel table and 32-token diff; not executed | BLOCKED / escalated | fe4580c | 18:31 |

## The single blocker

The full release Engram path is still not executable. Host hashing is now merged and independently matches 36000
reference IDs, but the decoder/device path still needs the Engram gather and gate, including `engram_nvshmem_get`
for 8 cards. A CPU module implementation will not establish device support. The release also records its HC-stream
dependency in `unmodeled`; no guard has been relaxed by the host-hash merge. Memory is not the blocker.

G7 and G8 remain escalated by name from the previous blocked cycle; no device attempt is authorized or repeated.
No gate turned red. No merge into `main` was made.

## Review and evidence

- Merged `cx-engram2` commit `0a3c705` into `lead3` as `2c8ae2f`; both supervisor suite tails are quoted in the merge commit.
- `cx-engram2` has continued to local CPU row gathering; its next commit is pending supervisor validation.
- `cx-runpreflight` remains queued at `ef75283` behind an active separate CX4 assignment. Queue `q-cx4/02.md` already
  contains the correct brief; it was neither replaced nor duplicated. Both workers have changed files within 30 minutes.
- The old ledger's “tracked fake 0” was too broad: `git grep -n fake -- superinfer/` finds 22 pre-existing occurrences in
  tracked vendored C++ sources. The required Python scan is 0. No vendored file was changed.
- Baseline at `fe4580c`: MPK `221 passed, 77 skipped, 2 warnings in 277.22s`; portable `104 passed, 274 deselected,
  2 warnings in 102.60s`. The two additional tests are the host-hash vectors and validation cases.
- Full proof and artifact paths: `docs/reports/lead3-supervisor.md`. Unrelated pre-existing files are left unmodified.
