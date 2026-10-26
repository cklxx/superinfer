# Engram: refuse the omitted gather before runtime access

Design section 6 task 8 is closed through its **Engram refused by name** alternative. The MPK adapter has
neither an on-the-fly Engram hash gather nor host-pre-gathered Engram rows. No gather implementation or GPU
correctness is claimed. This work used CPU checks only; no GPU was rented or used.

## Finding and root cause

| Site | Finding |
| --- | --- |
| `superinfer/mpk/builders/deepseek_v4_1.py:328` | The builder records `engram_layer_ids` in `plan.unmodeled`. It emits no Engram ops: the n-gram hash has no producer and `engram_gate` has no SM90 task or hyper-connection trunk to consume. |
| `superinfer/mpk/adapters/mirage/wire.py:141`, `:336`, `:703` | The host-fed ID input is ordinary `input_tokens`. The embedding registrar binds these token IDs to `embed_tokens`; it does not derive n-gram hashes or load gathered Engram rows. |
| `superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:844` | `embed_layer` registers a local table lookup using its supplied input tensor and weight. It has no Engram hashing, host-gather callback, or remote Engram get. |
| `superinfer/mpk/builders/tp_shard.py:214` | `TPShard.gathers` records each Engram layer and its rank's table row interval. These are ownership ranges, not per-token hashes or executable gather ops. |

The previous refusal existed only as descriptive plan metadata. `resolve` checked emitted ops, and every
emitted release op resolved (901/901), so runtime registration could accept the incomplete decoder. The
separate DeepInfer runtime's `EngramRuntime.fetch` (`deepinfer/model_executor/models/v4_modules/engram.py:221`)
uses DeepEP; the MPK adapter does not call that path.

Inspect the addressing sites with:

```sh
rg -n 'engram|hash|embed_layer|_META_INPUTS|input_tokens' \
  superinfer/mpk/builders/deepseek_v4_1.py \
  superinfer/mpk/adapters/mirage/wire.py \
  superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py
```

## Change

`wire.require_engram_support` (`wire.py:194`) raises `WiringError` naming Engram, the absent hash/gather path,
and the absent gate. It also names the unavailable multi-card capability `engram_nvshmem_get`, requiring
NVSHMEM with peer-connected GPUs (the design target is 8xH200). This is a refusal, not an implemented
capability or a claim that acquiring hardware would supply the missing code.

The check runs before device imports in `MirageRuntime.__init__` (`bind.py:37`), `wire_plan` (`wire.py:934`),
and `_register` (`wire.py:960`). `--register-only`, including `--compile-to` and multi-card requests, refuses
before native imports or allocation (`wire.py:1351`). `--coverage` reports the same refusal alongside the
emitted-op count (`wire.py:1478`). `resolve` remains an explicitly documented structural audit of emitted ops.

Absent or empty `engram_layer_ids` do not create an Engram blocker. The explicit `head_only` smoke subplan
removes the blocker from its own metadata because it contains no decoder layers; the original full plan
retains it. No single-card Engram implementation existed to preserve. Non-Engram single-card wiring and
the head smoke still pass this check. The token-metadata fixture test uses that explicit head subplan,
since a full fixture with Engram now correctly refuses before constructing a runtime.

`tests/mpk/test_engram_refusal.py` exercises the public wiring and binder entry points, all eight rank plans,
CLI registration and coverage, and the non-Engram/head-only cases. Device imports are trapped, so a missing
dependency or device cannot accidentally satisfy the refusal tests. Tiny Engram tables prove this is not
merely an HBM capacity check.

## CPU evidence

Use the existing environment and hide CUDA for all commands:

```sh
export PATH=/home/ckl/projects/superinfer/.venv/bin:$PATH
export PY=/home/ckl/projects/superinfer/.venv/bin/python
export CUDA_VISIBLE_DEVICES='' SUPERINFER_RUN_GPU=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /data/tmp/cx-engram-tests
export TMPDIR=/data/tmp/cx-engram-tests
```

`pytest tests/mpk/test_engram_refusal.py tests/mpk/test_fixture.py -q`:

```text
16 passed in 6.53s
```

`python -m superinfer.mpk.adapters.mirage.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json`
exits 0 (inspection command), with:

```json
{"ops": 901, "wired": 901, "unwired": {}, "plan_gaps": {}, "refused": "MPK wiring: Engram refused: no wired n-gram hash producer or row gather, and no SM90 engram_gate task; multi-card Engram additionally needs the unimplemented engram_nvshmem_get capability (NVSHMEM with peer-connected GPUs; design target 8xH200)"}
```

`python -m superinfer.mpk.adapters.mirage.wire --register-only tests/server/models/checkpoints/deepseek_v4_1/config.json --world 8`
exits 1, with:

```text
REGISTER-ONLY refused: MPK wiring: Engram refused: no wired n-gram hash producer or row gather, and no SM90 engram_gate task; multi-card Engram additionally needs the unimplemented engram_nvshmem_get capability (NVSHMEM with peer-connected GPUs; design target 8xH200)
```

Adding `--compile-to /data/tmp/cx-engram-tests/refused-compile` to that command also exits 1 with the same
line. `test ! -e /data/tmp/cx-engram-tests/refused-compile` exits 0: refusal precedes compilation or creation
of its output directory.

The first full-suite run lacked `PY`. Its tail was `1 failed, 235 passed, 96 skipped, 1 warning in 313.20s`.
The sole failure was infrastructure: `scripts/run-v41-mpk.sh: line 72: .../CX1/.venv/bin/python: No such file
or directory` in the ledger stop-rule test. `PY` is that script's documented interpreter override; setting
it to the existing environment fixes the worktree setup without changing the script or test.
With that override, `python -m pytest tests/server/lab/test_run_log.py::test_run_script_refuses_what_the_ledger_stop_rules_forbid_and_books_every_run -q`
reports `1 passed, 1 warning in 1.38s`.

With the environment above, `pytest tests -q` exits 0. Tail of the required full run:

```text
-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
236 passed, 96 skipped, 1 warning in 213.54s (0:03:33)
```

The warning is Starlette's existing `anyio.abc.BlockingPortal` deprecation. Full output is in
`/data/tmp/cx-engram-tests/pytest-with-py.log`. `git diff --check` and `git diff --cached --check` also exit 0.

The remaining implementation option requires plan-derived n-gram hashes, local row gathering and its
host-gather oracle, the gate/trunk consumer, and NVSHMEM remote gathers for multiple cards. Until those
exist and pass their acceptance checks, Engram-enabled MPK execution stays refused.
