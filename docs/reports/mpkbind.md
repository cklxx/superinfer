# MPKBIND — summary

Branch `mpk-bind`, based on `6fdaabd`. Not pushed, not merged. The brief is `docs/archive/brief-mpkbind.md`. The lead's
interface section (`lead3:docs/mpk-v41-run.md` §10, I-1..I-3) overrides the brief where they differ.

## Done

- `superinfer/mpk/builders/bind.py`:
  `bind_runtime(plan, *, device="auto", max_batch_size, max_model_len, runtime_root=None, weights=None, seed=0)`.
  It returns a `BoundRuntime`: the runner protocol `V41Backend` already calls (`load_weight`, `prefill`, `decode`,
  `free`, `close`; float32 logits rows, greedy sampling stays in `MPKEngine`), plus `run_decode` and `metrics`.
  - `FakeRuntime`: numpy logits, no device. The next token is (digest(plan shapes, seed) + 31·token + position) mod vocab.
  - `MirageRuntime`: chosen by `auto` only if torch sees CUDA and `superinfer.mpk.runtime.persistent_kernel`
    imports. `SUPERINFER_MPK_RUNTIME=fake|mirage` forces one, and a forced mirage never falls back. It refuses
    in one line, first when the plan exceeds 0.85 × HBM, then when plan ops have no SM90 task.
- `superinfer/engine/_mpk_v41.py`: `require_builder` now asks only for `build_v41_graph`. `bind_runtime` comes from
  `bind.py`. `V41Backend.start` runs the I-2 order: shard_paths, plan, open_checkpoint, map_parameters, unmapped
  refusal, bind(weights=pmap), load_checkpoint. It emits `mpk_runtime_bound`. If `weights.py` is absent, start
  refuses in one line.
- `superinfer/engine/mpk.py`: `mpk_step` is emitted after sampling, and `mpk_kernels` every 64 steps and at
  shutdown. `step()` and `execute_step()` are otherwise unchanged. `_create_backend` is unchanged, because I-2
  puts binding in `V41Backend.start`.
- Tests: `tests/mpk/test_bind.py`, three black-box tests: start on FakeRuntime with one delta per request, stable
  ids for the same seed, and metrics/events naming the runtime. `pytest -q tests`: **69 passed, 21 skipped**
  (baseline 66/21). No skip was added.

## Changed outside the brief's file list, and why

- `tests/mpk/test_missing_checkpoint.py`: the "unbound GraphPlan" case is gone, replaced by `test_bind.py` test 1.
  The lead's rule allows that.
- `tests/server/test_engine_contract.py`: an empty-directory V4.1 start now refuses with `checkpoint missing`
  instead of the "no runtime" adapter line.
- `tests/mpk/test_serve_path.py`: it patches `bind.bind_runtime` instead of a builder attribute, and stubs
  `weights`. Every assertion is kept.
- `tests/mpk/_checkpoint.py`: `stub_weights()` stands in for MPKWEIGHT's `weights.py` (the I-2 names) until it
  merges.

## Open

- GPU-only paths are marked `GPU-ONLY` in `bind.py`, and their commands G1–G4 are in `docs/mpk-v41-run.md`
  (MPKBIND section). The PersistentKernel wiring of a fully resolved plan is not written. That waits for a
  device session and for the 7 missing SM90 tasks.
- After MPKWEIGHT merges, the tests still use `stub_weights`. Switching them to the I-2 synthetic checkpoint
  would exercise the real mapper.
- Stale text left in files this worker does not own: `superinfer/server/launch.py:40` and
  `docs/internal-api.md:120` still say "no runtime executes its GraphPlan yet". `docs/mpk-v41-run.md` §0, §5
  (line 4) and §9 still describe the old refusal; MPKLOGCMP rewrites those sections.
- `FakeRuntime` timings are CPU wall clock, and consumers must print them as `pending device`.

## Follow-up on `mpk-bind-2` (from lead3 85e6041)

- A `weights.CheckpointError` (absent shard, unmapped op, dtype mismatch) is now `_MPKUnavailable("MPK V4.1: ...")`.
  Raising it in `V41Backend.start` was not enough: the server's lifespan still printed a Traceback and exited 3.
  `_preflight` therefore also runs I-2 steps 2–5 (`_mpk_v41.map_checkpoint`), before the tokenizer loads. That
  reads shard headers only. `start` runs them again. An FP8 checkpoint now gives one
  `superinfer: MPK V4.1: checkpoint tensor ... is F8_E4M3, plan dtype is bf16; ...` line and exit 1. Checked by
  the `fp8` case of `test_cli_exits_nonzero_with_one_line`.
- Bug found while doing this: the plan was built with `seq_len = max_new = max_model_len`, so a start without
  `--max-model-len` always overflowed `max_position_embeddings`. The plan's context is now `max_model_len`
  (`seq_len = max_model_len - 1`, `max_new = 1`).
