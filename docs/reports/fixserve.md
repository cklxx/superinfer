# FIXSERVE summary — serving tests rewritten black box; acceptance 1 not met (3 test_bind failures, CR-FIXSERVE-2)

Branch `fix-serve`, not pushed, not merged. No production code changed.

## Acceptance

| Command | Result |
|---|---|
| `.venv/bin/python -m pytest -q tests/mpk/test_serve_path.py` | 2 passed |
| `.venv/bin/python -m pytest -q tests/mpk/test_v41_weights.py tests/mpk/test_serve_path.py` (the order that broke them) | 5 passed |
| `.venv/bin/python -m pytest -q tests` | **3 failed**, 69 passed, 21 skipped — all three in `tests/mpk/test_bind.py` |

## What the failure actually was

The brief says the two tests failed because they asserted internals that no longer exist. They did assert internals,
but that was not why they failed. Both passed when run alone. In `pytest tests` they failed because
`stub_weights` puts a fake `superinfer.mpk.builders.weights` into `sys.modules`, while `test_v41_weights.py` has
already imported the real module at collection. The engine's `from superinfer.mpk.builders import weights` reads the
package attribute, so the real mapper ran against a fake plan (`AttributeError: ... no attribute 'dtype'`).
`test_bind.py` fails the same way and is outside this brief (CR-FIXSERVE-2).

## What the rewrite does

- No `builder` fixture, `FakeRunner`, `stub_weights`, caplog or `runner.limits`/`runner.closed`. The only knob set is
  the documented `SUPERINFER_MPK_RUNTIME=fake`. That runs the real V41BUILD builder, the real weights mapper, the
  real loader, `bind_runtime`'s FakeRuntime and the real app.
- The tmp checkpoint helper `runtime()` stays, but it now builds from the public
  `weights.write_synthetic(layers=1, experts=6)`. The old three-tensor fixture cannot pass the real mapper. The
  helper keeps the `tokenizer_compatibility: native` switch, which the synthetic tokenizer needs.
- Expected ids come from the greedy formula documented in `bind.py`: (digest + 31·token + position) mod vocab. The
  digest is recovered from one observed id, and every other id is then predicted. That includes the second batch
  row, the streamed first token, the completion text, and a prompt solved to make EOS the first token (for the eos
  and ignore-eos cases).
- Kept: every route assertion (health, server_info, models, /generate with request id and logprobs, streaming,
  completions `usage.completion_tokens == 2`, chat usage, abort 404, flush `{"freed_blocks": 0}`); the batch-of-two
  ids, `FinishReason.LENGTH` and per-request `prompt_tokens`; the eos, ignore-eos and explicit-stop cases; the
  empty-prompt refusal that leaves the engine ready; the tokenizer EOS and spec-family assertions.
- Dropped with no black-box replacement: the `mpk_weights_loaded` byte accounting (a log record) and the exact
  batch limits (runner internals). A batch of two running concurrently at `--mpk-max-batch-size 2` is what remains
  observable.

## Product issue found (CR-FIXSERVE-1)

`--engine mpk` cannot start on any checkpoint that holds tensors the plan does not read. That includes the
project's own `--synthetic` output and the release checkpoint. `load_checkpoint` streams every tensor, and
`BoundRuntime.load_weight` raises `KeyError` for any tensor outside `ParameterMap.entries`. Until that is fixed, the
test helper trims the unused names from the shard headers in place, padding each header to its original length so
the payload offsets still hold. That workaround is marked in the helper with a pointer to the CR.

## Device

Nothing here needs a device. With `SUPERINFER_MPK_RUNTIME=fake` set by the test, a GPU node runs the same CPU path.
