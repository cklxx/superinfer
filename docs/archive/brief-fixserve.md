# Brief — two serving tests still describe the pre-bind contract (worker FIXSERVE)

`tests/mpk/test_serve_path.py` has two failing cases after `bind_runtime` landed:

- `test_mpk_v41_checkpoint_and_http_boundary`
- `test_mpk_v41_batch_and_stopping_boundaries`

They fail for a real reason: they assert on internals that no longer exist — a `builder` fixture that monkeypatches the
builder module and records `runners`, a caplog record named `mpk_weights_loaded` with byte accounting, and `runner.limits`.
`docs/testing-policy.md` bans exactly that: no monkeypatched internals, no log-record names, no call-order assertions.

Rewrite those two cases as black box, keeping every behavioural guarantee they actually protect:

1. Serving boundary: build the runtime with `--engine mpk --model <tmp checkpoint>`, `create_app`, then through
   `TestClient`: `POST /v1/completions` returns 200 with `usage.completion_tokens == 2`; `POST /requests/none/abort`
   returns 404; `POST /cache/flush` returns `{"freed_blocks": 0}`.
2. Batch and stopping: runtime with `--mpk-max-batch-size 2`; start the engine; submit two requests; assert both come back
   with the documented greedy ids and `FinishReason.LENGTH`, and that prompt token counts are reported per request.

Remove only the internals: the `builder` fixture use, the caplog assertions, `runner.limits`, `runner.closed`. Keep the
tmp checkpoint helper and the tokenizer assertions — they describe the real boundary. If a fixture becomes unused and only
those two tests used it, delete it.

Acceptance:

```sh
.venv/bin/python -m pytest -q tests        # 0 failed
.venv/bin/python -m pytest -q tests/mpk/test_serve_path.py
```

Rules: no production code changes; if the product behaviour itself is wrong, say so in `docs/CHANGE-REQUESTS.md` instead.
Branch `fix-serve`. Commit small. Do not push, do not merge.
