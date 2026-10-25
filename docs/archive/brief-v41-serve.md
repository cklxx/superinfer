# Brief — serve V4.1 through MPK (worker V41SERVE)

Goal: one command serves DeepSeek-V4.1-Flash through the MPK engine and emits real tokens, so the node run produces
token ids and latency instead of a plan.

Read first: `superinfer/engine/mpk.py` (252 lines, `_create_backend` builds the vendored runtime),
`superinfer/engine/_mirage.py`, `docs/vllm-seam.md`, `docs/mpk-vendor.md`, `internal-api.md`,
`tests/server/engine_contract.py`.

Deliverable: the `--engine mpk --model /data/DeepSeek-V4.1-Flash` path end to end.

- `superinfer/engine/mpk.py`: replace the per-request `step(request_id)` shape with a batch call
  `execute_step(batch: list[RequestState]) -> list[TokenDelta]` while keeping `step()` as a thin adapter so the
  existing contract tests keep passing. `max_batch_size` must become configurable, default 1.
- Weight loading: safetensors shards from the model dir; keep one loader, no copies per layer; report bytes read.
  If the checkpoint is not present, fail with a message naming the missing shard, not a traceback.
- Greedy sampling per request in the engine (the seam doc's handoff 4), and emit `TokenDelta` per token with the
  request id, so streaming reaches the 8 routes unchanged.
- Document the exact node command in `docs/mpk-v41-run.md`: env vars, model path, port, expected first-token time,
  and what to record.
- When the V41BUILD builder is absent, the engine must say so in one line and exit non-zero, not fall back silently.

Acceptance without a GPU:

```sh
.venv/bin/python -m pytest -q tests/server/engine                    # existing contract still green
.venv/bin/python -m pytest -q tests/mpk/test_serve_path.py           # fake backend: tokens flow, 8 routes answer
.venv/bin/python -m pytest -q tests/mpk/test_missing_checkpoint.py   # the failure message
```

Rules:
- Do not change the 8 routes or the External API.
- Do not edit `deepinfer/`; write change requests.
- `vllm` must not appear in `superinfer/` or `deepinfer/` (0 occurrences today, keep it 0).
- Branch `v41-serve`, small commits, message names what it decides. Do not push, do not merge.
