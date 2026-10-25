# Brief — V4.1 routed-expert path for MPK (worker V41MOE)

Goal: the MoE half of V4.1 decode exists as a Mirage-schedulable graph, separate from the builder so both can be
tested alone.

Facts to read from `tests/server/models/checkpoints/deepseek_v4_1/config.json` (never hardcode):
`n_routed_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `n_shared_experts`, `scoring_func`,
`norm_topk_prob`, the first `n_dense_layers`.

Deliverable: `third_party/mirage_mpk/builders/v41_moe.py`

- `build_moe_block(cfg, *, tokens: int, dtype: str) -> MoEPlan` emitting, per MoE layer: router GEMM → gate (sigmoid or
  softmax per config `scoring_func`) → top-k select with `num_experts_per_tok` → permute → grouped expert GEMM →
  unpermute → weighted combine. Plus the shared expert path when `n_shared_experts` > 0.
- Kernel choice must come from the vendored Mirage headers already used for the Qwen3 path: the swapAB linear and the
  grouped MoE linear. Name the file:line you took each from in the docstring.
- `MoEPlan` is a dataclass: op list, kernel per op, rows per expert histogram, weight bytes, activation bytes.
- Token counts must be a parameter: `tokens in {1, 8, 32, 128}` must all build, because batch-1 decode and the
  prefill chunk both go through this path.

Acceptance without a GPU:

```sh
.venv/bin/python -m third_party.mirage_mpk.builders.v41_moe \
  --config tests/server/models/checkpoints/deepseek_v4_1/config.json --tokens 1 --print-plan
.venv/bin/python -m pytest -q tests/mpk/test_v41_moe.py
.venv/bin/python -m pytest -q tests/mpk/test_v41_moe_numerics.py   # CPU reference: router + top-k + combine
```

Numerics: the CPU reference implements routing and combine in numpy; the test asserts top-k index agreement with the
numpy reference for random weights, and that the combine of k experts equals the numpy result within 1e-6.
No GPU is available on this machine; mark anything needing one `@pytest.mark.gpu` with a reason.

Rules: do not edit `deepinfer/**`, `superinfer/**`, `tests/server/**`, `lab/**`. Branch `v41-moe`. Small commits, each
message names what it decides. Do not push, do not merge.
