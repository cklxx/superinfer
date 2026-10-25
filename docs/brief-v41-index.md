# Brief — DSA sparse attention for V4.1 on SM90 (worker V41INDEX)

Goal: give the V4.1 decode path a sparse attention implementation that Mirage can schedule on H200, and that we can
test numerically without a GPU.

Context, verified: our SM90 attention role resolves to `torch_sparse_attention` because the capability
`flashinfer_mla_sparse` is absent (needs `cuda_runtime` + `flashinfer.mla` exporting `BatchMLAPagedAttentionWrapper`
and `MLAPlanMetadata`, detection at `deepinfer/platform.py:239`). Mirage has no V4.1 attention either. V4.1's
sparse decode exists only as an SM100 task header upstream, so an SM90 path must be written.

Deliverable: `third_party/mirage_mpk/builders/v41_attention.py`

- Entry point `sparse_mla_decode(...)` matching the V41BUILD builder's `attention_impl` parameter (same signature they
  document in `docs/mpk-v41-run.md`; if that file does not exist yet, define the shape yourself and record it there).
- Two stages, kept separate so each can be tested alone:
  1. `index_topk(q, k_index, page_table, topk) -> (indices, scores)` — the DSA indexer, FP8 inputs, BF16 logits.
  2. `attend_topk(q, kv_cache, indices, ...) -> out` — paged MLA decode over the gathered rows.
- Pure-torch reference implementations live next to it (`_ref_index_topk`, `_ref_attend_topk`) so numerics can be
  checked on CPU, and the Mirage path is a thin wrapper that must match the reference.
- Declare the capability this needs in `deepinfer/platform.py` only through `docs/CHANGE-REQUESTS.md`.

Acceptance without a GPU:

```sh
.venv/bin/python -m pytest -q tests/mpk/test_v41_attention_ref.py     # reference only, CPU
.venv/bin/python -m pytest -q tests/mpk/test_v41_attention_equiv.py   # wrapper == reference on small shapes
```

Thresholds, state them in the test: index top-k overlap ≥ 0.95 against a BF16 reference at context 8K;
attention `max_abs_err ≤ 1e-2` against dense fp32 over the same FP8 KV.

Rules:
- Do not edit `deepinfer/`; write change requests instead.
- No hardcoded shapes; read them from `tests/server/models/checkpoints/deepseek_v4_1/config.json`.
- CPU tests must run in this box's environment (no torch is fine: keep the reference in plain Python or numpy).
- Branch `v41-index`, small commits naming the decision. Do not push, do not merge.
- Mark anything needing a device `@pytest.mark.gpu` and list the command in `docs/mpk-v41-run.md`.
