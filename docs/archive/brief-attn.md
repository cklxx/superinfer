# Worker brief — ATTN: replace the SM90 torch fallback with a real kernel path

Repo `~/projects/superinfer`, worktree cut from `main` (`1f843fe`). Read `docs/brief-common.md`
first. You may change code; you may not change a frozen seam.

## The problem

On SM90 two roles still resolve to plain torch: `attention` → `torch_sparse_attention`
(`deepinfer/kernels.toml:64`) and `absorb_einsum` → `torch_bf16_einsum` (`:173`). That is the single
biggest performance gap on H200 and the owner has called it out twice.

## Your job

1. **Inventory what can be reused, with file paths.** Fetch and read, at a pinned commit, the SM90
   sparse/paged MLA entry points that exist today:
   - FlashInfer `python/flashinfer/mla.py` and `csrc/batch_mla_sm90_{plan,run}.cu` (page_size=1
     sparse MLA used by vLLM for GLM-5.3 on SM90),
   - FlashMLA at `ba89a34` — the last commit with Hopper sparse prefill/decode — and state exactly
     which functions exist, what KV layout they take, and whether they can serve V4.1's FP8 KV.
   - `vllm-project/FlashKDA` only if a KDA path is needed; it is not needed for V4.1.
   Write the inventory as a table in `docs/reports/attn-sm90.md` with repo, path, symbol, layout,
   dtype, and what it would take to call it from `attention_backend.py`.
2. **Implement the adapter, not the kernel.** Add a new option for the `attention` role in
   `deepinfer/kernels.toml` (`flashinfer_mla_sparse_sm90`), a resolver path in
   `deepinfer/model_executor/layers/attention_backend.py` that calls FlashInfer when the package
   imports and the platform declares `cuda_runtime`, and keeps `torch_sparse_attention` as the last
   fallback. The option must be ordered before the torch one and gated on a new capability
   (e.g. `flashinfer_mla_sparse`), so `sm90` gains it only when the build actually provides it.
3. **Prove it without an H200.** Two tests, both on this machine:
   - a resolver test: with the capability present, SM90 selects the FlashInfer option and the reason
     string names it; with the capability absent, it selects torch. This must fail on the old table.
   - a shape/contract test with a stub module injected into `sys.modules` that asserts the exact
     arguments your adapter passes (page table, seq lens, block size, scale) against a recorded
     signature. If FlashInfer cannot be pip-installed here, the stub is the test.
4. **State the truth about validation.** In the report: which of these steps needs an H200 and which
   is proven here, and the exact command a person runs on the rented node to accept or reject it.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/python -m superinfer.kernels.probe && .venv/bin/pytest -q tests/server/kernels tests/server/sm90
```

## Report

`docs/reports/attn-sm90.md`: the inventory table, LOC changed, the resolver test result, the stub
contract test, what still needs H200, and the one thing that could make this approach fail.
