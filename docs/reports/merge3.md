# MERGE3: green main, land `opt-fuse`

Branch `merge3`, cut from `main` at `cda727f`. Two commits:

- `be9a9b9` toxicity: decode_index resolved per layer from the kernel table, plus the moved anchors.
- `f35577a` Merge opt-fuse.

## 1. The five toxicity tests

**The cause is not the one the brief names.** On the static SM90 profile (platform-row capabilities only,
which is what `bench/tox` builds), idx-dec did not change any resolution the graph uses. Page 64 without
candidates still resolves to `fp8_fp4_paged_mqa_logits`, and page 128 still resolves to
`torch_candidate_mqa_logits`. All five failures were one `LookupError`. idx-dec rewrote
`MQA._compute_decode_p_sum`, so two call-site anchors in `bench/tox/model.py` matched no line:
`return deep_gemm.fp8_fp4_paged_mqa_logits(` became `dense = deep_gemm.fp8_fp4_paged_mqa_logits(`, and
`return torch_candidate_mqa_logits(` became `return paged_logits(`. The `idx-dec` merge changes the
resolution only when a `triton_indexer` capability is detected (a real H200 with Triton). There, page-128
layers resolve to `triton_paged_mqa_logits`.

The model fix: `_decode_index(layer)` used to hard-code "page 64 and no candidates → paged, else torch".
It now calls `kernels.select("decode_index", page_size=layer.index_page, candidates=layer.candidate_consumer)`
on `build_profile("sm90")` (`sm90_kernels()`). `check_roles` records the resolution of every index layer as
`decode_index(layer=N)` in `graph.roles`. It raises on any option the graph has no ops for
(`triton_paged_mqa_logits`, `fp8_paged_mqa_logits+candidate_gather`), so a table change still fails loudly.
The candidate torch op now counts only layers that actually resolve to torch.

| test | what it now derives (comment in the test) |
|---|---|
| `test_every_call_site_resolves_to_its_anchor` | Unchanged assertion. It failed on the two stale anchors, which now follow `index_attn.py`'s dispatch. |
| `test_calls_and_launches_per_step` | `index.torch_logits_dense` / `_candidate` / `index.paged_logits` call counts = number of index layers whose resolved `decode_index` (from `graph.roles`) is torch-without-candidates / torch-with-candidates / paged. Step launches = 3930 source-read launches outside the decode logits + 1 per paged call + 31 per torch call (one 8-row chunk). mHC counts, `attn.torch_sparse_decode` launches and the share sum are unchanged. |
| `test_dense_torch_indexer_scales_with_max_model_len_not_context` | Whether a dense torch row exists comes from the resolution. If no layer resolves there, the test asserts the row is absent. Otherwise bytes scale ×8 with `max_model_len` and are flat in context (new assertion). |
| `test_routed_expert_bytes_follow_the_touched_experts` | Unchanged: touched experts come from `Dims`. It failed only because `estimate_rows` formats the stale site. |
| `test_static_cli_writes_the_artifact` | `artifact["roles"] == graph.roles`, and it contains `sm90_kernels().names()`. This replaces the literal `candidate_index == "torch_candidate_mqa_logits"`. |

After the merge, `SM90_ROLES` also pins `rope_cast = rotary+per_token_cast` and `index_topk = topk+convert_kv_index`.
Those are the unfused chains the graph models (`attn.rope_conj`+`attn.context_cast`, `index.topk`+`index.convert_kv_index`).
If a platform-row capability ever selects the Triton fusions, the graph fails instead of silently mis-modelling.

## 2. Conflict resolution

| file | resolution |
|---|---|
| `deepinfer/kernels.toml` | Both build capabilities are declared (`triton_indexer` from main, `triton_fused_small` from opt-fuse). The `rope_cast` / `index_topk` roles auto-merged, each with its Triton option first, gated on `requires = ["triton_fused_small"]`. All five SM90 `decode_index` options from main are kept. |
| `deepinfer/platform.py` | `_BUILD_CAPABILITIES` is the union: `flashinfer_mla_sparse`, `triton_indexer` (main's two-symbol form), `triton_fused_small`. |
| `bench/small/_runner.py` | One runner, main's declarative `Op`. Added from opt-fuse: cached `deepinfer_ops()` TileLang baseline (SM90 profile pinned, PDL no-op'd), `dequant`, `FP8_STEP` (2⁻³, quantized vs quantized), per-shape `tol`, and a `fusion_table` (fused vs every other impl, graph time and launches). |
| `bench/small/run_all.py` | Main's discover-every-`OP` loop plus opt-fuse's re-exec under `.venv-gpu` when torch is missing. It prints the fused-vs-chain table. The three opt-fuse benches (`fused_norm_quant`, `fused_rope_cast`, `fused_topk_remap`) are ported onto `Op`, with torch / tilelang / unfused / fused impls. All 11 ops are registered, and `tests/server/bench/test_small.py` expects all 11. |
| `tests/server/lab/test_run.py` | Main's derived form (`fallback_roles == fallbacks`, `fallback_hits == len(fallbacks)`). opt-fuse's literal `== 5` is dropped. The derived form picks up the two new unfused roles on its own. |

The ported benches keep opt-fuse's cases, variants and error metrics. The tolerances are now enforced (opt-fuse
only reported them): bf16 q-side `BF16_OUT`, FP8 outputs `FP8_STEP`, top-k slots exact. The tilelang
`norm` baseline has a dequantized error of up to 0.100 against the torch chain, the same value opt-fuse
recorded. It is under 2⁻³ and passes.

## 3. Gate

`scripts/gate.sh`, three runs in a row on the merged tree (`.venv` → main checkout's CPU venv):

| run | exit | tail |
|---|---|---|
| 1 | 0 | `1078 passed, 184 skipped, 1 warning in 37.89s` |
| 2 | 0 | `1078 passed, 184 skipped, 1 warning in 37.87s` |
| 3 | 0 | `1078 passed, 184 skipped, 1 warning in 37.77s` |

Each run printed `imported 60 modules` and `8 routes`. The acceptance command
(`scripts/gate.sh && .venv/bin/pytest -q tests/server/bench tests/server/lab tests/server/kernels`) exited 0:
`224 passed, 82 skipped`. `test_small` (CPU run_all, skipped in the CPU venv) also passes under `.venv-gpu`: `1 passed`.

## 4. Microbench

`.venv/bin/python bench/small/run_all.py --device cuda` (re-executes under `.venv-gpu`, which is linked to
OPTFUSE's: torch 2.14.1+cu130, Triton 3.8.0, TileLang 0.1.15, tile-kernels 2.1.0). Device: RTX 4070 Ti SUPER
(SM89), driver 615.71.09. There is no H200 here, so these are SM89 numbers. Graph times come from replaying
200 captured calls, not the 20 opt-fuse used, so they differ slightly from `opt-fuse.md`.

- **Before** (this branch at `cda727f`, before either commit): 96 rows over 8 ops, 0 failed. Launch floor 0.74 µs graph, copy peak 614 GB/s.
- **After** (merged): 264 rows over 11 ops, 0 failed. Launch floor 0.73 µs graph, copy peak 614 GB/s.
- The 96 pre-existing rows match one for one. The per-op median graph-time ratio after/before is 0.93–1.05, which is run-to-run noise; those ops' code is unchanged.

Artifacts: `docs/reports/artifacts/merge3/{before,after}.json`.

### Fused kernels against the chains they replace (graph µs per call)

| op | shape | fused graph µs | fused kernels | vs | their graph µs | their kernels | saved µs | saved % |
|---|---|--:|--:|---|--:|--:|--:|--:|
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=1 | 1.66 | 1 | torch | 29.55 | 21 | +27.88 | +94% |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=1 | 1.66 | 1 | tilelang | 2.02 | 1 | +0.36 | +18% |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=1 | 1.66 | 1 | unfused | 2.76 | 2 | +1.10 | +40% |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=8 | 1.74 | 1 | torch | 30.60 | 21 | +28.86 | +94% |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=8 | 1.74 | 1 | tilelang | 2.00 | 1 | +0.26 | +13% |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=8 | 1.74 | 1 | unfused | 2.77 | 2 | +1.03 | +37% |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=32 | 1.72 | 1 | torch | 32.09 | 21 | +30.38 | +95% |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=32 | 1.72 | 1 | tilelang | 2.06 | 1 | +0.35 | +17% |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=32 | 1.72 | 1 | unfused | 2.87 | 2 | +1.16 | +40% |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=1 | 1.76 | 1 | torch | 29.67 | 21 | +27.91 | +94% |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=1 | 1.76 | 1 | tilelang | 2.25 | 1 | +0.48 | +21% |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=1 | 1.76 | 1 | unfused | 2.86 | 2 | +1.10 | +38% |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=8 | 1.85 | 1 | torch | 33.56 | 21 | +31.71 | +94% |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=8 | 1.85 | 1 | tilelang | 2.27 | 1 | +0.41 | +18% |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=8 | 1.85 | 1 | unfused | 3.00 | 2 | +1.15 | +38% |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=32 | 2.50 | 1 | torch | 39.64 | 21 | +37.15 | +94% |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=32 | 2.50 | 1 | tilelang | 2.35 | 1 | -0.15 | -6% |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=32 | 2.50 | 1 | unfused | 3.61 | 2 | +1.11 | +31% |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=1 | 2.11 | 1 | torch | 30.61 | 22 | +28.50 | +93% |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=1 | 2.11 | 1 | tilelang | 1.94 | 1 | -0.17 | -9% |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=1 | 2.11 | 1 | unfused | 3.32 | 2 | +1.21 | +36% |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=8 | 2.10 | 1 | torch | 33.79 | 22 | +31.70 | +94% |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=8 | 2.10 | 1 | tilelang | 1.97 | 1 | -0.13 | -7% |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=8 | 2.10 | 1 | unfused | 3.34 | 2 | +1.24 | +37% |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=32 | 2.28 | 1 | torch | 38.49 | 22 | +36.21 | +94% |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=32 | 2.28 | 1 | tilelang | 2.11 | 1 | -0.17 | -8% |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=32 | 2.28 | 1 | unfused | 3.53 | 2 | +1.25 | +36% |
| fused_rope_cast | chain=q tokens=1 heads=64 head_dim=512 | 1.66 | 1 | torch | 33.70 | 21 | +32.04 | +95% |
| fused_rope_cast | chain=q tokens=1 heads=64 head_dim=512 | 1.66 | 1 | tilelang | 1.43 | 1 | -0.24 | -16% |
| fused_rope_cast | chain=q tokens=1 heads=64 head_dim=512 | 1.66 | 1 | unfused | 2.98 | 2 | +1.31 | +44% |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=512 | 1.61 | 1 | torch | 41.40 | 27 | +39.79 | +96% |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=512 | 1.61 | 1 | tilelang | 2.99 | 2 | +1.38 | +46% |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=512 | 1.61 | 1 | unfused | 2.83 | 2 | +1.22 | +43% |
| fused_rope_cast | chain=q tokens=8 heads=64 head_dim=512 | 1.81 | 1 | torch | 36.75 | 21 | +34.94 | +95% |
| fused_rope_cast | chain=q tokens=8 heads=64 head_dim=512 | 1.81 | 1 | tilelang | 1.89 | 1 | +0.08 | +4% |
| fused_rope_cast | chain=q tokens=8 heads=64 head_dim=512 | 1.81 | 1 | unfused | 3.44 | 2 | +1.63 | +47% |
| fused_rope_cast | chain=out tokens=8 heads=64 head_dim=512 | 2.10 | 1 | torch | 45.08 | 27 | +42.98 | +95% |
| fused_rope_cast | chain=out tokens=8 heads=64 head_dim=512 | 2.10 | 1 | tilelang | 3.18 | 2 | +1.08 | +34% |
| fused_rope_cast | chain=out tokens=8 heads=64 head_dim=512 | 2.10 | 1 | unfused | 3.42 | 2 | +1.32 | +39% |
| fused_rope_cast | chain=q tokens=32 heads=64 head_dim=512 | 3.24 | 1 | torch | 53.93 | 21 | +50.69 | +94% |
| fused_rope_cast | chain=q tokens=32 heads=64 head_dim=512 | 3.24 | 1 | tilelang | 3.87 | 1 | +0.62 | +16% |
| fused_rope_cast | chain=q tokens=32 heads=64 head_dim=512 | 3.24 | 1 | unfused | 6.11 | 2 | +2.87 | +47% |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=512 | 3.67 | 1 | torch | 61.81 | 27 | +58.14 | +94% |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=512 | 3.67 | 1 | tilelang | 4.37 | 2 | +0.71 | +16% |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=512 | 3.67 | 1 | unfused | 5.82 | 2 | +2.16 | +37% |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=64 | 1.58 | 1 | torch | 42.20 | 27 | +40.62 | +96% |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=64 | 1.58 | 1 | tilelang | 2.93 | 2 | +1.35 | +46% |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=64 | 1.58 | 1 | unfused | 2.81 | 2 | +1.24 | +44% |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=64 | 2.51 | 1 | torch | 43.17 | 27 | +40.66 | +94% |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=64 | 2.51 | 1 | tilelang | 3.08 | 2 | +0.57 | +18% |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=64 | 2.51 | 1 | unfused | 5.08 | 2 | +2.57 | +51% |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=128 | 1.57 | 1 | torch | 40.67 | 27 | +39.10 | +96% |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=128 | 1.57 | 1 | tilelang | 2.98 | 2 | +1.41 | +47% |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=128 | 1.57 | 1 | unfused | 2.80 | 2 | +1.23 | +44% |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=128 | 2.57 | 1 | torch | 46.30 | 27 | +43.73 | +94% |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=128 | 2.57 | 1 | tilelang | 3.25 | 2 | +0.68 | +21% |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=128 | 2.57 | 1 | unfused | 5.03 | 2 | +2.46 | +49% |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=192 | 1.56 | 1 | torch | 42.93 | 27 | +41.37 | +96% |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=192 | 1.56 | 1 | tilelang | 2.93 | 2 | +1.37 | +47% |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=192 | 1.56 | 1 | unfused | 2.81 | 2 | +1.24 | +44% |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=192 | 2.83 | 1 | torch | 49.94 | 27 | +47.10 | +94% |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=192 | 2.83 | 1 | tilelang | 3.45 | 2 | +0.61 | +18% |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=192 | 2.83 | 1 | unfused | 4.95 | 2 | +2.11 | +43% |
| fused_topk_remap | k=128 width=2048 batch=1 | 4.68 | 1 | torch | 45.11 | 20 | +40.43 | +90% |
| fused_topk_remap | k=128 width=2048 batch=1 | 4.68 | 1 | tilelang | 5.74 | 2 | +1.06 | +18% |
| fused_topk_remap | k=128 width=2048 batch=1 | 4.68 | 1 | unfused | 5.67 | 2 | +0.99 | +17% |
| fused_topk_remap | k=128 width=2048 batch=8 | 4.74 | 1 | torch | 51.89 | 21 | +47.15 | +91% |
| fused_topk_remap | k=128 width=2048 batch=8 | 4.74 | 1 | tilelang | 5.78 | 2 | +1.04 | +18% |
| fused_topk_remap | k=128 width=2048 batch=8 | 4.74 | 1 | unfused | 5.72 | 2 | +0.98 | +17% |
| fused_topk_remap | k=128 width=2048 batch=32 | 4.78 | 1 | torch | 53.58 | 21 | +48.80 | +91% |
| fused_topk_remap | k=128 width=2048 batch=32 | 4.78 | 1 | tilelang | 5.84 | 2 | +1.06 | +18% |
| fused_topk_remap | k=128 width=2048 batch=32 | 4.78 | 1 | unfused | 5.75 | 2 | +0.97 | +17% |
| fused_topk_remap | k=128 width=8192 batch=1 | 7.37 | 1 | torch | 66.44 | 20 | +59.07 | +89% |
| fused_topk_remap | k=128 width=8192 batch=1 | 7.37 | 1 | tilelang | 8.65 | 2 | +1.28 | +15% |
| fused_topk_remap | k=128 width=8192 batch=1 | 7.37 | 1 | unfused | 8.58 | 2 | +1.21 | +14% |
| fused_topk_remap | k=128 width=8192 batch=8 | 6.93 | 1 | torch | 74.33 | 21 | +67.39 | +91% |
| fused_topk_remap | k=128 width=8192 batch=8 | 6.93 | 1 | tilelang | 8.15 | 2 | +1.22 | +15% |
| fused_topk_remap | k=128 width=8192 batch=8 | 6.93 | 1 | unfused | 8.04 | 2 | +1.10 | +14% |
| fused_topk_remap | k=128 width=8192 batch=32 | 10.06 | 1 | torch | 71.21 | 21 | +61.15 | +86% |
| fused_topk_remap | k=128 width=8192 batch=32 | 10.06 | 1 | tilelang | 10.56 | 2 | +0.50 | +5% |
| fused_topk_remap | k=128 width=8192 batch=32 | 10.06 | 1 | unfused | 10.49 | 2 | +0.43 | +4% |
| fused_topk_remap | k=128 width=32768 batch=1 | 8.77 | 1 | torch | 59.35 | 38 | +50.58 | +85% |
| fused_topk_remap | k=128 width=32768 batch=1 | 8.77 | 1 | tilelang | 9.95 | 2 | +1.18 | +12% |
| fused_topk_remap | k=128 width=32768 batch=1 | 8.77 | 1 | unfused | 9.87 | 2 | +1.10 | +11% |
| fused_topk_remap | k=128 width=32768 batch=8 | 10.47 | 1 | torch | 64.48 | 39 | +54.00 | +84% |
| fused_topk_remap | k=128 width=32768 batch=8 | 10.47 | 1 | tilelang | 11.68 | 2 | +1.20 | +10% |
| fused_topk_remap | k=128 width=32768 batch=8 | 10.47 | 1 | unfused | 11.65 | 2 | +1.18 | +10% |
| fused_topk_remap | k=128 width=32768 batch=32 | 21.23 | 1 | torch | 86.80 | 39 | +65.57 | +76% |
| fused_topk_remap | k=128 width=32768 batch=32 | 21.23 | 1 | tilelang | 22.51 | 2 | +1.27 | +6% |
| fused_topk_remap | k=128 width=32768 batch=32 | 21.23 | 1 | unfused | 22.46 | 2 | +1.23 | +5% |
| fused_topk_remap | k=512 width=2048 batch=1 | 4.34 | 1 | torch | 67.11 | 20 | +62.77 | +94% |
| fused_topk_remap | k=512 width=2048 batch=1 | 4.34 | 1 | tilelang | 5.32 | 2 | +0.98 | +18% |
| fused_topk_remap | k=512 width=2048 batch=1 | 4.34 | 1 | unfused | 5.43 | 2 | +1.09 | +20% |
| fused_topk_remap | k=512 width=2048 batch=8 | 4.38 | 1 | torch | 70.33 | 21 | +65.95 | +94% |
| fused_topk_remap | k=512 width=2048 batch=8 | 4.38 | 1 | tilelang | 5.35 | 2 | +0.97 | +18% |
| fused_topk_remap | k=512 width=2048 batch=8 | 4.38 | 1 | unfused | 5.39 | 2 | +1.01 | +19% |
| fused_topk_remap | k=512 width=2048 batch=32 | 4.41 | 1 | torch | 67.39 | 21 | +62.98 | +93% |
| fused_topk_remap | k=512 width=2048 batch=32 | 4.41 | 1 | tilelang | 5.44 | 2 | +1.03 | +19% |
| fused_topk_remap | k=512 width=2048 batch=32 | 4.41 | 1 | unfused | 5.42 | 2 | +1.01 | +19% |
| fused_topk_remap | k=512 width=8192 batch=1 | 8.70 | 1 | torch | 77.60 | 20 | +68.91 | +89% |
| fused_topk_remap | k=512 width=8192 batch=1 | 8.70 | 1 | tilelang | 9.74 | 2 | +1.04 | +11% |
| fused_topk_remap | k=512 width=8192 batch=1 | 8.70 | 1 | unfused | 9.77 | 2 | +1.07 | +11% |
| fused_topk_remap | k=512 width=8192 batch=8 | 8.77 | 1 | torch | 91.13 | 21 | +82.36 | +90% |
| fused_topk_remap | k=512 width=8192 batch=8 | 8.77 | 1 | tilelang | 9.84 | 2 | +1.07 | +11% |
| fused_topk_remap | k=512 width=8192 batch=8 | 8.77 | 1 | unfused | 9.90 | 2 | +1.13 | +11% |
| fused_topk_remap | k=512 width=8192 batch=32 | 10.06 | 1 | torch | 94.59 | 21 | +84.54 | +89% |
| fused_topk_remap | k=512 width=8192 batch=32 | 10.06 | 1 | tilelang | 10.54 | 2 | +0.48 | +5% |
| fused_topk_remap | k=512 width=8192 batch=32 | 10.06 | 1 | unfused | 10.63 | 2 | +0.57 | +5% |
| fused_topk_remap | k=512 width=32768 batch=1 | 15.05 | 1 | torch | 72.68 | 38 | +57.64 | +79% |
| fused_topk_remap | k=512 width=32768 batch=1 | 15.05 | 1 | tilelang | 15.86 | 2 | +0.81 | +5% |
| fused_topk_remap | k=512 width=32768 batch=1 | 15.05 | 1 | unfused | 15.88 | 2 | +0.83 | +5% |
| fused_topk_remap | k=512 width=32768 batch=8 | 13.12 | 1 | torch | 79.36 | 39 | +66.24 | +83% |
| fused_topk_remap | k=512 width=32768 batch=8 | 13.12 | 1 | tilelang | 13.93 | 2 | +0.81 | +6% |
| fused_topk_remap | k=512 width=32768 batch=8 | 13.12 | 1 | unfused | 14.02 | 2 | +0.90 | +6% |
| fused_topk_remap | k=512 width=32768 batch=32 | 22.61 | 1 | torch | 102.43 | 39 | +79.83 | +78% |
| fused_topk_remap | k=512 width=32768 batch=32 | 22.61 | 1 | tilelang | 23.73 | 2 | +1.12 | +5% |
| fused_topk_remap | k=512 width=32768 batch=32 | 22.61 | 1 | unfused | 23.78 | 2 | +1.17 | +5% |
| fused_topk_remap | k=512 width=131072 batch=1 | 19.16 | 1 | torch | 79.83 | 38 | +60.67 | +76% |
| fused_topk_remap | k=512 width=131072 batch=1 | 19.16 | 1 | tilelang | 20.23 | 2 | +1.06 | +5% |
| fused_topk_remap | k=512 width=131072 batch=1 | 19.16 | 1 | unfused | 20.28 | 2 | +1.12 | +6% |
| fused_topk_remap | k=512 width=131072 batch=8 | 29.16 | 1 | torch | 105.61 | 39 | +76.45 | +72% |
| fused_topk_remap | k=512 width=131072 batch=8 | 29.16 | 1 | tilelang | 30.24 | 2 | +1.09 | +4% |
| fused_topk_remap | k=512 width=131072 batch=8 | 29.16 | 1 | unfused | 30.41 | 2 | +1.25 | +4% |
| fused_topk_remap | k=512 width=131072 batch=32 | 76.43 | 1 | torch | 194.31 | 39 | +117.88 | +61% |
| fused_topk_remap | k=512 width=131072 batch=32 | 76.43 | 1 | tilelang | 77.21 | 2 | +0.78 | +1% |
| fused_topk_remap | k=512 width=131072 batch=32 | 76.43 | 1 | unfused | 77.61 | 2 | +1.17 | +2% |

These rows mirror opt-fuse's conclusions. `rope_cast` (out side) and `index_topk` save one launch and
0.5–1.4 µs against today's TileLang chain at every shape. `norm_quant` saves no launch (TileLang `norm` is
already one kernel), and it is within ±0.5 µs of TileLang, slower on the residual shapes. So it stays
unregistered. The q-side `norm_rope_cast` is also one kernel on both sides, and it loses at t1.

<details><summary>After: full table (264 rows)</summary>

device: NVIDIA GeForce RTX 4070 Ti SUPER sm89 driver 615.71.09 torch 2.14.1+cu130 triton 3.8.0
floors: launch 4.22 µs eager / 0.73 µs graph, copy peak 614 GB/s
| op | shape | impl | kernels | eager µs | graph µs | GB/s | items/s | max err | tol | ok | bound |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|---|---|
| causal_conv1d | hidden=4096 tokens=1 | torch | 6 | 53.40 | 6.44 | 16.5 | - | 4.43e-03 | 1.6e-02 | yes | launch |
| causal_conv1d | hidden=4096 tokens=1 | triton | 1 | 22.59 | 1.68 | 63.5 | - | 2.52e-03 | 1.6e-02 | yes | latency |
| causal_conv1d | hidden=4096 tokens=32 | torch | 6 | 79.34 | 19.40 | 110.2 | - | 5.50e-03 | 1.6e-02 | yes | latency |
| causal_conv1d | hidden=4096 tokens=32 | triton | 1 | 22.70 | 3.99 | 535.9 | - | 2.16e-03 | 1.6e-02 | yes | bw |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=1 | torch | 21 | 277.71 | 29.55 | 0.2 | - | 0.00e+00 | 1.2e-01 | yes | launch |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=1 | tilelang | 1 | 52.23 | 2.02 | 3.2 | - | 3.57e-02 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=1 | unfused | 2 | 108.45 | 2.76 | 2.3 | - | 0.00e+00 | 1.2e-01 | yes | launch |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=1 | fused | 1 | 61.19 | 1.66 | 3.9 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=8 | torch | 21 | 280.56 | 30.60 | 1.1 | - | 0.00e+00 | 1.2e-01 | yes | launch |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=8 | tilelang | 1 | 50.59 | 2.00 | 16.8 | - | 5.56e-02 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=8 | unfused | 2 | 108.65 | 2.77 | 12.1 | - | 0.00e+00 | 1.2e-01 | yes | launch |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=8 | fused | 1 | 61.68 | 1.74 | 19.3 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=32 | torch | 21 | 292.73 | 32.09 | 4.0 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=32 | tilelang | 1 | 49.88 | 2.06 | 61.5 | - | 1.11e-01 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=32 | unfused | 2 | 106.60 | 2.87 | 44.1 | - | 0.00e+00 | 1.2e-01 | yes | launch |
| fused_norm_quant | site=q_a_norm hidden=1280 residual=False return_bf16=False tokens=32 | fused | 1 | 60.05 | 1.72 | 73.8 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=1 | torch | 21 | 288.67 | 29.67 | 1.2 | - | 0.00e+00 | 1.2e-01 | yes | launch |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=1 | tilelang | 1 | 62.65 | 2.25 | 16.0 | - | 6.67e-02 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=1 | unfused | 2 | 105.31 | 2.86 | 12.6 | - | 0.00e+00 | 1.2e-01 | yes | launch |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=1 | fused | 1 | 68.65 | 1.76 | 20.4 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=8 | torch | 21 | 284.05 | 33.56 | 6.5 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=8 | tilelang | 1 | 61.21 | 2.27 | 95.5 | - | 5.00e-02 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=8 | unfused | 2 | 110.14 | 3.00 | 72.0 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=8 | fused | 1 | 66.03 | 1.85 | 116.8 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=32 | torch | 21 | 293.09 | 39.64 | 21.1 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=32 | tilelang | 1 | 60.88 | 2.35 | 355.1 | - | 4.55e-02 | 1.2e-01 | yes | bw |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=32 | unfused | 2 | 107.56 | 3.61 | 231.2 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=hc_pre hidden=5120 residual=False return_bf16=True tokens=32 | fused | 1 | 66.89 | 2.50 | 334.4 | - | 0.00e+00 | 1.2e-01 | yes | bw |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=1 | torch | 22 | 289.21 | 30.61 | 1.2 | - | 0.00e+00 | 1.2e-01 | yes | launch |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=1 | tilelang | 1 | 61.67 | 1.94 | 19.1 | - | 6.67e-02 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=1 | unfused | 2 | 115.32 | 3.32 | 11.2 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=1 | fused | 1 | 69.33 | 2.11 | 17.5 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=8 | torch | 22 | 291.79 | 33.79 | 7.1 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=8 | tilelang | 1 | 60.17 | 1.97 | 121.4 | - | 6.25e-02 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=8 | unfused | 2 | 115.02 | 3.34 | 71.5 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=8 | fused | 1 | 68.25 | 2.10 | 113.8 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=32 | torch | 22 | 305.69 | 38.49 | 24.2 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=32 | tilelang | 1 | 60.02 | 2.11 | 440.5 | - | 5.56e-02 | 1.2e-01 | yes | bw |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=32 | unfused | 2 | 115.16 | 3.53 | 263.1 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_norm_quant | site=residual hidden=4096 residual=True return_bf16=False tokens=32 | fused | 1 | 68.92 | 2.28 | 407.9 | - | 0.00e+00 | 1.2e-01 | yes | bw |
| fused_rope_cast | chain=q tokens=1 heads=64 head_dim=512 | torch | 21 | 313.96 | 33.70 | 3.9 | - | 0.00e+00 | 7.8e-03 | yes | latency |
| fused_rope_cast | chain=q tokens=1 heads=64 head_dim=512 | tilelang | 1 | 46.45 | 1.43 | 92.0 | - | 6.99e-03 | 7.8e-03 | yes | launch |
| fused_rope_cast | chain=q tokens=1 heads=64 head_dim=512 | unfused | 2 | 79.81 | 2.98 | 44.1 | - | 0.00e+00 | 7.8e-03 | yes | latency |
| fused_rope_cast | chain=q tokens=1 heads=64 head_dim=512 | fused | 1 | 40.11 | 1.66 | 79.0 | - | 0.00e+00 | 7.8e-03 | yes | latency |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=512 | torch | 27 | 410.51 | 41.40 | 2.4 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=512 | tilelang | 2 | 84.67 | 2.99 | 33.3 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=512 | unfused | 2 | 97.56 | 2.83 | 35.2 | - | 0.00e+00 | 1.2e-01 | yes | launch |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=512 | fused | 1 | 57.75 | 1.61 | 61.9 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=q tokens=8 heads=64 head_dim=512 | torch | 21 | 313.69 | 36.75 | 28.6 | - | 0.00e+00 | 7.8e-03 | yes | latency |
| fused_rope_cast | chain=q tokens=8 heads=64 head_dim=512 | tilelang | 1 | 48.99 | 1.89 | 554.9 | - | 5.65e-03 | 7.8e-03 | yes | bw |
| fused_rope_cast | chain=q tokens=8 heads=64 head_dim=512 | unfused | 2 | 83.15 | 3.44 | 305.1 | - | 0.00e+00 | 7.8e-03 | yes | latency |
| fused_rope_cast | chain=q tokens=8 heads=64 head_dim=512 | fused | 1 | 40.84 | 1.81 | 580.3 | - | 0.00e+00 | 7.8e-03 | yes | bw |
| fused_rope_cast | chain=out tokens=8 heads=64 head_dim=512 | torch | 27 | 416.72 | 45.08 | 17.7 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=8 heads=64 head_dim=512 | tilelang | 2 | 84.34 | 3.18 | 250.6 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=8 heads=64 head_dim=512 | unfused | 2 | 94.05 | 3.42 | 232.8 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=8 heads=64 head_dim=512 | fused | 1 | 56.98 | 2.10 | 379.4 | - | 0.00e+00 | 1.2e-01 | yes | bw |
| fused_rope_cast | chain=q tokens=32 heads=64 head_dim=512 | torch | 21 | 315.96 | 53.93 | 77.9 | - | 0.00e+00 | 7.8e-03 | yes | latency |
| fused_rope_cast | chain=q tokens=32 heads=64 head_dim=512 | tilelang | 1 | 46.29 | 3.87 | 1086.3 | - | 6.02e-03 | 7.8e-03 | yes | bw |
| fused_rope_cast | chain=q tokens=32 heads=64 head_dim=512 | unfused | 2 | 75.99 | 6.11 | 687.5 | - | 3.01e-03 | 7.8e-03 | yes | bw |
| fused_rope_cast | chain=q tokens=32 heads=64 head_dim=512 | fused | 1 | 39.33 | 3.24 | 1295.9 | - | 3.01e-03 | 7.8e-03 | yes | bw |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=512 | torch | 27 | 433.87 | 61.81 | 51.6 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=512 | tilelang | 2 | 83.14 | 4.37 | 728.6 | - | 0.00e+00 | 1.2e-01 | yes | bw |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=512 | unfused | 2 | 94.89 | 5.82 | 547.3 | - | 0.00e+00 | 1.2e-01 | yes | bw |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=512 | fused | 1 | 55.75 | 3.67 | 869.5 | - | 0.00e+00 | 1.2e-01 | yes | bw |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=64 | torch | 27 | 410.14 | 42.20 | 0.3 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=64 | tilelang | 2 | 81.09 | 2.93 | 4.4 | - | 0.00e+00 | 1.2e-01 | yes | launch |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=64 | unfused | 2 | 96.09 | 2.81 | 4.5 | - | 0.00e+00 | 1.2e-01 | yes | launch |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=64 | fused | 1 | 55.35 | 1.58 | 8.1 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=64 | torch | 27 | 420.93 | 43.17 | 9.5 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=64 | tilelang | 2 | 78.52 | 3.08 | 133.0 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=64 | unfused | 2 | 93.23 | 5.08 | 80.6 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=64 | fused | 1 | 54.51 | 2.51 | 163.0 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=128 | torch | 27 | 411.72 | 40.67 | 0.6 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=128 | tilelang | 2 | 79.89 | 2.98 | 8.4 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=128 | unfused | 2 | 92.63 | 2.80 | 9.0 | - | 0.00e+00 | 1.2e-01 | yes | launch |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=128 | fused | 1 | 54.45 | 1.57 | 16.0 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=128 | torch | 27 | 410.63 | 46.30 | 17.3 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=128 | tilelang | 2 | 82.25 | 3.25 | 247.0 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=128 | unfused | 2 | 95.25 | 5.03 | 159.6 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=128 | fused | 1 | 57.72 | 2.57 | 312.1 | - | 0.00e+00 | 1.2e-01 | yes | bw |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=192 | torch | 27 | 409.23 | 42.93 | 0.9 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=192 | tilelang | 2 | 81.56 | 2.93 | 12.9 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=192 | unfused | 2 | 96.32 | 2.81 | 13.5 | - | 0.00e+00 | 1.2e-01 | yes | launch |
| fused_rope_cast | chain=out tokens=1 heads=64 head_dim=192 | fused | 1 | 55.08 | 1.56 | 24.2 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=192 | torch | 27 | 417.00 | 49.94 | 24.3 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=192 | tilelang | 2 | 80.53 | 3.45 | 351.7 | - | 0.00e+00 | 1.2e-01 | yes | bw |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=192 | unfused | 2 | 96.25 | 4.95 | 245.1 | - | 0.00e+00 | 1.2e-01 | yes | latency |
| fused_rope_cast | chain=out tokens=32 heads=64 head_dim=192 | fused | 1 | 55.91 | 2.83 | 427.7 | - | 0.00e+00 | 1.2e-01 | yes | bw |
| fused_topk_remap | k=128 width=2048 batch=1 | torch | 20 | 329.50 | 45.11 | 0.2 | 4.54e+07 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=2048 batch=1 | tilelang | 2 | 74.41 | 5.74 | 1.5 | 3.57e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=2048 batch=1 | unfused | 2 | 76.47 | 5.67 | 1.6 | 3.61e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=2048 batch=1 | fused | 1 | 48.47 | 4.68 | 1.9 | 4.37e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=2048 batch=8 | torch | 21 | 321.39 | 51.89 | 1.4 | 3.16e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=2048 batch=8 | tilelang | 2 | 75.45 | 5.78 | 12.2 | 2.83e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=2048 batch=8 | unfused | 2 | 76.03 | 5.72 | 12.3 | 2.86e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=2048 batch=8 | fused | 1 | 48.99 | 4.74 | 14.9 | 3.46e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=2048 batch=32 | torch | 21 | 335.24 | 53.58 | 5.3 | 1.22e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=2048 batch=32 | tilelang | 2 | 76.17 | 5.84 | 48.4 | 1.12e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=2048 batch=32 | unfused | 2 | 77.42 | 5.75 | 49.2 | 1.14e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=2048 batch=32 | fused | 1 | 48.62 | 4.78 | 59.1 | 1.37e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=8192 batch=1 | torch | 20 | 325.41 | 66.44 | 0.5 | 1.23e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=8192 batch=1 | tilelang | 2 | 88.63 | 8.65 | 3.9 | 9.47e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=8192 batch=1 | unfused | 2 | 94.24 | 8.58 | 3.9 | 9.55e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=8192 batch=1 | fused | 1 | 60.90 | 7.37 | 4.6 | 1.11e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=8192 batch=8 | torch | 21 | 339.30 | 74.33 | 3.6 | 8.82e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=8192 batch=8 | tilelang | 2 | 87.46 | 8.15 | 33.2 | 8.04e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=8192 batch=8 | unfused | 2 | 88.13 | 8.04 | 33.6 | 8.15e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=8192 batch=8 | fused | 1 | 60.21 | 6.93 | 39.0 | 9.45e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=8192 batch=32 | torch | 21 | 323.07 | 71.21 | 15.2 | 3.68e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=8192 batch=32 | tilelang | 2 | 74.64 | 10.56 | 102.4 | 2.48e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=8192 batch=32 | unfused | 2 | 77.36 | 10.49 | 103.1 | 2.5e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=8192 batch=32 | fused | 1 | 48.31 | 10.06 | 107.5 | 2.61e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=32768 batch=1 | torch | 38 | 427.72 | 59.35 | 2.2 | 5.52e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=32768 batch=1 | tilelang | 2 | 88.17 | 9.95 | 13.4 | 3.29e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=32768 batch=1 | unfused | 2 | 91.23 | 9.87 | 13.5 | 3.32e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=32768 batch=1 | fused | 1 | 61.23 | 8.77 | 15.2 | 3.74e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=32768 batch=8 | torch | 39 | 424.02 | 64.48 | 16.6 | 4.07e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=32768 batch=8 | tilelang | 2 | 88.64 | 11.68 | 91.6 | 2.25e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=32768 batch=8 | unfused | 2 | 89.79 | 11.65 | 91.8 | 2.25e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=32768 batch=8 | fused | 1 | 61.28 | 10.47 | 102.1 | 2.5e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=32768 batch=32 | torch | 39 | 446.58 | 86.80 | 49.3 | 1.21e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=32768 batch=32 | tilelang | 2 | 90.99 | 22.51 | 190.0 | 4.66e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=32768 batch=32 | unfused | 2 | 91.20 | 22.46 | 190.4 | 4.67e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=128 width=32768 batch=32 | fused | 1 | 61.97 | 21.23 | 201.4 | 4.94e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=2048 batch=1 | torch | 20 | 321.72 | 67.11 | 0.1 | 3.05e+07 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=2048 batch=1 | tilelang | 2 | 75.89 | 5.32 | 1.9 | 3.85e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=2048 batch=1 | unfused | 2 | 77.69 | 5.43 | 1.9 | 3.77e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=2048 batch=1 | fused | 1 | 51.27 | 4.34 | 2.4 | 4.72e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=2048 batch=8 | torch | 21 | 321.70 | 70.33 | 1.2 | 2.33e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=2048 batch=8 | tilelang | 2 | 76.36 | 5.35 | 15.5 | 3.06e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=2048 batch=8 | unfused | 2 | 77.83 | 5.39 | 15.4 | 3.04e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=2048 batch=8 | fused | 1 | 48.93 | 4.38 | 19.0 | 3.74e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=2048 batch=32 | torch | 21 | 343.51 | 67.39 | 4.9 | 9.72e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=2048 batch=32 | tilelang | 2 | 75.57 | 5.44 | 61.0 | 1.2e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=2048 batch=32 | unfused | 2 | 78.96 | 5.42 | 61.2 | 1.21e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=2048 batch=32 | fused | 1 | 48.98 | 4.41 | 75.3 | 1.49e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=8192 batch=1 | torch | 20 | 340.53 | 77.60 | 0.5 | 1.06e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=8192 batch=1 | tilelang | 2 | 90.45 | 9.74 | 3.6 | 8.41e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=8192 batch=1 | unfused | 2 | 93.25 | 9.77 | 3.6 | 8.38e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=8192 batch=1 | fused | 1 | 61.82 | 8.70 | 4.1 | 9.42e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=8192 batch=8 | torch | 21 | 319.19 | 91.13 | 3.1 | 7.19e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=8192 batch=8 | tilelang | 2 | 87.77 | 9.84 | 28.7 | 6.66e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=8192 batch=8 | unfused | 2 | 89.72 | 9.90 | 28.6 | 6.62e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=8192 batch=8 | fused | 1 | 62.64 | 8.77 | 32.2 | 7.47e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=8192 batch=32 | torch | 21 | 323.29 | 94.59 | 11.9 | 2.77e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=8192 batch=32 | tilelang | 2 | 80.39 | 10.54 | 107.3 | 2.49e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=8192 batch=32 | unfused | 2 | 78.97 | 10.63 | 106.4 | 2.47e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=8192 batch=32 | fused | 1 | 49.64 | 10.06 | 112.4 | 2.61e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=32768 batch=1 | torch | 38 | 432.42 | 72.68 | 1.9 | 4.51e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=32768 batch=1 | tilelang | 2 | 93.03 | 15.86 | 8.5 | 2.07e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=32768 batch=1 | unfused | 2 | 91.35 | 15.88 | 8.5 | 2.06e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=32768 batch=1 | fused | 1 | 61.17 | 15.05 | 9.0 | 2.18e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=32768 batch=8 | torch | 39 | 429.69 | 79.36 | 13.6 | 3.3e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=32768 batch=8 | tilelang | 2 | 90.48 | 13.93 | 77.6 | 1.88e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=32768 batch=8 | unfused | 2 | 91.20 | 14.02 | 77.2 | 1.87e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=32768 batch=8 | fused | 1 | 62.35 | 13.12 | 82.4 | 2e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=32768 batch=32 | torch | 39 | 429.91 | 102.43 | 42.2 | 1.02e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=32768 batch=32 | tilelang | 2 | 90.12 | 23.73 | 182.3 | 4.42e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=32768 batch=32 | unfused | 2 | 90.32 | 23.78 | 181.9 | 4.41e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=32768 batch=32 | fused | 1 | 62.05 | 22.61 | 191.3 | 4.64e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=131072 batch=1 | torch | 38 | 426.68 | 79.83 | 6.7 | 1.64e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=131072 batch=1 | tilelang | 2 | 88.84 | 20.23 | 26.4 | 6.48e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=131072 batch=1 | unfused | 2 | 92.20 | 20.28 | 26.4 | 6.46e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=131072 batch=1 | fused | 1 | 61.39 | 19.16 | 27.9 | 6.84e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=131072 batch=8 | torch | 39 | 434.66 | 105.61 | 40.5 | 9.93e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=131072 batch=8 | tilelang | 2 | 94.01 | 30.24 | 141.4 | 3.47e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=131072 batch=8 | unfused | 2 | 91.72 | 30.41 | 140.6 | 3.45e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=131072 batch=8 | fused | 1 | 62.30 | 29.16 | 146.7 | 3.6e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=131072 batch=32 | torch | 39 | 424.51 | 194.31 | 88.0 | 2.16e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=131072 batch=32 | tilelang | 2 | 89.84 | 77.21 | 221.5 | 5.43e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=131072 batch=32 | unfused | 2 | 90.91 | 77.61 | 220.4 | 5.4e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| fused_topk_remap | k=512 width=131072 batch=32 | fused | 1 | 77.09 | 76.43 | 223.8 | 5.49e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| group_quant | hidden=7168 group=128 tokens=1 | torch | 8 | 114.62 | 11.15 | 1.9 | - | 3.17e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=7168 group=128 tokens=1 | triton | 1 | 27.51 | 1.20 | 18.2 | - | 3.17e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=7168 group=128 tokens=8 | torch | 8 | 109.30 | 11.91 | 14.6 | - | 3.34e-02 | 7.0e-02 | yes | latency |
| group_quant | hidden=7168 group=128 tokens=8 | triton | 1 | 27.98 | 1.27 | 137.1 | - | 3.34e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=7168 group=128 tokens=32 | torch | 8 | 117.70 | 14.47 | 48.0 | - | 2.79e-02 | 7.0e-02 | yes | latency |
| group_quant | hidden=7168 group=128 tokens=32 | triton | 1 | 28.16 | 1.55 | 449.7 | - | 2.79e-02 | 7.0e-02 | yes | bw |
| group_quant | hidden=4096 group=128 tokens=1 | torch | 8 | 110.68 | 11.23 | 1.1 | - | 3.50e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=4096 group=128 tokens=1 | triton | 1 | 27.22 | 1.19 | 10.4 | - | 3.50e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=4096 group=128 tokens=8 | torch | 8 | 109.67 | 11.58 | 8.6 | - | 3.17e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=4096 group=128 tokens=8 | triton | 1 | 27.85 | 1.26 | 78.6 | - | 3.17e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=4096 group=128 tokens=32 | torch | 8 | 110.21 | 12.60 | 31.5 | - | 2.79e-02 | 7.0e-02 | yes | latency |
| group_quant | hidden=4096 group=128 tokens=32 | triton | 1 | 27.67 | 1.41 | 282.7 | - | 2.79e-02 | 7.0e-02 | yes | launch |
| kpool_compress | tokens=1 | torch | 25 | 366.26 | 38.14 | 0.1 | - | 3.60e-02 | 7.8e-02 | yes | latency |
| kpool_compress | tokens=1 | triton | 1 | 19.30 | 1.66 | 2.5 | - | 3.60e-02 | 7.8e-02 | yes | latency |
| kpool_compress | tokens=32 | torch | 25 | 363.39 | 45.29 | 0.4 | - | 3.39e-02 | 7.8e-02 | yes | latency |
| kpool_compress | tokens=32 | triton | 1 | 19.05 | 1.65 | 11.8 | - | 3.39e-02 | 7.8e-02 | yes | latency |
| kv_insert | pages=1 tokens=1 | torch | 2 | 27.09 | 3.63 | 0.6 | - | 0.00e+00 | 0.0e+00 | yes | latency |
| kv_insert | pages=1 tokens=1 | triton | 1 | 13.53 | 1.28 | 1.8 | - | 0.00e+00 | 0.0e+00 | yes | launch |
| kv_insert | pages=1 tokens=32 | torch | 2 | 26.70 | 3.83 | 19.3 | - | 0.00e+00 | 0.0e+00 | yes | latency |
| kv_insert | pages=1 tokens=32 | triton | 1 | 13.56 | 1.30 | 57.0 | - | 0.00e+00 | 0.0e+00 | yes | launch |
| kv_insert | pages=8 tokens=1 | torch | 2 | 27.27 | 3.64 | 0.6 | - | 0.00e+00 | 0.0e+00 | yes | latency |
| kv_insert | pages=8 tokens=1 | triton | 1 | 13.68 | 1.28 | 1.8 | - | 0.00e+00 | 0.0e+00 | yes | launch |
| kv_insert | pages=8 tokens=32 | torch | 2 | 26.50 | 3.83 | 19.3 | - | 0.00e+00 | 0.0e+00 | yes | latency |
| kv_insert | pages=8 tokens=32 | triton | 1 | 13.62 | 1.37 | 54.2 | - | 0.00e+00 | 0.0e+00 | yes | launch |
| rmsnorm | gated=0 hidden=5120 tokens=1 | torch | 9 | 108.44 | 12.95 | 3.2 | - | 5.68e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=0 hidden=5120 tokens=1 | triton | 1 | 30.65 | 1.96 | 20.9 | - | 5.68e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=5120 tokens=8 | torch | 9 | 110.44 | 16.28 | 20.1 | - | 6.21e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=5120 tokens=8 | triton | 1 | 28.75 | 1.98 | 165.8 | - | 6.21e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=5120 tokens=32 | torch | 9 | 111.09 | 21.62 | 60.6 | - | 5.55e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=5120 tokens=32 | triton | 1 | 28.52 | 2.08 | 630.4 | - | 5.55e-03 | 7.8e-03 | yes | bw |
| rmsnorm | gated=0 hidden=4096 tokens=1 | torch | 9 | 109.93 | 12.64 | 2.6 | - | 5.24e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=0 hidden=4096 tokens=1 | triton | 1 | 28.14 | 1.70 | 19.3 | - | 5.24e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=4096 tokens=8 | torch | 9 | 108.97 | 15.57 | 16.8 | - | 6.79e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=4096 tokens=8 | triton | 1 | 28.38 | 1.73 | 151.9 | - | 6.79e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=4096 tokens=32 | torch | 9 | 115.40 | 18.79 | 55.8 | - | 6.29e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=4096 tokens=32 | triton | 1 | 28.45 | 1.83 | 573.7 | - | 6.29e-03 | 7.8e-03 | yes | bw |
| rmsnorm | gated=1 hidden=5120 tokens=1 | torch | 12 | 151.72 | 17.65 | 1.7 | - | 2.94e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=5120 tokens=1 | triton | 1 | 22.73 | 1.56 | 19.7 | - | 2.94e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=5120 tokens=8 | torch | 12 | 151.77 | 18.38 | 13.4 | - | 3.10e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=5120 tokens=8 | triton | 1 | 23.33 | 1.57 | 156.2 | - | 3.10e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=5120 tokens=32 | torch | 12 | 152.10 | 20.63 | 47.6 | - | 3.10e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=5120 tokens=32 | triton | 1 | 23.32 | 1.81 | 541.8 | - | 3.10e-03 | 7.8e-03 | yes | bw |
| rmsnorm | gated=1 hidden=4096 tokens=1 | torch | 12 | 159.05 | 17.54 | 1.4 | - | 2.87e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=1 hidden=4096 tokens=1 | triton | 1 | 22.78 | 1.53 | 16.0 | - | 2.87e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=4096 tokens=8 | torch | 12 | 151.40 | 18.27 | 10.8 | - | 3.10e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=4096 tokens=8 | triton | 1 | 23.03 | 1.55 | 127.0 | - | 3.10e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=4096 tokens=32 | torch | 12 | 150.58 | 19.97 | 39.4 | - | 3.10e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=4096 tokens=32 | triton | 1 | 23.37 | 1.72 | 456.2 | - | 3.10e-03 | 7.8e-03 | yes | bw |
| rope_fp8 | head_dim=64 tokens=1 | torch | 20 | 336.82 | 30.36 | 0.2 | - | 2.85e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=64 tokens=1 | triton | 1 | 31.48 | 1.41 | 4.6 | - | 2.85e-02 | 7.0e-02 | yes | launch |
| rope_fp8 | head_dim=64 tokens=32 | torch | 20 | 342.26 | 32.50 | 6.4 | - | 2.81e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=64 tokens=32 | triton | 1 | 30.01 | 2.03 | 103.0 | - | 2.81e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=128 tokens=1 | torch | 20 | 337.74 | 32.23 | 0.4 | - | 2.85e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=128 tokens=1 | triton | 1 | 29.91 | 1.43 | 8.8 | - | 2.85e-02 | 7.0e-02 | yes | launch |
| rope_fp8 | head_dim=128 tokens=32 | torch | 20 | 350.75 | 35.27 | 11.5 | - | 2.79e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=128 tokens=32 | triton | 1 | 30.34 | 1.98 | 205.2 | - | 2.79e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=192 tokens=1 | torch | 20 | 332.87 | 32.09 | 0.6 | - | 3.32e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=192 tokens=1 | triton | 1 | 29.15 | 1.53 | 12.3 | - | 3.34e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=192 tokens=32 | torch | 20 | 341.25 | 40.24 | 15.0 | - | 3.29e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=192 tokens=32 | triton | 1 | 29.99 | 2.36 | 255.2 | - | 3.29e-02 | 7.0e-02 | yes | latency |
| situ_and_mul | hidden=2304 tokens=1 | torch | 9 | 102.96 | 11.41 | 1.2 | - | 5.28e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2304 tokens=1 | triton | 1 | 21.56 | 1.39 | 9.9 | - | 3.00e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2304 tokens=32 | torch | 9 | 102.79 | 13.38 | 33.1 | - | 7.29e-03 | 3.1e-02 | yes | latency |
| situ_and_mul | hidden=2304 tokens=32 | triton | 1 | 20.43 | 1.59 | 278.4 | - | 2.28e-03 | 3.1e-02 | yes | latency |
| situ_and_mul | hidden=2048 tokens=1 | torch | 9 | 99.89 | 10.92 | 1.1 | - | 9.74e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2048 tokens=1 | triton | 1 | 21.32 | 1.38 | 8.9 | - | 2.06e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2048 tokens=32 | torch | 9 | 102.80 | 13.42 | 29.3 | - | 7.67e-03 | 3.1e-02 | yes | latency |
| situ_and_mul | hidden=2048 tokens=32 | triton | 1 | 21.58 | 1.47 | 268.4 | - | 2.39e-03 | 3.1e-02 | yes | latency |
| topk | candidates=512 k=128 rows=1 | torch | 3 | 36.05 | 11.03 | 0.2 | 4.64e+07 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=128 rows=1 | triton | 1 | 18.71 | 2.60 | 1.0 | 1.97e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=128 rows=32 | torch | 3 | 38.58 | 12.95 | 6.3 | 1.27e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=128 rows=32 | triton | 1 | 18.92 | 2.59 | 31.6 | 6.32e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=512 rows=1 | torch | 3 | 32.45 | 18.23 | 0.2 | 2.81e+07 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=512 rows=1 | triton | 1 | 18.75 | 2.74 | 1.5 | 1.87e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=512 rows=32 | torch | 3 | 34.32 | 18.67 | 7.0 | 8.78e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=512 rows=32 | triton | 1 | 18.58 | 2.60 | 50.4 | 6.29e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=128 rows=1 | torch | 3 | 39.06 | 15.53 | 0.6 | 1.32e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=128 rows=1 | triton | 1 | 18.74 | 7.31 | 1.2 | 2.8e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=128 rows=32 | torch | 3 | 36.28 | 17.76 | 15.7 | 3.69e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=128 rows=32 | triton | 1 | 19.14 | 7.32 | 38.0 | 8.95e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=512 rows=1 | torch | 3 | 32.49 | 22.68 | 0.5 | 9.03e+07 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=512 rows=1 | triton | 1 | 19.43 | 8.68 | 1.2 | 2.36e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=512 rows=32 | torch | 3 | 31.96 | 23.49 | 13.9 | 2.79e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=512 rows=32 | triton | 1 | 18.89 | 8.68 | 37.8 | 7.55e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=128 rows=1 | torch | 3 | 36.38 | 30.92 | 1.1 | 2.65e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=128 rows=1 | triton | 1 | 25.68 | 25.29 | 1.3 | 3.24e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=128 rows=32 | torch | 3 | 40.21 | 39.08 | 27.2 | 6.71e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=128 rows=32 | triton | 1 | 25.83 | 25.52 | 41.7 | 1.03e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=512 rows=1 | torch | 3 | 41.37 | 40.21 | 0.9 | 2.04e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=512 rows=1 | triton | 1 | 35.37 | 34.71 | 1.0 | 2.36e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=512 rows=32 | torch | 3 | 46.83 | 45.91 | 24.3 | 5.71e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=512 rows=32 | triton | 1 | 35.58 | 34.93 | 31.9 | 7.51e+09 | 0.00e+00 | 0.0e+00 | yes | latency |


</details>

<details><summary>Before: full table (96 rows, main `cda727f`)</summary>

device: NVIDIA GeForce RTX 4070 Ti SUPER sm89 driver 615.71.09 torch 2.14.1+cu130 triton 3.8.0
floors: launch 4.37 µs eager / 0.74 µs graph, copy peak 614 GB/s
| op | shape | impl | kernels | eager µs | graph µs | GB/s | items/s | max err | tol | ok | bound |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|---|---|
| causal_conv1d | hidden=4096 tokens=1 | torch | 6 | 53.96 | 6.98 | 15.3 | - | 4.43e-03 | 1.6e-02 | yes | launch |
| causal_conv1d | hidden=4096 tokens=1 | triton | 1 | 22.32 | 1.78 | 59.6 | - | 2.52e-03 | 1.6e-02 | yes | latency |
| causal_conv1d | hidden=4096 tokens=32 | torch | 6 | 77.86 | 20.88 | 102.4 | - | 5.50e-03 | 1.6e-02 | yes | latency |
| causal_conv1d | hidden=4096 tokens=32 | triton | 1 | 22.80 | 4.30 | 496.7 | - | 2.16e-03 | 1.6e-02 | yes | bw |
| group_quant | hidden=7168 group=128 tokens=1 | torch | 8 | 107.56 | 11.71 | 1.9 | - | 3.17e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=7168 group=128 tokens=1 | triton | 1 | 29.04 | 1.24 | 17.5 | - | 3.17e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=7168 group=128 tokens=8 | torch | 8 | 108.36 | 12.41 | 14.0 | - | 3.34e-02 | 7.0e-02 | yes | latency |
| group_quant | hidden=7168 group=128 tokens=8 | triton | 1 | 27.67 | 1.33 | 130.6 | - | 3.34e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=7168 group=128 tokens=32 | torch | 8 | 108.94 | 15.16 | 45.9 | - | 2.79e-02 | 7.0e-02 | yes | latency |
| group_quant | hidden=7168 group=128 tokens=32 | triton | 1 | 27.11 | 1.63 | 426.4 | - | 2.79e-02 | 7.0e-02 | yes | bw |
| group_quant | hidden=4096 group=128 tokens=1 | torch | 8 | 108.03 | 11.79 | 1.1 | - | 3.50e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=4096 group=128 tokens=1 | triton | 1 | 26.68 | 1.24 | 10.1 | - | 3.50e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=4096 group=128 tokens=8 | torch | 8 | 109.25 | 12.08 | 8.2 | - | 3.17e-02 | 7.0e-02 | yes | latency |
| group_quant | hidden=4096 group=128 tokens=8 | triton | 1 | 26.62 | 1.32 | 75.2 | - | 3.17e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=4096 group=128 tokens=32 | torch | 8 | 107.03 | 13.23 | 30.0 | - | 2.79e-02 | 7.0e-02 | yes | latency |
| group_quant | hidden=4096 group=128 tokens=32 | triton | 1 | 27.40 | 1.48 | 268.2 | - | 2.79e-02 | 7.0e-02 | yes | latency |
| kpool_compress | tokens=1 | torch | 25 | 355.45 | 37.25 | 0.1 | - | 3.60e-02 | 7.8e-02 | yes | latency |
| kpool_compress | tokens=1 | triton | 1 | 19.48 | 1.63 | 2.6 | - | 3.60e-02 | 7.8e-02 | yes | latency |
| kpool_compress | tokens=32 | torch | 25 | 358.26 | 42.24 | 0.5 | - | 3.39e-02 | 7.8e-02 | yes | latency |
| kpool_compress | tokens=32 | triton | 1 | 19.28 | 1.63 | 12.0 | - | 3.39e-02 | 7.8e-02 | yes | latency |
| kv_insert | pages=1 tokens=1 | torch | 2 | 26.34 | 3.62 | 0.6 | - | 0.00e+00 | 0.0e+00 | yes | latency |
| kv_insert | pages=1 tokens=1 | triton | 1 | 13.98 | 1.27 | 1.8 | - | 0.00e+00 | 0.0e+00 | yes | launch |
| kv_insert | pages=1 tokens=32 | torch | 2 | 28.12 | 3.81 | 19.4 | - | 0.00e+00 | 0.0e+00 | yes | latency |
| kv_insert | pages=1 tokens=32 | triton | 1 | 13.91 | 1.29 | 57.5 | - | 0.00e+00 | 0.0e+00 | yes | launch |
| kv_insert | pages=8 tokens=1 | torch | 2 | 28.65 | 3.61 | 0.6 | - | 0.00e+00 | 0.0e+00 | yes | latency |
| kv_insert | pages=8 tokens=1 | triton | 1 | 14.02 | 1.24 | 1.9 | - | 0.00e+00 | 0.0e+00 | yes | launch |
| kv_insert | pages=8 tokens=32 | torch | 2 | 26.36 | 3.80 | 19.5 | - | 0.00e+00 | 0.0e+00 | yes | latency |
| kv_insert | pages=8 tokens=32 | triton | 1 | 13.96 | 1.29 | 57.5 | - | 0.00e+00 | 0.0e+00 | yes | launch |
| rmsnorm | gated=0 hidden=5120 tokens=1 | torch | 9 | 107.19 | 12.67 | 3.2 | - | 5.68e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=0 hidden=5120 tokens=1 | triton | 1 | 27.68 | 1.97 | 20.8 | - | 5.68e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=5120 tokens=8 | torch | 9 | 112.32 | 16.18 | 20.2 | - | 6.21e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=5120 tokens=8 | triton | 1 | 27.70 | 1.96 | 166.8 | - | 6.21e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=5120 tokens=32 | torch | 9 | 108.64 | 20.23 | 64.8 | - | 5.55e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=5120 tokens=32 | triton | 1 | 27.75 | 2.08 | 628.6 | - | 5.55e-03 | 7.8e-03 | yes | bw |
| rmsnorm | gated=0 hidden=4096 tokens=1 | torch | 9 | 108.27 | 12.57 | 2.6 | - | 5.24e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=0 hidden=4096 tokens=1 | triton | 1 | 28.00 | 1.70 | 19.2 | - | 5.24e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=4096 tokens=8 | torch | 9 | 108.22 | 15.49 | 16.9 | - | 6.79e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=4096 tokens=8 | triton | 1 | 27.84 | 1.72 | 152.2 | - | 6.79e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=4096 tokens=32 | torch | 9 | 108.42 | 18.72 | 56.0 | - | 6.29e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=4096 tokens=32 | triton | 1 | 28.00 | 1.82 | 575.2 | - | 6.29e-03 | 7.8e-03 | yes | bw |
| rmsnorm | gated=1 hidden=5120 tokens=1 | torch | 12 | 148.83 | 17.48 | 1.8 | - | 2.94e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=1 hidden=5120 tokens=1 | triton | 1 | 22.56 | 1.56 | 19.7 | - | 2.94e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=5120 tokens=8 | torch | 12 | 154.05 | 18.29 | 13.4 | - | 3.10e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=5120 tokens=8 | triton | 1 | 22.45 | 1.55 | 158.5 | - | 3.10e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=5120 tokens=32 | torch | 12 | 148.97 | 20.66 | 47.6 | - | 3.10e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=5120 tokens=32 | triton | 1 | 22.52 | 1.82 | 541.1 | - | 3.10e-03 | 7.8e-03 | yes | bw |
| rmsnorm | gated=1 hidden=4096 tokens=1 | torch | 12 | 146.07 | 17.41 | 1.4 | - | 2.87e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=1 hidden=4096 tokens=1 | triton | 1 | 22.35 | 1.53 | 16.1 | - | 2.87e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=4096 tokens=8 | torch | 12 | 151.71 | 18.04 | 10.9 | - | 3.10e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=4096 tokens=8 | triton | 1 | 22.43 | 1.53 | 128.6 | - | 3.10e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=4096 tokens=32 | torch | 12 | 149.11 | 19.87 | 39.6 | - | 3.10e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=1 hidden=4096 tokens=32 | triton | 1 | 22.44 | 1.71 | 459.5 | - | 3.10e-03 | 7.8e-03 | yes | bw |
| rope_fp8 | head_dim=64 tokens=1 | torch | 20 | 327.44 | 30.26 | 0.2 | - | 2.85e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=64 tokens=1 | triton | 1 | 29.08 | 1.40 | 4.7 | - | 2.85e-02 | 7.0e-02 | yes | launch |
| rope_fp8 | head_dim=64 tokens=32 | torch | 20 | 333.35 | 32.18 | 6.5 | - | 2.81e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=64 tokens=32 | triton | 1 | 31.25 | 2.02 | 103.3 | - | 2.81e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=128 tokens=1 | torch | 20 | 326.57 | 31.74 | 0.4 | - | 2.85e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=128 tokens=1 | triton | 1 | 28.90 | 1.42 | 8.9 | - | 2.85e-02 | 7.0e-02 | yes | launch |
| rope_fp8 | head_dim=128 tokens=32 | torch | 20 | 336.32 | 34.90 | 11.6 | - | 2.79e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=128 tokens=32 | triton | 1 | 29.28 | 1.98 | 205.0 | - | 2.79e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=192 tokens=1 | torch | 20 | 329.56 | 31.82 | 0.6 | - | 3.32e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=192 tokens=1 | triton | 1 | 29.45 | 1.51 | 12.4 | - | 3.34e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=192 tokens=32 | torch | 20 | 330.33 | 36.09 | 16.7 | - | 3.29e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=192 tokens=32 | triton | 1 | 28.93 | 2.34 | 257.8 | - | 3.29e-02 | 7.0e-02 | yes | latency |
| situ_and_mul | hidden=2304 tokens=1 | torch | 9 | 97.73 | 11.23 | 1.2 | - | 5.28e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2304 tokens=1 | triton | 1 | 21.26 | 1.37 | 10.1 | - | 3.00e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2304 tokens=32 | torch | 9 | 99.49 | 13.21 | 33.5 | - | 7.29e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2304 tokens=32 | triton | 1 | 21.07 | 1.58 | 279.8 | - | 2.28e-03 | 3.1e-02 | yes | latency |
| situ_and_mul | hidden=2048 tokens=1 | torch | 9 | 98.70 | 10.81 | 1.1 | - | 9.74e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2048 tokens=1 | triton | 1 | 20.93 | 1.35 | 9.1 | - | 2.06e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2048 tokens=32 | torch | 9 | 98.50 | 13.16 | 29.9 | - | 7.67e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2048 tokens=32 | triton | 1 | 20.81 | 1.46 | 269.6 | - | 2.39e-03 | 3.1e-02 | yes | launch |
| topk | candidates=512 k=128 rows=1 | torch | 3 | 34.79 | 10.96 | 0.2 | 4.67e+07 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=128 rows=1 | triton | 1 | 19.10 | 2.54 | 1.0 | 2.01e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=128 rows=32 | torch | 3 | 35.63 | 12.87 | 6.4 | 1.27e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=128 rows=32 | triton | 1 | 18.80 | 2.59 | 31.6 | 6.32e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=512 rows=1 | torch | 3 | 31.79 | 17.52 | 0.2 | 2.92e+07 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=512 rows=1 | triton | 1 | 19.22 | 2.74 | 1.5 | 1.87e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=512 rows=32 | torch | 3 | 32.14 | 18.61 | 7.0 | 8.8e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=512 rows=32 | triton | 1 | 18.87 | 2.77 | 47.2 | 5.91e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=128 rows=1 | torch | 3 | 35.94 | 16.63 | 0.5 | 1.23e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=128 rows=1 | triton | 1 | 19.54 | 7.85 | 1.1 | 2.61e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=128 rows=32 | torch | 3 | 36.35 | 18.96 | 14.7 | 3.46e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=128 rows=32 | triton | 1 | 18.88 | 7.71 | 36.1 | 8.5e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=512 rows=1 | torch | 3 | 31.68 | 23.89 | 0.4 | 8.57e+07 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=512 rows=1 | triton | 1 | 19.53 | 9.34 | 1.1 | 2.19e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=512 rows=32 | torch | 3 | 32.64 | 25.20 | 13.0 | 2.6e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=512 rows=32 | triton | 1 | 19.26 | 9.34 | 35.1 | 7.02e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=128 rows=1 | torch | 3 | 36.09 | 30.63 | 1.1 | 2.67e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=128 rows=1 | triton | 1 | 27.66 | 27.21 | 1.2 | 3.01e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=128 rows=32 | torch | 3 | 43.50 | 42.12 | 25.3 | 6.22e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=128 rows=32 | triton | 1 | 27.86 | 25.37 | 42.0 | 1.03e+10 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=512 rows=1 | torch | 3 | 41.52 | 40.24 | 0.9 | 2.04e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=512 rows=1 | triton | 1 | 38.11 | 37.36 | 0.9 | 2.19e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=512 rows=32 | torch | 3 | 50.57 | 45.47 | 24.5 | 5.77e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=512 rows=32 | triton | 1 | 35.44 | 34.78 | 32.0 | 7.54e+09 | 0.00e+00 | 0.0e+00 | yes | latency |

</details>

## Waiting on

D-3, D-6, D-12, D-15, D-16 (H200 round). The fused-kernel and `decode_index` numbers above are SM89. The tox
graph models only the static SM90 profile. If an H200 with Triton detects `triton_indexer`, it would refuse
with a drift error rather than model `triton_paged_mqa_logits`, and that op needs its own entry in the graph.
