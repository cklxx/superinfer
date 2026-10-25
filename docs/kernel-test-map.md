# Kernel test map

One row per distinct `(family, role, kernel)` option in `deepinfer/kernels.toml`, giving the one numerics
test that covers it, the worker that owns it, and its status. `scripts/check_test_uniqueness.py` reads this
file and the toml, so it is checked rather than trusted. The gate runs it. `--final` additionally refuses
`pending` rows.

The unit is the option, not the role: one role can have up to six kernels, and each kernel needs its own
comparison against the float32 reference. The toml has 39 roles, 75 options and 72 distinct options (the
same kernel can appear twice in one role under different `when` facts). The lead brief said "74 role
rows", which matches neither count. This map follows the toml and the checker recounts it on every run.

## Rules the checker enforces

- (a) No test function name is defined twice under `tests/server/kernels/`, whether in two files or
  twice in one file.
- (b) A `covered` row names a function that exists. A `pending` row is allowed until `--final`. A
  `gap: <reason>` row names no function that exists. A row whose function exists must be `covered`.
- (c) Each test function in a bucket file carries `@pytest.mark.kernel_role("<family>", "<role>", "<kernel>")`.
  That triple is the row that names this file and function, and the row's owner is the file's bucket.
- (d) Every `test_*.py` under `tests/server/kernels/numerics/` is named in a table below, and so is every
  test function in it.
- The rows are exactly the toml's distinct options: no row is missing and none is extra.

The checker reads Python syntax without importing the tests or requiring torch. Parametrized tests
count as one function definition; async functions and methods in nested `Test*` classes are included.
Bucket markers must be exactly one `pytest.mark.kernel_role` call per function with three literal
strings. Variables, keyword arguments and duplicate role markers are refused. Table cells may have
surrounding whitespace, including inside backticks.

Use `.venv/bin/python scripts/check_test_uniqueness.py --worker OPT-X -v` while a worker's new tests
still have pending rows. Only that owner's pending rows with an existing test count as covered.
`--final` refuses every pending row, even when combined with `--worker`. The CPU-only registry
regressions run in `tests/server/kernels/test_registry.py` and are included in `scripts/gate.sh`.

`scripts/kernel-numerics-report.sh` joins recorded results through their test function names, showing
each row's owner and map status as well as its observed result. Map status records whether a test is
implemented; a recorded skip still says nothing about that option's numerical correctness on a device.
The report also lists options with no recorded result in that run and declared gaps with their reasons.
On these worker checkouts, use the existing CUDA environment without creating a venv:

```sh
PYTHON=/home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python PYTHONPATH=$PWD scripts/kernel-numerics-report.sh
```

`PYTHON` overrides the interpreter; otherwise the script prefers a worktree `.venv-gpu` and falls back
to `.venv`. The shared `.venv` has no torch, so that path records skips with reasons.

## Buckets

| owner | file glob (under `tests/server/kernels/numerics/`) | scope |
|---|---|---|
| OPT-A | `test_attn_*.py` | attention: flash_mla sparse/dense, FlashInfer MLA SM90, the fused norm/rope/attn path, KDA prefill/decode, attn_res |
| OPT-B | `test_moe_*.py` | MoE and gate: mega_moe/mega_gate, grouped and cutlass/marlin MoE GEMMs, grouped top-k sigmoid, EP dispatch/combine, latent MoE |
| OPT-C | `test_index_*.py` | indexer: MQA logits (dense, sparse, paged), indexer top-k and remap, kpool compress |
| OPT-D | `test_small_*.py` | small ops: rms_norm_gated, rope+cast, FP8 quant and blockwise scaled_mm, MLA kv insert, situ_and_mul, causal_conv1d, low-latency projections |
| OPT-E | `test_cache_*.py` | cache and glue: mhc (mega, TileLang/Triton), absorb einsum, the KDA state checkpoint |
| OPT-F | none | harness: this file's prose, `scripts/check_test_uniqueness.py`, `scripts/kernel-numerics-report.sh`, `tests/server/kernels/test_registry.py` |
| legacy | the files listed in the rows below | numerics tests that existed before this map, frozen and not owned by a worker |

## Role rows

| family | role | kernel | test file | test function | owner | status |
|---|---|---|---|---|---|---|
| deepseek_v4_1 | attention | `fused_norm_rope_attn_rope_cast` | `tests/server/kernels/numerics/test_attn_dsv4.py` | `test_attn_dsv4_attention_fused_norm_rope_attn_rope_cast` | OPT-A | covered |
| deepseek_v4_1 | attention | `flash_mla` | `tests/server/kernels/numerics/test_attn_dsv4.py` | `test_attn_dsv4_attention_flash_mla` | OPT-A | covered |
| deepseek_v4_1 | attention | `flashinfer_mla_sparse_sm90` | `tests/server/kernels/numerics/test_attn_dsv4.py` | `test_attn_dsv4_attention_flashinfer_mla_sparse_sm90` | OPT-A | covered |
| deepseek_v4_1 | attention | `torch_sparse_attention` | `tests/server/kernels/numerics/test_attention.py` | `test_attention_prefill` | legacy | covered |
| deepseek_v4_1 | moe | `bf16_mega_moe` | `tests/server/kernels/numerics/test_moe_dsv4.py` | `test_moe_dsv4_moe_bf16_mega_moe` | OPT-B | covered |
| deepseek_v4_1 | moe | `fp8_fp4_mega_moe` | `tests/server/kernels/numerics/test_moe_dsv4.py` | `test_moe_dsv4_moe_fp8_fp4_mega_moe` | OPT-B | covered |
| deepseek_v4_1 | moe | `m_grouped_bf16_gemm_nt_contiguous` | `tests/server/kernels/numerics/test_moe.py` | `test_moe_grouped_gemm` | legacy | covered |
| deepseek_v4_1 | moe | `m_grouped_fp8_fp4_gemm_nt_contiguous` | `tests/server/kernels/numerics/test_moe.py` | `test_moe_grouped_gemm` | legacy | covered |
| deepseek_v4_1 | gate | `bf16_mega_gate` | `tests/server/kernels/numerics/test_moe_dsv4.py` | `test_moe_dsv4_gate_bf16_mega_gate` | OPT-B | covered |
| deepseek_v4_1 | gate | `bf16_gemm_nt+moe_topk_gate` | `tests/server/kernels/numerics/test_gate.py` | `test_gate_gemm` | legacy | covered |
| deepseek_v4_1 | mhc | `mega_mhc` | `tests/server/kernels/numerics/test_cache_dsv4.py` | `test_cache_dsv4_mhc_mega_mhc` | OPT-E | covered |
| deepseek_v4_1 | mhc | `tile_kernels.mhc` | `tests/server/kernels/numerics/test_mhc.py` | `test_mhc_pre` | legacy | covered |
| deepseek_v4_1 | index | `fp8_fp4_mqa_logits` | `tests/server/kernels/numerics/test_index_dsv4.py` | `test_index_dsv4_index_fp8_fp4_mqa_logits` | OPT-C | covered |
| deepseek_v4_1 | index | `fp8_fp4_mqa_logits(non-MX)` | `tests/server/kernels/numerics/test_index.py` | `test_index` | legacy | covered |
| deepseek_v4_1 | candidate_index | `fp8_fp4_sparse_mqa_logits` | `tests/server/kernels/numerics/test_index_dsv4.py` | `test_index_dsv4_candidate_index_fp8_fp4_sparse_mqa_logits` | OPT-C | covered |
| deepseek_v4_1 | candidate_index | `triton_candidate_mqa_logits` | `tests/server/kernels/numerics/test_index.py` | `test_candidate_index` | legacy | covered |
| deepseek_v4_1 | candidate_index | `torch_candidate_mqa_logits` | `tests/server/kernels/numerics/test_index.py` | `test_candidate_index` | legacy | covered |
| deepseek_v4_1 | decode_index | `fp8_fp4_paged_sparse_mqa_logits` | `tests/server/kernels/numerics/test_index_dsv4.py` | `test_index_dsv4_decode_index_fp8_fp4_paged_sparse_mqa_logits` | OPT-C | covered |
| deepseek_v4_1 | decode_index | `fp8_fp4_paged_mqa_logits` | `tests/server/kernels/numerics/test_index.py` | `test_decode_index` | legacy | covered |
| deepseek_v4_1 | decode_index | `triton_paged_mqa_logits` | `tests/server/kernels/numerics/test_index.py` | `test_decode_index` | legacy | covered |
| deepseek_v4_1 | decode_index | `fp8_paged_mqa_logits+candidate_gather` | `tests/server/kernels/numerics/test_index.py` | `test_decode_index` | legacy | covered |
| deepseek_v4_1 | decode_index | `torch_candidate_mqa_logits` | `tests/server/kernels/numerics/test_index.py` | `test_decode_index` | legacy | covered |
| deepseek_v4_1 | absorb_einsum | `fp8_einsum_fp8_out` | `tests/server/kernels/numerics/test_cache_dsv4.py` | `test_cache_dsv4_absorb_einsum_fp8_einsum_fp8_out` | OPT-E | covered |
| deepseek_v4_1 | absorb_einsum | `fp8_einsum_bf16_out` | `tests/server/kernels/numerics/test_cache_dsv4.py` | `test_cache_dsv4_absorb_einsum_fp8_einsum_bf16_out` | OPT-E | covered |
| deepseek_v4_1 | rope_cast | `triton_rope_cast` | `tests/server/kernels/numerics/test_small_dsv4.py` | `test_small_dsv4_rope_cast_triton_rope_cast` | OPT-D | covered |
| deepseek_v4_1 | rope_cast | `rotary+per_token_cast` | `tests/server/kernels/numerics/test_small_dsv4.py` | `test_small_dsv4_rope_cast_rotary_per_token_cast` | OPT-D | covered |
| deepseek_v4_1 | index_topk | `triton_topk_remap` | `tests/server/kernels/numerics/test_index_dsv4.py` | `test_index_dsv4_index_topk_triton_topk_remap` | OPT-C | covered |
| deepseek_v4_1 | index_topk | `topk+convert_kv_index` | `tests/server/kernels/numerics/test_index_dsv4.py` | `test_index_dsv4_index_topk_topk_convert_kv_index` | OPT-C | covered |
| glm_5_3 | flash_kda.prefill | `flashkda_prefill` | `tests/server/kernels/numerics/test_attn_glm53.py` | `test_attn_glm53_flash_kda_prefill_flashkda_prefill` | OPT-A | gap: no engine KDA prefill adapter or in-tree implementation |
| glm_5_3 | flash_kda.prefill | `chunk_kda_with_fused_gate` | `tests/server/kernels/numerics/test_attn_glm53.py` | `test_attn_glm53_flash_kda_prefill_chunk_kda_with_fused_gate` | OPT-A | gap: no engine KDA prefill adapter or in-tree implementation |
| glm_5_3 | kda.decode | `fused_kda_decode` | `tests/server/kernels/numerics/test_attn_glm53.py` | `test_attn_glm53_kda_decode_fused_kda_decode` | OPT-A | gap: no engine KDA decode adapter or in-tree implementation |
| glm_5_3 | kda.decode | `fused_recurrent_kda` | `tests/server/kernels/numerics/test_attn_glm53.py` | `test_attn_glm53_kda_decode_fused_recurrent_kda` | OPT-A | gap: no engine KDA decode adapter or in-tree implementation |
| glm_5_3 | causal_conv1d | `causal_conv1d` | `tests/server/kernels/numerics/test_small_glm53.py` | `test_small_glm53_causal_conv1d_causal_conv1d` | OPT-D | gap: no GLM engine call site or local implementation |
| glm_5_3 | fla.fused_rms_norm_gated | `fused_rms_norm_gated` | `tests/server/kernels/numerics/test_small_glm53.py` | `test_small_glm53_fla_fused_rms_norm_gated_fused_rms_norm_gated` | OPT-D | gap: no GLM engine call site or local implementation |
| glm_5_3 | kda.state_checkpoint | `kda_checkpoint` | `tests/server/kernels/numerics/test_cache_glm53.py` | `test_cache_glm53_kda_state_checkpoint_kda_checkpoint` | OPT-E | gap: no engine adapter, source implementation, or importable vLLM package |
| glm_5_3 | flashinfer.mla_sparse_sm90 | `flashinfer_mla_sparse_sm90` | `tests/server/kernels/numerics/test_attn_glm53.py` | `test_attn_glm53_flashinfer_mla_sparse_sm90_flashinfer_mla_sparse_sm90` | OPT-A | gap: no GLM sparse MLA adapter |
| glm_5_3 | deep_gemm.fp8_paged_mqa_logits | `fp8_paged_mqa_logits` | `tests/server/kernels/numerics/test_index_glm53.py` | `test_index_glm53_deep_gemm_fp8_paged_mqa_logits_fp8_paged_mqa_logits` | OPT-C | gap: no GLM adapter; the registry names external vLLM DSA/DeepGEMM |
| glm_5_3 | deep_gemm.fp8_paged_mqa_logits | `triton_sparse_indexer` | `tests/server/kernels/numerics/test_index_glm53.py` | `test_index_glm53_deep_gemm_fp8_paged_mqa_logits_triton_sparse_indexer` | OPT-C | gap: external vLLM sparse indexer has no engine integration here |
| glm_5_3 | indexer.topk | `indexer_topk` | `tests/server/kernels/numerics/test_index_glm53.py` | `test_index_glm53_indexer_topk_indexer_topk` | OPT-C | gap: external vLLM indexer top-k has no engine adapter here |
| glm_5_3 | indexer.topk | `flashinfer_topk` | `tests/server/kernels/numerics/test_index_glm53.py` | `test_index_glm53_indexer_topk_flashinfer_topk` | OPT-C | gap: external FlashInfer top-k has no engine adapter here |
| glm_5_3 | glm5.kpool_compress | `kpool_compress` | `tests/server/kernels/numerics/test_index_glm53.py` | `test_index_glm53_glm5_kpool_compress_kpool_compress` | OPT-C | gap: external vLLM kpool compression lacks engine integration |
| glm_5_3 | moe.triton_cutlass_fp8 | `triton_cutlass_moe` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_triton_cutlass_fp8_triton_cutlass_moe` | OPT-B | gap: no engine adapter; external vLLM CUTLASS MoE source/package absent |
| glm_5_3 | moe.triton_cutlass_fp8 | `triton_fused_moe` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_triton_cutlass_fp8_triton_fused_moe` | OPT-B | gap: no engine adapter; external vLLM fused MoE source/package absent |
| glm_5_3 | moe.flashinfer_cutlass_fp8 | `flashinfer_cutlass_moe` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_flashinfer_cutlass_fp8_flashinfer_cutlass_moe` | OPT-B | gap: no engine adapter; vLLM and FlashInfer absent |
| glm_5_3 | moe.flashinfer_cutlass_fp8 | `triton_cutlass_moe` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_flashinfer_cutlass_fp8_triton_cutlass_moe` | OPT-B | gap: no EP engine adapter; external vLLM CUTLASS MoE source/package absent |
| glm_5_3 | moe.grouped_topk_sigmoid | `grouped_topk_sigmoid` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_grouped_topk_sigmoid_grouped_topk_sigmoid` | OPT-B | gap: no GLM router adapter/source; torch.ops._C.grouped_topk is unregistered |
| glm_5_3 | moe.grouped_topk_sigmoid | `fused_topk_bias_router` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_grouped_topk_sigmoid_fused_topk_bias_router` | OPT-B | gap: no engine adapter or external vLLM router implementation |
| glm_5_3 | moe.ep_dispatch | `deepep_dispatch_combine` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_ep_dispatch_deepep_dispatch_combine` | OPT-B | gap: no GLM dispatch/combine adapter; deep_ep and vLLM absent; vendor/DeepEP empty |
| glm_5_3 | moe.ep_dispatch | `tp_no_dp_ep` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_ep_dispatch_tp_no_dp_ep` | OPT-B | gap: no TP preparation/finalization adapter; external vLLM no_dp_ep.py absent |
| glm_5_3 | fp8.scaled_mm_blockwise | `scaled_mm_blockwise_sm90_fp8` | `tests/server/kernels/numerics/test_small_glm53.py` | `test_small_glm53_fp8_scaled_mm_blockwise_scaled_mm_blockwise_sm90_fp8` | OPT-D | gap: no GLM engine call site or local implementation |
| glm_5_3 | fp8.scaled_mm_blockwise | `deepgemm_fp8_gemm_nt` | `tests/server/kernels/numerics/test_small_glm53.py` | `test_small_glm53_fp8_scaled_mm_blockwise_deepgemm_fp8_gemm_nt` | OPT-D | gap: no GLM engine call site; DeepGEMM absent |
| glm_5_3 | fp8.per_token_group_quant | `per_token_group_quant` | `tests/server/kernels/numerics/test_small_glm53.py` | `test_small_glm53_fp8_per_token_group_quant_per_token_group_quant` | OPT-D | gap: no GLM engine call site or local implementation |
| glm_5_3 | mhc.tilelang | `mhc_tilelang` | `tests/server/kernels/numerics/test_cache_glm53.py` | `test_cache_glm53_mhc_tilelang_mhc_tilelang` | OPT-E | gap: no engine adapter, source implementation, or importable vLLM package |
| glm_5_3 | mhc.tilelang | `mhc_triton` | `tests/server/kernels/numerics/test_cache_glm53.py` | `test_cache_glm53_mhc_tilelang_mhc_triton` | OPT-E | gap: registry fallback only, with no engine call site, source, or importable vLLM package |
| kimi_k3 | moe.marlin_mxfp4 | `marlin_mxfp4_w4a16` | `tests/server/kernels/numerics/test_moe_k3.py` | `test_moe_k3_moe_marlin_mxfp4_marlin_mxfp4_w4a16` | OPT-B | gap: no K3 Marlin adapter/source; vLLM and torch.ops._moe_C.marlin_gemm_moe absent |
| kimi_k3 | kimi_k3.attn_res | `attn_res_triton` | `tests/server/kernels/numerics/test_attn_k3.py` | `test_attn_k3_kimi_k3_attn_res_attn_res_triton` | OPT-A | gap: no concrete AttnRes adapter or in-tree implementation |
| kimi_k3 | flash_kda.prefill_k3 | `flash_kda_prefill` | `tests/server/kernels/numerics/test_attn_k3.py` | `test_attn_k3_flash_kda_prefill_k3_flash_kda_prefill` | OPT-A | gap: no concrete KDA prefill adapter or in-tree implementation |
| kimi_k3 | flash_kda.prefill_k3 | `fla_chunk_kda` | `tests/server/kernels/numerics/test_attn_k3.py` | `test_attn_k3_flash_kda_prefill_k3_fla_chunk_kda` | OPT-A | gap: no concrete KDA prefill adapter or in-tree implementation |
| kimi_k3 | kda.decode_k3 | `fused_kda_decode` | `tests/server/kernels/numerics/test_attn_k3.py` | `test_attn_k3_kda_decode_k3_fused_kda_decode` | OPT-A | gap: no concrete KDA decode adapter or in-tree implementation |
| kimi_k3 | kda.decode_k3 | `fla_fused_recurrent_kda` | `tests/server/kernels/numerics/test_attn_k3.py` | `test_attn_k3_kda_decode_k3_fla_fused_recurrent_kda` | OPT-A | gap: no concrete KDA decode adapter or in-tree implementation |
| kimi_k3 | flash_mla.dense_nope_576 | `flashmla_dense_nope_576` | `tests/server/kernels/numerics/test_attn_k3.py` | `test_attn_k3_flash_mla_dense_nope_576_flashmla_dense_nope_576` | OPT-A | gap: no concrete dense NoPE-576 adapter |
| kimi_k3 | kimi_k3.mla_kv_insert | `fused_kimi_k3_mla_kv_insert` | `tests/server/kernels/numerics/test_small_k3.py` | `test_small_k3_kimi_k3_mla_kv_insert_fused_kimi_k3_mla_kv_insert` | OPT-D | gap: no Kimi engine call site or local implementation |
| kimi_k3 | causal_conv1d_k3 | `causal_conv1d` | `tests/server/kernels/numerics/test_small_k3.py` | `test_small_k3_causal_conv1d_k3_causal_conv1d` | OPT-D | gap: no Kimi engine call site or local implementation |
| kimi_k3 | causal_conv1d_k3 | `fla_causal_conv1d` | `tests/server/kernels/numerics/test_small_k3.py` | `test_small_k3_causal_conv1d_k3_fla_causal_conv1d` | OPT-D | gap: no Kimi fallback adapter or local implementation |
| kimi_k3 | act.situ_and_mul | `situ_and_mul` | `tests/server/kernels/numerics/test_small_k3.py` | `test_small_k3_act_situ_and_mul_situ_and_mul` | OPT-D | gap: no Kimi engine call site or registered implementation |
| kimi_k3 | kimi_k3.latent_moe | `latent_moe_allreduce_overlap` | `tests/server/kernels/numerics/test_moe_k3.py` | `test_moe_k3_kimi_k3_latent_moe_latent_moe_allreduce_overlap` | OPT-B | gap: no latent-MoE runtime; vllm.models.kimi_k3.nvidia.latent_moe_runner absent |
| kimi_k3 | moe.grouped_topk_sigmoid_k3 | `grouped_topk_sigmoid` | `tests/server/kernels/numerics/test_moe_k3.py` | `test_moe_k3_moe_grouped_topk_sigmoid_k3_grouped_topk_sigmoid` | OPT-B | gap: no K3 router adapter/source; torch.ops._C.grouped_topk is unregistered |
| kimi_k3 | moe.ep_dispatch_k3 | `moonep_dispatch_combine` | `tests/server/kernels/numerics/test_moe_k3.py` | `test_moe_k3_moe_ep_dispatch_k3_moonep_dispatch_combine` | OPT-B | gap: no K3 dispatch/combine adapter or MoonEP package/source |
| kimi_k3 | moe.ep_dispatch_k3 | `deepep_dispatch_combine` | `tests/server/kernels/numerics/test_moe_k3.py` | `test_moe_k3_moe_ep_dispatch_k3_deepep_dispatch_combine` | OPT-B | gap: no K3 dispatch/combine adapter; deep_ep absent; vendor/DeepEP empty |
| kimi_k3 | fla.fused_rms_norm_gated_k3 | `fused_rms_norm_gated` | `tests/server/kernels/numerics/test_small_k3.py` | `test_small_k3_fla_fused_rms_norm_gated_k3_fused_rms_norm_gated` | OPT-D | gap: no Kimi engine call site or local implementation |
| kimi_k3 | kimi_k3.low_latency_proj | `kimi_k3_projections_sm90` | `tests/server/kernels/numerics/test_small_k3.py` | `test_small_k3_kimi_k3_low_latency_proj_kimi_k3_projections_sm90` | OPT-D | gap: no Kimi projection adapter or local implementation |
| kimi_k3 | kimi_k3.low_latency_proj | `torch_mm` | `tests/server/kernels/numerics/test_small_k3.py` | `test_small_k3_kimi_k3_low_latency_proj_torch_mm` | OPT-D | gap: no Kimi projection adapter implements this fallback |

## Other test functions in `numerics/`

These are legacy functions that are not the primary test of any row. They test another stage of a
composed kernel, or a kernel the toml no longer lists.

| test file | test function | what it covers |
|---|---|---|
| `tests/server/kernels/numerics/test_attention.py` | `test_attention_decode` | decode half of `deepseek_v4_1/attention/torch_sparse_attention` |
| `tests/server/kernels/numerics/test_gate.py` | `test_gate_topk` | `moe_topk_gate` stage of `deepseek_v4_1/gate/bf16_gemm_nt+moe_topk_gate` |
| `tests/server/kernels/numerics/test_mhc.py` | `test_mhc_prenorm_gemm` | TF32 prenorm GEMM inside `deepseek_v4_1/mhc/tile_kernels.mhc` |
| `tests/server/kernels/numerics/test_mhc.py` | `test_mhc_post` | post stage of `deepseek_v4_1/mhc/tile_kernels.mhc` |
| `tests/server/kernels/numerics/test_glue_cache.py` | `test_glue_cache_round_trip` | TileLang `store_kv_cache` then `load_paged_kv_cache` round trips (OT-CACHE); not a kernels.toml option |
| `tests/server/kernels/numerics/test_glue_cache.py` | `test_glue_cache_load_segments` | TileLang `load_paged_kv_cache` segment reads (OT-CACHE); not a kernels.toml option |
| `tests/server/kernels/numerics/test_glue_sample.py` | `test_glue_sample_engram_hash` | engram hash, exact (OT-SAMPLE); not a kernels.toml option |
| `tests/server/kernels/numerics/test_glue_sample.py` | `test_glue_sample_engram_fused_weight` | engram fused weight (OT-SAMPLE); not a kernels.toml option |
| `tests/server/kernels/numerics/test_glue_sample.py` | `test_glue_sample_engram_gate` | engram gate forward (OT-SAMPLE); not a kernels.toml option |
| `tests/server/kernels/numerics/test_glue_sample.py` | `test_glue_sample_greedy` | greedy sampling, exact (OT-SAMPLE); not a kernels.toml option |
| `tests/server/kernels/numerics/test_glue_sample.py` | `test_glue_sample_top_k_top_p_mask` | top-k/top-p masking, exact set equality (OT-SAMPLE); not a kernels.toml option |
| `tests/server/kernels/numerics/test_glue_sample.py` | `test_glue_sample_random_distribution` | random sampling distribution (statistical) (OT-SAMPLE); not a kernels.toml option |
| `tests/server/kernels/numerics/test_glue_sample.py` | `test_glue_sample_argmax_zero_residual` | argmax with zero residual, exact (OT-SAMPLE); not a kernels.toml option |
