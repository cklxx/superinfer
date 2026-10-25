# OPT-F: registry and numerics report harness

Completed on branch `opt-tests-f`, based on `92673ea43760ebe16627d215667cd181bd16bdc1`.
OPT-F owns no kernel option rows. Its deliverables are the checker, CPU registry regressions,
report script, map prose and this report. Every map table row, including all Role rows and Other
functions, is byte-for-byte unchanged. No kernel, shared fixture, dependency or venv was changed.

## Implementation

| Deliverable | Result | Regression evidence |
|---|---|---|
| Registry API and option inventory | `check(final=False, worker=None, *, root=ROOT)` supports isolated synthetic trees; the CLI and its final-line format are unchanged | Independent parsing compares the real map to the TOML's distinct options and the CLI count; duplicate, missing and extra options are refused |
| Rules (a) through (d) | Duplicate names within/across files; covered/gap/pending contradictions; wrong/missing markers; unlisted files/functions; and wrong-owner paths are refused | Synthetic trees exercise every defect class, worker isolation and pending-without-test behavior |
| Source inspection | Parametrized definitions count once, direct/nested `Test*` methods and async definitions count, test modules are never imported | Positive collection tests plus duplicate and unlisted definitions in each supported scope |
| Marker and map parsing | Markers require exactly three literal positional strings on one `pytest.mark.kernel_role` decorator; malformed values produce errors; padded cells normalize without damaging inline code prose | Variable, numeric, arity, keyword, unpack, f-string, duplicate, wrong-namespace and indirect-marker cases; whitespace and multiple-code-span regressions |
| Final-mode semantics | `--final` refuses pending rows even with a matching `--worker` | Existing and absent pending functions tested; original checker incorrectly accepted an existing own-worker pending test |
| Numerics report | Join by test function, preserve parameter cases and separate functions, show map option/owner/status, list not-run options and gaps | Synthetic JSONL checks function joins despite misleading row labels, parameter IDs containing `::`, aggregation, shared legacy functions, supplementary stages, setup skips, obsolete rows and Markdown escaping |
| Interpreter and exit behavior | `$PYTHON` overrides both pytest and renderer; pytest failures take precedence, renderer failures also fail the command | Fake interpreter with a space in its path; passing render and three failure combinations; no CUDA needed for these tests |

The source checker already recognized direct async functions and ordinary parametrized functions;
these behaviors are preserved and now tested. Nested classes, nonliteral marker handling, final/worker
interaction and map-cell parsing are actual fixes. No tolerance was changed.

## Acceptance

All commands below exited 0. The single warning is the existing Starlette/AnyIO
`BlockingPortal` deprecation.

```text
$ .venv/bin/python scripts/check_test_uniqueness.py
kernel test map: 72 option rows, 12 covered, 60 pending, 0 gap; 12 numerics test functions; 0 errors

$ .venv/bin/python scripts/check_test_uniqueness.py --worker OPT-F -v
[60 notes identify the other workers' pending rows]
kernel test map: 72 option rows, 12 covered, 60 pending, 0 gap; 12 numerics test functions; 0 errors

$ .venv/bin/python -m pytest -q -p no:cacheprovider tests/server/kernels/test_registry.py
66 passed, 1 warning in 0.49s

$ PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python -m pytest -q -p no:cacheprovider tests/server/kernels/test_registry.py
66 passed, 1 warning in 0.51s

$ scripts/gate.sh
1155 passed, 184 skipped, 1 warning in 42.10s

$ PYTHON=$PWD/.venv/bin/python PYTHONPATH=$PWD scripts/kernel-numerics-report.sh
16 skipped, 1 warning in 0.03s

$ PYTHON=/home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python PYTHONPATH=$PWD scripts/kernel-numerics-report.sh
9 passed, 7 skipped, 1 warning in 6.56s

$ bash -n scripts/kernel-numerics-report.sh
$ git diff --check
```

The gate's exact last line is `1155 passed, 184 skipped, 1 warning in 42.10s`. The shared venv has no torch; its 16 numerics cases
all record setup skips explaining that torch cannot be imported. The registry suite requires no torch.
The existing CUDA interpreter was used without creating or modifying a venv.

## Original-code failure evidence

The checker from baseline commit `92673ea43760ebe16627d215667cd181bd16bdc1` was loaded with
`git show 92673ea:scripts/check_test_uniqueness.py` into a separate module. A wrapper only redirected
its original `ROOT`, `MAP`, `TOML`, `KERNEL_TESTS` and `NUMERICS` globals to each synthetic temporary
tree; it adapted the new `root` argument without changing validation logic. Current regression
assertions were then run against both implementations. Nothing in the working checker was mutated.
The baseline's nonstring marker crashes with `TypeError`; the current checker returns a diagnostic.

Executed with `.venv/bin/python /tmp/optf-baseline-regressions.py`:

```text
repository: /home/ckl/projects/superinfer-wt/OPT-F
baseline commit: 92673ea43760ebe16627d215667cd181bd16bdc1
baseline path adapter: ROOT, MAP, TOML, KERNEL_TESTS and NUMERICS only
case | baseline regression assertion | current regression assertion
variable marker arguments match map strings | AssertionError | PASS
nonstring marker argument | TypeError | PASS
marker keyword unpack | AssertionError | PASS
marker extra keyword | AssertionError | PASS
nested class unlisted test | AssertionError | PASS
nested class duplicate test | AssertionError | PASS
final with worker pending existing test | AssertionError | PASS
spaces inside backticks | AssertionError | PASS
inline code prose and multiple code spans | AssertionError | PASS
9 comparisons: baseline failures 9; current passes 9; comparison failures 0
```

The nine cases invoke the committed regression functions
`test_registry_nonliteral_or_malformed_markers_are_refused`,
`test_registry_unlisted_collected_function_is_refused`,
`test_registry_duplicate_methods_and_async_definitions_are_refused`,
`test_registry_status_conflicts_are_refused`,
`test_registry_spaces_inside_backticks_are_normalized` and
`test_registry_cell_trimming_preserves_inline_code_in_prose` with the inputs shown above.
This is behavioral failure evidence, not a failure caused by the baseline lacking the new API.
There are no OPT-F numerical kernel rows requiring an adapter mutation.

## CUDA report output on this branch

The following is the report script's complete stdout from the final CUDA run, with only legacy
tests present. It ran on an RTX 4070 Ti SUPER, SM89, with the pinned SM90 profile. Nine cases pass;
six DeepGEMM cases skip because the device is below SM90, and the legacy absorb-einsum case skips
because the selected option has no runner in that legacy test. The latter stays a supplementary
legacy entry and is not credited to OPT-E's pending option.

There are 63 not-run options: 60 pending worker options and three unselected legacy alternatives.
A recorded skip counts as a result for reporting; it does not establish numerical correctness.
The map has no gap rows on this branch; synthetic tests cover gap listing and reasons. Device
results here do not validate SM90-only kernels. The pre-existing `mhc.pre` test uses fp32 torch
prenorm partials when DeepGEMM is absent, as documented in `docs/reports/kernel-numerics.md`.

| role | kernel | map row | owner | map status | tolerance | observed max error | obs/tol | result | device |
|---|---|---|---|---|---|---|---|---|---|
| absorb_einsum | `fp8_einsum_bf16_out` | - | legacy | not a role row | - | - | - | skip: no numerics runner for 'fp8_einsum_bf16_out', the kernel profile sm90 selects | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| attention.prefill | `torch_sparse_attention` | deepseek_v4_1/attention/torch_sparse_attention | legacy | covered | 7.8e-03 | 1.78e-03 | 0.23 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| attention.decode | `torch_sparse_attention` | deepseek_v4_1/attention/torch_sparse_attention | legacy | covered | 7.8e-03 | 2.17e-03 | 0.28 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| gate.gemm | `bf16_gemm_nt` | deepseek_v4_1/gate/bf16_gemm_nt+moe_topk_gate | legacy | covered | - | - | - | skip: deep_gemm kernels need SM90+; device is NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| gate.topk | `moe_topk_gate` | deepseek_v4_1/gate/bf16_gemm_nt+moe_topk_gate | legacy | covered | 1.0e-05 | 0.00e+00 | 0.00 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| index | `fp8_fp4_mqa_logits(non-MX)` | deepseek_v4_1/index/fp8_fp4_mqa_logits(non-MX) | legacy | covered | - | - | - | skip: deep_gemm kernels need SM90+; device is NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| candidate_index | `triton_candidate_mqa_logits` | deepseek_v4_1/candidate_index/triton_candidate_mqa_logits | legacy | covered | 1.0e-05 | 3.36e-07 | 0.03 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| decode_index[page64] | `fp8_fp4_paged_mqa_logits` | deepseek_v4_1/decode_index/fp8_fp4_paged_mqa_logits | legacy | covered | - | - | - | skip: deep_gemm kernels need SM90+; device is NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| decode_index[page64-candidates] | `triton_paged_mqa_logits` | deepseek_v4_1/decode_index/triton_paged_mqa_logits | legacy | covered | 1.0e-03 | 1.66e-04 | 0.17 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| decode_index[page32] | `triton_paged_mqa_logits` | deepseek_v4_1/decode_index/triton_paged_mqa_logits | legacy | covered | 1.0e-03 | 1.42e-04 | 0.14 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| decode_index[page128-candidates] | `triton_paged_mqa_logits` | deepseek_v4_1/decode_index/triton_paged_mqa_logits | legacy | covered | 1.0e-03 | 1.98e-04 | 0.20 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| mhc.prenorm_gemm | `tf32_hc_prenorm_gemm` | deepseek_v4_1/mhc/tile_kernels.mhc | legacy | covered | - | - | - | skip: deep_gemm kernels need SM90+; device is NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| mhc.pre | `tile_kernels.mhc` | deepseek_v4_1/mhc/tile_kernels.mhc | legacy | covered | 7.8e-03 | 2.54e-03 | 0.32 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| mhc.post | `tile_kernels.mhc` | deepseek_v4_1/mhc/tile_kernels.mhc | legacy | covered | 7.8e-03 | 2.20e-03 | 0.28 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| moe[bf16xbf16] | `m_grouped_bf16_gemm_nt_contiguous` | deepseek_v4_1/moe/m_grouped_bf16_gemm_nt_contiguous | legacy | covered | - | - | - | skip: deep_gemm kernels need SM90+; device is NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| moe[fp8xfp8] | `m_grouped_fp8_fp4_gemm_nt_contiguous` | deepseek_v4_1/moe/m_grouped_fp8_fp4_gemm_nt_contiguous | legacy | covered | - | - | - | skip: deep_gemm kernels need SM90+; device is NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |

Map rows with no recorded result in this run (not run):

| family | role | kernel | test function | owner | map status | result |
|---|---|---|---|---|---|---|
| deepseek_v4_1 | attention | `fused_norm_rope_attn_rope_cast` | `test_attn_dsv4_attention_fused_norm_rope_attn_rope_cast` | OPT-A | pending | not run |
| deepseek_v4_1 | attention | `flash_mla` | `test_attn_dsv4_attention_flash_mla` | OPT-A | pending | not run |
| deepseek_v4_1 | attention | `flashinfer_mla_sparse_sm90` | `test_attn_dsv4_attention_flashinfer_mla_sparse_sm90` | OPT-A | pending | not run |
| deepseek_v4_1 | moe | `bf16_mega_moe` | `test_moe_dsv4_moe_bf16_mega_moe` | OPT-B | pending | not run |
| deepseek_v4_1 | moe | `fp8_fp4_mega_moe` | `test_moe_dsv4_moe_fp8_fp4_mega_moe` | OPT-B | pending | not run |
| deepseek_v4_1 | gate | `bf16_mega_gate` | `test_moe_dsv4_gate_bf16_mega_gate` | OPT-B | pending | not run |
| deepseek_v4_1 | mhc | `mega_mhc` | `test_cache_dsv4_mhc_mega_mhc` | OPT-E | pending | not run |
| deepseek_v4_1 | index | `fp8_fp4_mqa_logits` | `test_index_dsv4_index_fp8_fp4_mqa_logits` | OPT-C | pending | not run |
| deepseek_v4_1 | candidate_index | `fp8_fp4_sparse_mqa_logits` | `test_index_dsv4_candidate_index_fp8_fp4_sparse_mqa_logits` | OPT-C | pending | not run |
| deepseek_v4_1 | candidate_index | `torch_candidate_mqa_logits` | `test_candidate_index` | legacy | covered | not run |
| deepseek_v4_1 | decode_index | `fp8_fp4_paged_sparse_mqa_logits` | `test_index_dsv4_decode_index_fp8_fp4_paged_sparse_mqa_logits` | OPT-C | pending | not run |
| deepseek_v4_1 | decode_index | `fp8_paged_mqa_logits+candidate_gather` | `test_decode_index` | legacy | covered | not run |
| deepseek_v4_1 | decode_index | `torch_candidate_mqa_logits` | `test_decode_index` | legacy | covered | not run |
| deepseek_v4_1 | absorb_einsum | `fp8_einsum_fp8_out` | `test_cache_dsv4_absorb_einsum_fp8_einsum_fp8_out` | OPT-E | pending | not run |
| deepseek_v4_1 | absorb_einsum | `fp8_einsum_bf16_out` | `test_cache_dsv4_absorb_einsum_fp8_einsum_bf16_out` | OPT-E | pending | not run |
| deepseek_v4_1 | rope_cast | `triton_rope_cast` | `test_small_dsv4_rope_cast_triton_rope_cast` | OPT-D | pending | not run |
| deepseek_v4_1 | rope_cast | `rotary+per_token_cast` | `test_small_dsv4_rope_cast_rotary_per_token_cast` | OPT-D | pending | not run |
| deepseek_v4_1 | index_topk | `triton_topk_remap` | `test_index_dsv4_index_topk_triton_topk_remap` | OPT-C | pending | not run |
| deepseek_v4_1 | index_topk | `topk+convert_kv_index` | `test_index_dsv4_index_topk_topk_convert_kv_index` | OPT-C | pending | not run |
| glm_5_3 | flash_kda.prefill | `flashkda_prefill` | `test_attn_glm53_flash_kda_prefill_flashkda_prefill` | OPT-A | pending | not run |
| glm_5_3 | flash_kda.prefill | `chunk_kda_with_fused_gate` | `test_attn_glm53_flash_kda_prefill_chunk_kda_with_fused_gate` | OPT-A | pending | not run |
| glm_5_3 | kda.decode | `fused_kda_decode` | `test_attn_glm53_kda_decode_fused_kda_decode` | OPT-A | pending | not run |
| glm_5_3 | kda.decode | `fused_recurrent_kda` | `test_attn_glm53_kda_decode_fused_recurrent_kda` | OPT-A | pending | not run |
| glm_5_3 | causal_conv1d | `causal_conv1d` | `test_small_glm53_causal_conv1d_causal_conv1d` | OPT-D | pending | not run |
| glm_5_3 | fla.fused_rms_norm_gated | `fused_rms_norm_gated` | `test_small_glm53_fla_fused_rms_norm_gated_fused_rms_norm_gated` | OPT-D | pending | not run |
| glm_5_3 | kda.state_checkpoint | `kda_checkpoint` | `test_cache_glm53_kda_state_checkpoint_kda_checkpoint` | OPT-E | pending | not run |
| glm_5_3 | flashinfer.mla_sparse_sm90 | `flashinfer_mla_sparse_sm90` | `test_attn_glm53_flashinfer_mla_sparse_sm90_flashinfer_mla_sparse_sm90` | OPT-A | pending | not run |
| glm_5_3 | deep_gemm.fp8_paged_mqa_logits | `fp8_paged_mqa_logits` | `test_index_glm53_deep_gemm_fp8_paged_mqa_logits_fp8_paged_mqa_logits` | OPT-C | pending | not run |
| glm_5_3 | deep_gemm.fp8_paged_mqa_logits | `triton_sparse_indexer` | `test_index_glm53_deep_gemm_fp8_paged_mqa_logits_triton_sparse_indexer` | OPT-C | pending | not run |
| glm_5_3 | indexer.topk | `indexer_topk` | `test_index_glm53_indexer_topk_indexer_topk` | OPT-C | pending | not run |
| glm_5_3 | indexer.topk | `flashinfer_topk` | `test_index_glm53_indexer_topk_flashinfer_topk` | OPT-C | pending | not run |
| glm_5_3 | glm5.kpool_compress | `kpool_compress` | `test_index_glm53_glm5_kpool_compress_kpool_compress` | OPT-C | pending | not run |
| glm_5_3 | moe.triton_cutlass_fp8 | `triton_cutlass_moe` | `test_moe_glm53_moe_triton_cutlass_fp8_triton_cutlass_moe` | OPT-B | pending | not run |
| glm_5_3 | moe.triton_cutlass_fp8 | `triton_fused_moe` | `test_moe_glm53_moe_triton_cutlass_fp8_triton_fused_moe` | OPT-B | pending | not run |
| glm_5_3 | moe.flashinfer_cutlass_fp8 | `flashinfer_cutlass_moe` | `test_moe_glm53_moe_flashinfer_cutlass_fp8_flashinfer_cutlass_moe` | OPT-B | pending | not run |
| glm_5_3 | moe.flashinfer_cutlass_fp8 | `triton_cutlass_moe` | `test_moe_glm53_moe_flashinfer_cutlass_fp8_triton_cutlass_moe` | OPT-B | pending | not run |
| glm_5_3 | moe.grouped_topk_sigmoid | `grouped_topk_sigmoid` | `test_moe_glm53_moe_grouped_topk_sigmoid_grouped_topk_sigmoid` | OPT-B | pending | not run |
| glm_5_3 | moe.grouped_topk_sigmoid | `fused_topk_bias_router` | `test_moe_glm53_moe_grouped_topk_sigmoid_fused_topk_bias_router` | OPT-B | pending | not run |
| glm_5_3 | moe.ep_dispatch | `deepep_dispatch_combine` | `test_moe_glm53_moe_ep_dispatch_deepep_dispatch_combine` | OPT-B | pending | not run |
| glm_5_3 | moe.ep_dispatch | `tp_no_dp_ep` | `test_moe_glm53_moe_ep_dispatch_tp_no_dp_ep` | OPT-B | pending | not run |
| glm_5_3 | fp8.scaled_mm_blockwise | `scaled_mm_blockwise_sm90_fp8` | `test_small_glm53_fp8_scaled_mm_blockwise_scaled_mm_blockwise_sm90_fp8` | OPT-D | pending | not run |
| glm_5_3 | fp8.scaled_mm_blockwise | `deepgemm_fp8_gemm_nt` | `test_small_glm53_fp8_scaled_mm_blockwise_deepgemm_fp8_gemm_nt` | OPT-D | pending | not run |
| glm_5_3 | fp8.per_token_group_quant | `per_token_group_quant` | `test_small_glm53_fp8_per_token_group_quant_per_token_group_quant` | OPT-D | pending | not run |
| glm_5_3 | mhc.tilelang | `mhc_tilelang` | `test_cache_glm53_mhc_tilelang_mhc_tilelang` | OPT-E | pending | not run |
| glm_5_3 | mhc.tilelang | `mhc_triton` | `test_cache_glm53_mhc_tilelang_mhc_triton` | OPT-E | pending | not run |
| kimi_k3 | moe.marlin_mxfp4 | `marlin_mxfp4_w4a16` | `test_moe_k3_moe_marlin_mxfp4_marlin_mxfp4_w4a16` | OPT-B | pending | not run |
| kimi_k3 | kimi_k3.attn_res | `attn_res_triton` | `test_attn_k3_kimi_k3_attn_res_attn_res_triton` | OPT-A | pending | not run |
| kimi_k3 | flash_kda.prefill_k3 | `flash_kda_prefill` | `test_attn_k3_flash_kda_prefill_k3_flash_kda_prefill` | OPT-A | pending | not run |
| kimi_k3 | flash_kda.prefill_k3 | `fla_chunk_kda` | `test_attn_k3_flash_kda_prefill_k3_fla_chunk_kda` | OPT-A | pending | not run |
| kimi_k3 | kda.decode_k3 | `fused_kda_decode` | `test_attn_k3_kda_decode_k3_fused_kda_decode` | OPT-A | pending | not run |
| kimi_k3 | kda.decode_k3 | `fla_fused_recurrent_kda` | `test_attn_k3_kda_decode_k3_fla_fused_recurrent_kda` | OPT-A | pending | not run |
| kimi_k3 | flash_mla.dense_nope_576 | `flashmla_dense_nope_576` | `test_attn_k3_flash_mla_dense_nope_576_flashmla_dense_nope_576` | OPT-A | pending | not run |
| kimi_k3 | kimi_k3.mla_kv_insert | `fused_kimi_k3_mla_kv_insert` | `test_small_k3_kimi_k3_mla_kv_insert_fused_kimi_k3_mla_kv_insert` | OPT-D | pending | not run |
| kimi_k3 | causal_conv1d_k3 | `causal_conv1d` | `test_small_k3_causal_conv1d_k3_causal_conv1d` | OPT-D | pending | not run |
| kimi_k3 | causal_conv1d_k3 | `fla_causal_conv1d` | `test_small_k3_causal_conv1d_k3_fla_causal_conv1d` | OPT-D | pending | not run |
| kimi_k3 | act.situ_and_mul | `situ_and_mul` | `test_small_k3_act_situ_and_mul_situ_and_mul` | OPT-D | pending | not run |
| kimi_k3 | kimi_k3.latent_moe | `latent_moe_allreduce_overlap` | `test_moe_k3_kimi_k3_latent_moe_latent_moe_allreduce_overlap` | OPT-B | pending | not run |
| kimi_k3 | moe.grouped_topk_sigmoid_k3 | `grouped_topk_sigmoid` | `test_moe_k3_moe_grouped_topk_sigmoid_k3_grouped_topk_sigmoid` | OPT-B | pending | not run |
| kimi_k3 | moe.ep_dispatch_k3 | `moonep_dispatch_combine` | `test_moe_k3_moe_ep_dispatch_k3_moonep_dispatch_combine` | OPT-B | pending | not run |
| kimi_k3 | moe.ep_dispatch_k3 | `deepep_dispatch_combine` | `test_moe_k3_moe_ep_dispatch_k3_deepep_dispatch_combine` | OPT-B | pending | not run |
| kimi_k3 | fla.fused_rms_norm_gated_k3 | `fused_rms_norm_gated` | `test_small_k3_fla_fused_rms_norm_gated_k3_fused_rms_norm_gated` | OPT-D | pending | not run |
| kimi_k3 | kimi_k3.low_latency_proj | `kimi_k3_projections_sm90` | `test_small_k3_kimi_k3_low_latency_proj_kimi_k3_projections_sm90` | OPT-D | pending | not run |
| kimi_k3 | kimi_k3.low_latency_proj | `torch_mm` | `test_small_k3_kimi_k3_low_latency_proj_torch_mm` | OPT-D | pending | not run |

Map gaps and their reasons:

None.

## Findings outside OPT-F paths

No new defect outside the owned files was found. The existing legacy absorb-einsum no-runner skip,
SM90-only DeepGEMM skips, unselected legacy alternatives and Starlette deprecation are reported above.
The other workers' pending rows remain for the lead to update while merging their branches.
