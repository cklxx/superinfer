# OPT-D: operator numerics tests, bucket D

Read `docs/brief-opt-tests-common.md` first. Its rules are part of this brief.

Worker id: `OPT-D`. Branch: `opt-tests-d`. Bucket glob: `tests/server/kernels/numerics/test_small_*.py`.

Scope: small ops: rope+cast (`triton_rope_cast`, `rotary+per_token_cast`), fused RMS norm gated, FP8 per-token-group quant and blockwise scaled_mm, Kimi-K3 MLA kv insert, situ_and_mul, causal_conv1d (GLM-5.3 and Kimi-K3), Kimi-K3 low-latency projections. `tests/server/kernels/test_fused_small.py` and `superinfer/kernels/fused/reference.py` already test the fused small kernels outside `numerics/`. Reuse the references by import where they are the float32 reference, and do not copy test names.

## Your paths

**You may create or edit only the files listed here. A test outside your paths is a defect you report, not a file you edit.**

- `tests/server/kernels/numerics/test_small_dsv4.py`
- `tests/server/kernels/numerics/test_small_glm53.py`
- `tests/server/kernels/numerics/test_small_k3.py`
- `docs/reports/opt-tests-D.md`

## Your rows (14)

| family | role | kernel | test file | test function |
|---|---|---|---|---|
| deepseek_v4_1 | rope_cast | `triton_rope_cast` | `tests/server/kernels/numerics/test_small_dsv4.py` | `test_small_dsv4_rope_cast_triton_rope_cast` |
| deepseek_v4_1 | rope_cast | `rotary+per_token_cast` | `tests/server/kernels/numerics/test_small_dsv4.py` | `test_small_dsv4_rope_cast_rotary_per_token_cast` |
| glm_5_3 | causal_conv1d | `causal_conv1d` | `tests/server/kernels/numerics/test_small_glm53.py` | `test_small_glm53_causal_conv1d_causal_conv1d` |
| glm_5_3 | fla.fused_rms_norm_gated | `fused_rms_norm_gated` | `tests/server/kernels/numerics/test_small_glm53.py` | `test_small_glm53_fla_fused_rms_norm_gated_fused_rms_norm_gated` |
| glm_5_3 | fp8.scaled_mm_blockwise | `scaled_mm_blockwise_sm90_fp8` | `tests/server/kernels/numerics/test_small_glm53.py` | `test_small_glm53_fp8_scaled_mm_blockwise_scaled_mm_blockwise_sm90_fp8` |
| glm_5_3 | fp8.scaled_mm_blockwise | `deepgemm_fp8_gemm_nt` | `tests/server/kernels/numerics/test_small_glm53.py` | `test_small_glm53_fp8_scaled_mm_blockwise_deepgemm_fp8_gemm_nt` |
| glm_5_3 | fp8.per_token_group_quant | `per_token_group_quant` | `tests/server/kernels/numerics/test_small_glm53.py` | `test_small_glm53_fp8_per_token_group_quant_per_token_group_quant` |
| kimi_k3 | kimi_k3.mla_kv_insert | `fused_kimi_k3_mla_kv_insert` | `tests/server/kernels/numerics/test_small_k3.py` | `test_small_k3_kimi_k3_mla_kv_insert_fused_kimi_k3_mla_kv_insert` |
| kimi_k3 | causal_conv1d_k3 | `causal_conv1d` | `tests/server/kernels/numerics/test_small_k3.py` | `test_small_k3_causal_conv1d_k3_causal_conv1d` |
| kimi_k3 | causal_conv1d_k3 | `fla_causal_conv1d` | `tests/server/kernels/numerics/test_small_k3.py` | `test_small_k3_causal_conv1d_k3_fla_causal_conv1d` |
| kimi_k3 | act.situ_and_mul | `situ_and_mul` | `tests/server/kernels/numerics/test_small_k3.py` | `test_small_k3_act_situ_and_mul_situ_and_mul` |
| kimi_k3 | fla.fused_rms_norm_gated_k3 | `fused_rms_norm_gated` | `tests/server/kernels/numerics/test_small_k3.py` | `test_small_k3_fla_fused_rms_norm_gated_k3_fused_rms_norm_gated` |
| kimi_k3 | kimi_k3.low_latency_proj | `kimi_k3_projections_sm90` | `tests/server/kernels/numerics/test_small_k3.py` | `test_small_k3_kimi_k3_low_latency_proj_kimi_k3_projections_sm90` |
| kimi_k3 | kimi_k3.low_latency_proj | `torch_mm` | `tests/server/kernels/numerics/test_small_k3.py` | `test_small_k3_kimi_k3_low_latency_proj_torch_mm` |

For each row: write the test with exactly this name and a `@pytest.mark.kernel_role` marker naming the row, or propose `gap: <reason>` in your report, with no test. Check your work with:

    .venv/bin/python scripts/check_test_uniqueness.py --worker OPT-D -v
