# OPT-A: operator numerics tests, bucket A

Read `docs/brief-opt-tests-common.md` first. Its rules are part of this brief.

Worker id: `OPT-A`. Branch: `opt-tests-a`. Bucket glob: `tests/server/kernels/numerics/test_attn_*.py`.

Scope: attention: flash_mla sparse prefill/decode and dense nope-576, FlashInfer MLA SM90, the fused norm/rope/attn path, KDA prefill/decode (GLM-5.3 and Kimi-K3), Kimi-K3 attn_res. The torch reference (`torch_sparse_attention`) is already covered by legacy `test_attention.py`. Read it and do not duplicate it.

## Your paths

**You may create or edit only the files listed here. A test outside your paths is a defect you report, not a file you edit.**

- `tests/server/kernels/numerics/test_attn_dsv4.py`
- `tests/server/kernels/numerics/test_attn_glm53.py`
- `tests/server/kernels/numerics/test_attn_k3.py`
- `docs/reports/opt-tests-A.md`

## Your rows (14)

| family | role | kernel | test file | test function |
|---|---|---|---|---|
| deepseek_v4_1 | attention | `fused_norm_rope_attn_rope_cast` | `tests/server/kernels/numerics/test_attn_dsv4.py` | `test_attn_dsv4_attention_fused_norm_rope_attn_rope_cast` |
| deepseek_v4_1 | attention | `flash_mla` | `tests/server/kernels/numerics/test_attn_dsv4.py` | `test_attn_dsv4_attention_flash_mla` |
| deepseek_v4_1 | attention | `flashinfer_mla_sparse_sm90` | `tests/server/kernels/numerics/test_attn_dsv4.py` | `test_attn_dsv4_attention_flashinfer_mla_sparse_sm90` |
| glm_5_3 | flash_kda.prefill | `flashkda_prefill` | `tests/server/kernels/numerics/test_attn_glm53.py` | `test_attn_glm53_flash_kda_prefill_flashkda_prefill` |
| glm_5_3 | flash_kda.prefill | `chunk_kda_with_fused_gate` | `tests/server/kernels/numerics/test_attn_glm53.py` | `test_attn_glm53_flash_kda_prefill_chunk_kda_with_fused_gate` |
| glm_5_3 | kda.decode | `fused_kda_decode` | `tests/server/kernels/numerics/test_attn_glm53.py` | `test_attn_glm53_kda_decode_fused_kda_decode` |
| glm_5_3 | kda.decode | `fused_recurrent_kda` | `tests/server/kernels/numerics/test_attn_glm53.py` | `test_attn_glm53_kda_decode_fused_recurrent_kda` |
| glm_5_3 | flashinfer.mla_sparse_sm90 | `flashinfer_mla_sparse_sm90` | `tests/server/kernels/numerics/test_attn_glm53.py` | `test_attn_glm53_flashinfer_mla_sparse_sm90_flashinfer_mla_sparse_sm90` |
| kimi_k3 | kimi_k3.attn_res | `attn_res_triton` | `tests/server/kernels/numerics/test_attn_k3.py` | `test_attn_k3_kimi_k3_attn_res_attn_res_triton` |
| kimi_k3 | flash_kda.prefill_k3 | `flash_kda_prefill` | `tests/server/kernels/numerics/test_attn_k3.py` | `test_attn_k3_flash_kda_prefill_k3_flash_kda_prefill` |
| kimi_k3 | flash_kda.prefill_k3 | `fla_chunk_kda` | `tests/server/kernels/numerics/test_attn_k3.py` | `test_attn_k3_flash_kda_prefill_k3_fla_chunk_kda` |
| kimi_k3 | kda.decode_k3 | `fused_kda_decode` | `tests/server/kernels/numerics/test_attn_k3.py` | `test_attn_k3_kda_decode_k3_fused_kda_decode` |
| kimi_k3 | kda.decode_k3 | `fla_fused_recurrent_kda` | `tests/server/kernels/numerics/test_attn_k3.py` | `test_attn_k3_kda_decode_k3_fla_fused_recurrent_kda` |
| kimi_k3 | flash_mla.dense_nope_576 | `flashmla_dense_nope_576` | `tests/server/kernels/numerics/test_attn_k3.py` | `test_attn_k3_flash_mla_dense_nope_576_flashmla_dense_nope_576` |

For each row: write the test with exactly this name and a `@pytest.mark.kernel_role` marker naming the row, or propose `gap: <reason>` in your report, with no test. Check your work with:

    .venv/bin/python scripts/check_test_uniqueness.py --worker OPT-A -v
