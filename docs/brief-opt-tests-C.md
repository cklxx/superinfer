# OPT-C: operator numerics tests, bucket C

Read `docs/brief-opt-tests-common.md` first. Its rules are part of this brief.

Worker id: `OPT-C`. Branch: `opt-tests-c`. Bucket glob: `tests/server/kernels/numerics/test_index_*.py`.

Scope: indexer: the MX FP8xFP4 MQA logits (dense, sparse candidate, paged sparse), index top-k and remap (`triton_topk_remap` and `topk+convert_kv_index`), GLM-5.3 paged MQA logits / sparse indexer, indexer top-k, kpool compress. The non-MX dense, candidate and decode rows are already covered by legacy `test_index.py`; `tests/server/kernels/test_indexer_*.py` and `test_fused_small.py` test some of these kernels outside `numerics/`. Read them; your tests must be the numerics-suite row (env, profile, recorded tolerance) and must not copy their function names.

## Your paths

**You may create or edit only the files listed here. A test outside your paths is a defect you report, not a file you edit.**

- `tests/server/kernels/numerics/test_index_dsv4.py`
- `tests/server/kernels/numerics/test_index_glm53.py`
- `docs/reports/opt-tests-C.md`

## Your rows (10)

| family | role | kernel | test file | test function |
|---|---|---|---|---|
| deepseek_v4_1 | index | `fp8_fp4_mqa_logits` | `tests/server/kernels/numerics/test_index_dsv4.py` | `test_index_dsv4_index_fp8_fp4_mqa_logits` |
| deepseek_v4_1 | candidate_index | `fp8_fp4_sparse_mqa_logits` | `tests/server/kernels/numerics/test_index_dsv4.py` | `test_index_dsv4_candidate_index_fp8_fp4_sparse_mqa_logits` |
| deepseek_v4_1 | decode_index | `fp8_fp4_paged_sparse_mqa_logits` | `tests/server/kernels/numerics/test_index_dsv4.py` | `test_index_dsv4_decode_index_fp8_fp4_paged_sparse_mqa_logits` |
| deepseek_v4_1 | index_topk | `triton_topk_remap` | `tests/server/kernels/numerics/test_index_dsv4.py` | `test_index_dsv4_index_topk_triton_topk_remap` |
| deepseek_v4_1 | index_topk | `topk+convert_kv_index` | `tests/server/kernels/numerics/test_index_dsv4.py` | `test_index_dsv4_index_topk_topk_convert_kv_index` |
| glm_5_3 | deep_gemm.fp8_paged_mqa_logits | `fp8_paged_mqa_logits` | `tests/server/kernels/numerics/test_index_glm53.py` | `test_index_glm53_deep_gemm_fp8_paged_mqa_logits_fp8_paged_mqa_logits` |
| glm_5_3 | deep_gemm.fp8_paged_mqa_logits | `triton_sparse_indexer` | `tests/server/kernels/numerics/test_index_glm53.py` | `test_index_glm53_deep_gemm_fp8_paged_mqa_logits_triton_sparse_indexer` |
| glm_5_3 | indexer.topk | `indexer_topk` | `tests/server/kernels/numerics/test_index_glm53.py` | `test_index_glm53_indexer_topk_indexer_topk` |
| glm_5_3 | indexer.topk | `flashinfer_topk` | `tests/server/kernels/numerics/test_index_glm53.py` | `test_index_glm53_indexer_topk_flashinfer_topk` |
| glm_5_3 | glm5.kpool_compress | `kpool_compress` | `tests/server/kernels/numerics/test_index_glm53.py` | `test_index_glm53_glm5_kpool_compress_kpool_compress` |

For each row: write the test with exactly this name and a `@pytest.mark.kernel_role` marker naming the row, or propose `gap: <reason>` in your report, with no test. Check your work with:

    .venv/bin/python scripts/check_test_uniqueness.py --worker OPT-C -v
