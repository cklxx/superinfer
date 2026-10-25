# OPT-E: operator numerics tests, bucket E

Read `docs/brief-opt-tests-common.md` first. Its rules are part of this brief.

Worker id: `OPT-E`. Branch: `opt-tests-e`. Bucket glob: `tests/server/kernels/numerics/test_cache_*.py`.

Scope: cache and glue: `mega_mhc`, GLM-5.3 mhc (TileLang and Triton), the absorb einsum (`fp8_einsum_fp8_out`, `fp8_einsum_bf16_out`: the kernels the SM90 profile actually selects; legacy `test_absorb_einsum.py` tests `torch_bf16_einsum`, which the toml no longer lists, so it always skips), and the GLM-5.3 KDA state checkpoint. The lead brief also named paged KV write/read, engram and sampling/argmax. None of those is a `kernels.toml` option, so none can be a map row. Report what tests exist for them (search `tests/`) and what is missing, but do not add tests for them.

## Your paths

**You may create or edit only the files listed here. A test outside your paths is a defect you report, not a file you edit.**

- `tests/server/kernels/numerics/test_cache_dsv4.py`
- `tests/server/kernels/numerics/test_cache_glm53.py`
- `docs/reports/opt-tests-E.md`

## Your rows (6)

| family | role | kernel | test file | test function |
|---|---|---|---|---|
| deepseek_v4_1 | mhc | `mega_mhc` | `tests/server/kernels/numerics/test_cache_dsv4.py` | `test_cache_dsv4_mhc_mega_mhc` |
| deepseek_v4_1 | absorb_einsum | `fp8_einsum_fp8_out` | `tests/server/kernels/numerics/test_cache_dsv4.py` | `test_cache_dsv4_absorb_einsum_fp8_einsum_fp8_out` |
| deepseek_v4_1 | absorb_einsum | `fp8_einsum_bf16_out` | `tests/server/kernels/numerics/test_cache_dsv4.py` | `test_cache_dsv4_absorb_einsum_fp8_einsum_bf16_out` |
| glm_5_3 | kda.state_checkpoint | `kda_checkpoint` | `tests/server/kernels/numerics/test_cache_glm53.py` | `test_cache_glm53_kda_state_checkpoint_kda_checkpoint` |
| glm_5_3 | mhc.tilelang | `mhc_tilelang` | `tests/server/kernels/numerics/test_cache_glm53.py` | `test_cache_glm53_mhc_tilelang_mhc_tilelang` |
| glm_5_3 | mhc.tilelang | `mhc_triton` | `tests/server/kernels/numerics/test_cache_glm53.py` | `test_cache_glm53_mhc_tilelang_mhc_triton` |

For each row: write the test with exactly this name and a `@pytest.mark.kernel_role` marker naming the row, or propose `gap: <reason>` in your report, with no test. Check your work with:

    .venv/bin/python scripts/check_test_uniqueness.py --worker OPT-E -v
