# OPT-B: operator numerics tests, bucket B

Read `docs/brief-opt-tests-common.md` first. Its rules are part of this brief.

Worker id: `OPT-B`. Branch: `opt-tests-b`. Bucket glob: `tests/server/kernels/numerics/test_moe_*.py`.

Scope: MoE and gate: mega_moe (BF16 and FP8xFP4), mega_gate, GLM-5.3 cutlass/triton/flashinfer FP8 MoE, grouped top-k sigmoid, DeepEP/MoonEP dispatch+combine, Marlin MXFP4, Kimi-K3 latent MoE. The grouped BF16/FP8 GEMMs and the `bf16_gemm_nt+moe_topk_gate` gate are already covered by legacy `test_moe.py` / `test_gate.py`. Read them and do not duplicate them. For dispatch/combine on one GPU, the numerics are the single-rank round trip; if the library is absent, it is a recorded skip or a gap.

## Your paths

**You may create or edit only the files listed here. A test outside your paths is a defect you report, not a file you edit.**

- `tests/server/kernels/numerics/test_moe_dsv4.py`
- `tests/server/kernels/numerics/test_moe_glm53.py`
- `tests/server/kernels/numerics/test_moe_k3.py`
- `docs/reports/opt-tests-B.md`

## Your rows (16)

| family | role | kernel | test file | test function |
|---|---|---|---|---|
| deepseek_v4_1 | moe | `bf16_mega_moe` | `tests/server/kernels/numerics/test_moe_dsv4.py` | `test_moe_dsv4_moe_bf16_mega_moe` |
| deepseek_v4_1 | moe | `fp8_fp4_mega_moe` | `tests/server/kernels/numerics/test_moe_dsv4.py` | `test_moe_dsv4_moe_fp8_fp4_mega_moe` |
| deepseek_v4_1 | gate | `bf16_mega_gate` | `tests/server/kernels/numerics/test_moe_dsv4.py` | `test_moe_dsv4_gate_bf16_mega_gate` |
| glm_5_3 | moe.triton_cutlass_fp8 | `triton_cutlass_moe` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_triton_cutlass_fp8_triton_cutlass_moe` |
| glm_5_3 | moe.triton_cutlass_fp8 | `triton_fused_moe` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_triton_cutlass_fp8_triton_fused_moe` |
| glm_5_3 | moe.flashinfer_cutlass_fp8 | `flashinfer_cutlass_moe` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_flashinfer_cutlass_fp8_flashinfer_cutlass_moe` |
| glm_5_3 | moe.flashinfer_cutlass_fp8 | `triton_cutlass_moe` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_flashinfer_cutlass_fp8_triton_cutlass_moe` |
| glm_5_3 | moe.grouped_topk_sigmoid | `grouped_topk_sigmoid` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_grouped_topk_sigmoid_grouped_topk_sigmoid` |
| glm_5_3 | moe.grouped_topk_sigmoid | `fused_topk_bias_router` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_grouped_topk_sigmoid_fused_topk_bias_router` |
| glm_5_3 | moe.ep_dispatch | `deepep_dispatch_combine` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_ep_dispatch_deepep_dispatch_combine` |
| glm_5_3 | moe.ep_dispatch | `tp_no_dp_ep` | `tests/server/kernels/numerics/test_moe_glm53.py` | `test_moe_glm53_moe_ep_dispatch_tp_no_dp_ep` |
| kimi_k3 | moe.marlin_mxfp4 | `marlin_mxfp4_w4a16` | `tests/server/kernels/numerics/test_moe_k3.py` | `test_moe_k3_moe_marlin_mxfp4_marlin_mxfp4_w4a16` |
| kimi_k3 | kimi_k3.latent_moe | `latent_moe_allreduce_overlap` | `tests/server/kernels/numerics/test_moe_k3.py` | `test_moe_k3_kimi_k3_latent_moe_latent_moe_allreduce_overlap` |
| kimi_k3 | moe.grouped_topk_sigmoid_k3 | `grouped_topk_sigmoid` | `tests/server/kernels/numerics/test_moe_k3.py` | `test_moe_k3_moe_grouped_topk_sigmoid_k3_grouped_topk_sigmoid` |
| kimi_k3 | moe.ep_dispatch_k3 | `moonep_dispatch_combine` | `tests/server/kernels/numerics/test_moe_k3.py` | `test_moe_k3_moe_ep_dispatch_k3_moonep_dispatch_combine` |
| kimi_k3 | moe.ep_dispatch_k3 | `deepep_dispatch_combine` | `tests/server/kernels/numerics/test_moe_k3.py` | `test_moe_k3_moe_ep_dispatch_k3_deepep_dispatch_combine` |

For each row: write the test with exactly this name and a `@pytest.mark.kernel_role` marker naming the row, or propose `gap: <reason>` in your report, with no test. Check your work with:

    .venv/bin/python scripts/check_test_uniqueness.py --worker OPT-B -v
