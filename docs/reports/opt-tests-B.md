# OPT-B: MoE and gate numerical coverage

Branch: `opt-tests-b`. Briefs: `docs/brief-opt-tests-B.md` and
`docs/brief-opt-tests-common.md`. Baseline: `92673ea`.

Added three mapped test functions (four parameterized cases) for the DeepSeek
mega kernels. Proposed gaps for the thirteen GLM/Kimi options that have no
concrete engine adapter or available external implementation. The GLM/Kimi
modules document those gaps and contain no hollow test functions. Only the four
paths owned by OPT-B changed; the legacy grouped GEMM and gate tests are untouched.

The worker uniqueness check and the complete CPU server suite pass. **The final
`scripts/gate.sh` is blocked by the shared map/gate contract**, described below.
All four new numerical cases skip on this host. No numerical error measurement,
SM100 correctness result, or demonstrated mutation failure is claimed.

## Per-row disposition

Here, **covered** means a mapped adapter test exists, not that its device execution
passed. `SM100 unavailable` means the CUDA run identified an NVIDIA GeForce RTX
4070 Ti SUPER, SM89 under the pinned SM90 profile. The pinned DeepGEMM mega
implementations require architecture major 10, so H200/SM90 also cannot execute
these three options. The shared CPU venv has no torch.

| family/role/kernel | status | observed error and device, or skip reason | fails-on-old-code evidence |
|---|---|---|---|
| deepseek_v4_1/moe/bf16_mega_moe | covered | skip: SM100 unavailable; no measured error | Not established: no SM100 or installed DeepGEMM; a real-adapter mutation would skip before execution. |
| deepseek_v4_1/moe/fp8_fp4_mega_moe | covered; FP8xFP4 and FP8xFP8 cases | skip: SM100 unavailable for both cases; no measured error | Not established: no SM100 or installed DeepGEMM; a real-adapter mutation would skip before execution. |
| deepseek_v4_1/gate/bf16_mega_gate | covered | skip: SM100 unavailable; no measured error | Not established: no SM100 or installed DeepGEMM; a real-adapter mutation would skip before execution. |
| glm_5_3/moe.triton_cutlass_fp8/triton_cutlass_moe | gap: no engine adapter; external vLLM CUTLASS MoE source/package absent | N/A: no executable candidate | N/A: no covered adapter to mutate. |
| glm_5_3/moe.triton_cutlass_fp8/triton_fused_moe | gap: no engine adapter; external vLLM fused MoE source/package absent | N/A: no executable candidate | N/A: no covered adapter to mutate. |
| glm_5_3/moe.flashinfer_cutlass_fp8/flashinfer_cutlass_moe | gap: no engine adapter; vLLM and FlashInfer absent | N/A: no executable candidate | N/A: no covered adapter to mutate. |
| glm_5_3/moe.flashinfer_cutlass_fp8/triton_cutlass_moe | gap: no EP engine adapter; external vLLM CUTLASS MoE source/package absent | N/A: no executable candidate | N/A: no covered adapter to mutate. |
| glm_5_3/moe.grouped_topk_sigmoid/grouped_topk_sigmoid | gap: no GLM router adapter/source; torch.ops._C.grouped_topk is unregistered | N/A: no executable candidate | N/A: no covered adapter to mutate. |
| glm_5_3/moe.grouped_topk_sigmoid/fused_topk_bias_router | gap: no engine adapter or external vLLM router implementation | N/A: no executable candidate | N/A: no covered adapter to mutate. |
| glm_5_3/moe.ep_dispatch/deepep_dispatch_combine | gap: no GLM dispatch/combine adapter; deep_ep and vLLM absent; vendor/DeepEP empty | N/A: no single-rank round-trip implementation available | N/A: no covered adapter to mutate. |
| glm_5_3/moe.ep_dispatch/tp_no_dp_ep | gap: no TP preparation/finalization adapter; external vLLM no_dp_ep.py absent | N/A: no executable candidate | N/A: no covered adapter to mutate. |
| kimi_k3/moe.marlin_mxfp4/marlin_mxfp4_w4a16 | gap: no K3 Marlin adapter/source; vLLM and torch.ops._moe_C.marlin_gemm_moe absent | N/A: no executable candidate | N/A: no covered adapter to mutate. |
| kimi_k3/kimi_k3.latent_moe/latent_moe_allreduce_overlap | gap: no latent-MoE runtime; vllm.models.kimi_k3.nvidia.latent_moe_runner absent | N/A: no executable candidate | N/A: no covered adapter to mutate. |
| kimi_k3/moe.grouped_topk_sigmoid_k3/grouped_topk_sigmoid | gap: no K3 router adapter/source; torch.ops._C.grouped_topk is unregistered | N/A: no executable candidate | N/A: no covered adapter to mutate. |
| kimi_k3/moe.ep_dispatch_k3/moonep_dispatch_combine | gap: no K3 dispatch/combine adapter or MoonEP package/source | N/A: no single-rank round-trip implementation available | N/A: no covered adapter to mutate. |
| kimi_k3/moe.ep_dispatch_k3/deepep_dispatch_combine | gap: no K3 dispatch/combine adapter; deep_ep absent; vendor/DeepEP empty | N/A: no single-rank round-trip implementation available | N/A: no covered adapter to mutate. |

## What the implemented tests exercise

`test_moe_dsv4.py` loads the engine's definitions from
`deepinfer/model_executor/models/v4_modules/mlp.py` using the shared `definitions`
helper. It invokes the explicit SM100 options because the pinned SM90 profile
selects the already-covered grouped GEMMs and unfused gate instead. Real selected
kernel names are included in the numerical case output on supported hardware.

- **BF16 and FP8/FP4 mega-MoE:** `_convert_mega_moe_weight`,
  `DeepseekMoE.post_load_weights`, `_weight_and_sf`, and `mega_moe_forward`.
  A real one-rank DeepGEMM `SymmBuffer` receives prescribed routing, so these tests
  isolate the expert path from the separately tested gate. Eleven tokens, four
  experts, top-2 routing, and hidden/intermediate dimensions of 256 exercise an
  empty expert, one partial route, one masked token, a non-unit routing scale,
  and a 0.75 SwiGLU clamp. Receive counters and the masked output are exact
  assertions. The reference decodes the original quantized operands independently
  and models the BF16/E4M3 intermediate storage boundaries around float32 torch
  GEMMs. No shared experts are included in these cases.
- **Mega-gate:** `DeepseekMoE.gate_forward` calls real
  `deep_gemm.bf16_mega_gate`. The reference computes float32 BF16-input GEMM,
  sqrt-softplus scores, bias-based selection, unbiased normalization, and scaling.
  The 17-token case has 128 experts/top-6, an independent image bias, a masked
  token, a reversed EPLB physical mapping, and supplied output buffers. Expert
  sets and mask behavior must match exactly; weights use the numerical bound.

Each test declares the exact map marker and uses deterministic `env.randn`
inputs, distinct salts, and `env.check` with a module-level `Tolerance`:

| row/kernel | scaled-max-error bound | rationale |
|---|---|---|
| moe/bf16_mega_moe | 2^-6 = 0.015625 | BF16 intermediate/output rounding across two GEMMs, activation, and top-k combine |
| moe/fp8_fp4_mega_moe | 2^-4 = 0.0625 | Same decoded FP8/FP4 operands; internal E4M3 activation rounding boundaries and BF16 accumulation/output rounding |
| gate/bf16_mega_gate | 1e-4 | FP32 BF16-product reduction, sqrt-softplus, and normalization; exact expert-set assertion |

These format-derived bounds are **unmeasured on the target hardware**. They were
not widened in response to any run. The test bodies, signatures, dimension
alignment, scale packing, and reference order were reviewed against an existing
read-only checkout at `/tmp/einsum-src/dg`, commit
`1fc9c66975ee322d628b3288534ca0e9ce12a64d`, exactly the repository's
`vendor/DeepGEMM` gitlink. Relevant upstream files are
`deep_gemm/mega/__init__.py`, `tests/test_mega_moe.py`, `tests/test_mega_gate.py`,
`csrc/apis/mega_moe.hpp`, `csrc/apis/mega_gate.hpp`, and the SM100 implementation
headers. That checkout is not a test runtime dependency. No download or vendor
change was made.

## Why the other rows are gaps

`superinfer/models/ports/README.md:3-5` explicitly says these ports do not supply a
concrete checkpoint/kernel/cache runtime. `glm53.py` and `kimi_k3.py` build model
plans; `runtime.py:24` only declares `PortRuntime.moe`, and its forward path
delegates to an injected runtime. `worker.py` leaves the runtime factory to a
future concrete implementation. A protocol invocation is not an operator adapter.

The GLM implementation paths are external references in `deepinfer/kernels.toml`
at lines 911-953; the K3 counterparts are at lines 1012-1020 and 1100-1128.
Searching `deepinfer/` and `superinfer/` found the option names only in registry
metadata, not implementations. Live package probes in the prescribed environments
found vLLM, FlashInfer, DeepEP, and MoonEP unavailable. The CUDA venv has torch
`2.14.1+cu130`, but neither `torch.ops._C.grouped_topk` nor
`torch.ops._moe_C.marlin_gemm_moe` is registered. `vendor/DeepEP` is empty.
Having Triton installed does not supply the missing vLLM kernels. Substituting
the DeepSeek sqrt-softplus router would not test either family's sigmoid router.

## Validation and external defect

Before adding tests, the exact `scripts/gate.sh` passed at baseline `92673ea`.
Its last line was:

```text
1089 passed, 184 skipped, 1 warning in 41.30s
```

After adding the tests:

```text
$ .venv/bin/python scripts/check_test_uniqueness.py --worker OPT-B -v
kernel test map: 72 option rows, 15 covered, 57 pending, 0 gap; 15 numerics test functions; 0 errors
```

Exit 0. These are the checker's whole-repository counts. The thirteen proposed
OPT-B gaps remain pending in the shared map until the lead updates it.

```text
$ .venv/bin/python -m pytest -q -m numerics -p no:cacheprovider -rs tests/server/kernels/numerics/test_moe_dsv4.py tests/server/kernels/numerics/test_moe_glm53.py tests/server/kernels/numerics/test_moe_k3.py
4 skipped, 1 warning in 0.02s
```

Exit 0; all four cases skip because torch is absent. The two all-gap modules
collect no cases; their rows are gaps, not thirteen additional skipped tests.

```text
$ PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python -m pytest -q -m numerics -p no:cacheprovider -rs tests/server/kernels/numerics/test_moe_dsv4.py tests/server/kernels/numerics/test_moe_glm53.py tests/server/kernels/numerics/test_moe_k3.py
4 skipped, 1 warning in 1.13s
```

Exit 0; each skip names its kernel, its SM100 requirement, and the actual
`NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile)` device. No GPU numerical
kernel was launched. No mutation was run because it would only repeat that
architecture skip; first real execution and regression-sensitivity evidence
remain work for an SM100 host with the pinned DeepGEMM build.

```text
$ scripts/gate.sh
kernel test map: 72 option rows, 12 covered, 60 pending, 0 gap; 15 numerics test functions; 3 errors
```

Exit 1. The quoted line is the final gate's **actual last line**. Import and route
checks pass. The three errors each say a new DeepSeek test "exists but the row is
still pending; mark it covered". `scripts/gate.sh:29` invokes the checker without
`--worker OPT-B`, while `check_test_uniqueness.py` permits a worker's new tests only
with that option until the lead updates `docs/kernel-test-map.md`. Both the map
and gate are explicitly outside OPT-B's allowed paths. No map edit, gate bypass,
or weakened checker was used. The lead must set the three DeepSeek rows to
`covered` and the other thirteen to their proposed `gap:` reasons, or make the
worker gate support the documented worker mode.

The final gate stops before pytest, so its full pytest stage was also run
directly against the changed tree:

```text
$ .venv/bin/python -m pytest -q tests/server
1089 passed, 188 skipped, 1 warning in 39.71s
```

Exit 0. The four additional skips are exactly the new DeepSeek cases. The warning
is the existing Starlette/AnyIO deprecation. No other out-of-scope defect was
found. Acceptance is partial only because the shared gate/map needs lead action
and the available device cannot execute the SM100 kernels.
