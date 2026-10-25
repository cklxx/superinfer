"""GLM-5.3 MoE options currently have no executable engine adapters to test.

All eight OPT-B rows in this file are proposed gaps in docs/reports/opt-tests-B.md:

* moe.triton_cutlass_fp8: triton_cutlass_moe and triton_fused_moe;
* moe.flashinfer_cutlass_fp8: flashinfer_cutlass_moe and triton_cutlass_moe;
* moe.grouped_topk_sigmoid: grouped_topk_sigmoid and fused_topk_bias_router;
* moe.ep_dispatch: deepep_dispatch_combine and tp_no_dp_ep.

deepinfer/kernels.toml declares these options and cites external vLLM/DeepEP
implementations, but deepinfer/ and superinfer/ contain no adapters for them.
superinfer.models.ports.runtime.PortRuntime.moe is only a protocol method;
HybridPort forwards to a runtime supplied by the worker. Neither the shared
venv nor the prescribed CUDA venv provides vLLM, FlashInfer or DeepEP, the CUDA
venv has no torch.ops._C.grouped_topk, and vendor/DeepEP has no source files.
Installing Triton alone does not provide vLLM's MoE or router implementations.

No permanently skipped test or numerical substitute is added: the brief forbids
hollow tests. Add the mapped functions here when concrete adapters are available.
"""

import pytest

pytestmark = pytest.mark.numerics
