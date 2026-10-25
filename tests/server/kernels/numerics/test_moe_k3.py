"""Kimi-K3 MoE numerics gaps; no executable adapter exists for these registry rows.

``superinfer.models.ports.kimi_k3`` builds a topology plan. ``HybridPort`` delegates
MoE to a supplied ``PortRuntime``, and ``ports.worker`` explicitly leaves that
runtime factory unimplemented. The kernel names below occur in registry/probe
metadata, not in an engine adapter that a numerical test can load:

* ``moe.marlin_mxfp4 / marlin_mxfp4_w4a16`` requires vLLM's Marlin MoE adapter
  and ``torch.ops._moe_C.marlin_gemm_moe``; neither is available here.
* ``kimi_k3.latent_moe / latent_moe_allreduce_overlap`` requires the absent
  ``vllm.models.kimi_k3.nvidia.latent_moe_runner``.
* ``moe.grouped_topk_sigmoid_k3 / grouped_topk_sigmoid`` requires vLLM's
  ``torch.ops._C.grouped_topk``; there is no K3 engine call site or local source.
* ``moe.ep_dispatch_k3 / moonep_dispatch_combine`` requires the absent MoonEP
  package and a K3 dispatch/combine adapter.
* ``moe.ep_dispatch_k3 / deepep_dispatch_combine`` requires the absent DeepEP
  package and a K3 dispatch/combine adapter; ``vendor/DeepEP`` is uninitialized.

These are proposed map gaps in ``docs/reports/opt-tests-B.md``. Do not replace
them with always-skipping tests, a torch reference masquerading as a candidate,
or the different DeepSeek routing kernel. Add the mapped numerical tests when
the actual K3 adapters become available.
"""

import pytest

pytestmark = pytest.mark.numerics
