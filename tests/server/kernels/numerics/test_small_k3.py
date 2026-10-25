"""Kimi-K3 small-operator rows currently have no executable engine adapter.

The following catalog options remain gaps, documented in docs/reports/opt-tests-D.md:

* kimi_k3.mla_kv_insert / fused_kimi_k3_mla_kv_insert
* causal_conv1d_k3 / causal_conv1d
* causal_conv1d_k3 / fla_causal_conv1d
* act.situ_and_mul / situ_and_mul
* fla.fused_rms_norm_gated_k3 / fused_rms_norm_gated
* kimi_k3.low_latency_proj / kimi_k3_projections_sm90
* kimi_k3.low_latency_proj / torch_mm

The port supplies topology and runtime protocols only. Its vLLM, causal_conv1d,
and FLA implementations are absent from the tree and the existing CUDA venv.
Although torch.mm exists, there is no Kimi projection adapter to exercise.
No always-skipping tests or substitute implementations are added for these rows.
"""

import pytest

pytestmark = pytest.mark.numerics

TOLERANCES = {}
