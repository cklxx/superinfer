"""GLM-5.3 small-operator gaps; evidence is in docs/reports/opt-tests-D.md.

The mapped causal_conv1d, fused_rms_norm_gated, scaled_mm_blockwise_sm90_fp8,
deepgemm_fp8_gemm_nt and per_token_group_quant options have no GLM engine
adapter in this tree. Their external implementations are unavailable locally.
No test functions are defined: tests which can only skip would pin no behavior.
"""

import pytest

pytestmark = pytest.mark.numerics

TOLERANCES = {}
