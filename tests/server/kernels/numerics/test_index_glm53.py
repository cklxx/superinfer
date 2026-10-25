"""GLM-5.3 indexer rows currently have no engine adapter to exercise.

The five OPT-C rows in ``docs/kernel-test-map.md`` are proposed gaps in
``docs/reports/opt-tests-C.md``; there are deliberately no skip-only test functions.
``deepinfer/kernels.toml`` describes external implementations rather than calls:

* ``fp8_paged_mqa_logits``: DeepGEMM, through vLLM's
  ``model_executor/kernels/attention/dsa/sparse_mqa_logits.py``.
* ``triton_sparse_indexer``: vLLM's ``model_executor/layers/sparse_attn_indexer.py``.
* ``indexer_topk``: vLLM's ``model_executor/layers/indexer_topk.py``.
* ``flashinfer_topk``: FlashInfer's ``topk.py``.
* ``kpool_compress``: vLLM's ``models/glm5next/nvidia/ops/kpool_compress.py``.

None has a GLM implementation or call site in ``deepinfer`` or ``superinfer``;
``superinfer/models/ports/runtime.py`` delegates sparse MLA to a runtime protocol.
DeepGEMM, vLLM and FlashInfer are absent from both prescribed environments, and
the vendor submodules are empty. The standalone reduced kpool implementation in
``bench/small/kpool_compress.py`` is not called by the engine, so testing it would
not cover this row. The existing DeepSeek indexer adapters likewise do not cover
the GLM options. Add numerical tests here when the GLM adapters are integrated.
"""

import pytest

pytestmark = pytest.mark.numerics
