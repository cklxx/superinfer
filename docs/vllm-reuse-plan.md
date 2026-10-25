# Ordered vLLM adoption plan

This is a future implementation plan, not work performed in this round. Candidate IDs and
immutable source links are in [the inventory](vllm-reuse.md). Use the inspected vLLM revision
`65bc698356b4b0106630788536b6af6a916308e9`; re-audit signatures before changing it.

Order is cheapest first by estimated handwritten adaptation: B01 (10–20 LOC), B02
(70–120), B03 (90–160), B04 (150–250). B04 also depends on B02. GPU build closure and
the missing concrete family runtimes are additional work, not hidden inside these estimates.
B02/B03 are comparable in cost; their precise total cost is unresolved until their compiled
dependencies are built. There is no justified take-as-is adoption step.

Before implementing, assign ownership for the relevant `superinfer/` code and tests. Keep
`deepinfer/`, frozen engine/PD seams and `vendor/` pins unchanged. Put GPU-backed code behind
worker runtime construction so ordinary `superinfer` imports remain torch-free. Do not install
a vLLM engine merely to import a helper. Extract the named source with its dependency closure,
or call the existing public dependency API where the inventory says so. Preserve every source
header and use the inventory's row-specific change note.

The baseline `scripts/gate.sh` is currently red on five existing toxicity source-anchor tests;
the [report](reports/vllm-reuse.md) records the run before any edits. Its owner must repair that
baseline before any future adoption is accepted. Do not mask failures or remove tests. Every
acceptance command below starts with that gate; a baseline failure stops adoption acceptance.

The `test_vllm_*` files named below are **required future tests**, intentionally not created in
this documentation round. Existing selector/shape tests alone do not exercise a copied helper.
Commands referencing these future files are not reported as executed now. All CPU tests must
run offline; GPU tests must carry `@pytest.mark.gpu` and skip without a working target device.
For GPU acceptance, the preflight and JUnit check below require SM90, nonzero executed tests,
and zero skips/errors/failures in the dedicated suite. Passing selectors or skipping kernels
cannot satisfy that gate. Create `.cache/vreuse` before writing JUnit artifacts.

## 1. B01 — cache HF tokenizer metadata

Extract `get_cached_tokenizer` only. In `superinfer/models/tokenizer.py:74`, wrap the final
loaded tokenizer before constructing `_HFTokenizer`, after special-token and vocabulary
fixups. Keep the current EOS merge, tokenizer versions, remote-code setting and all template
arguments. The cached object must not receive subsequent vocabulary mutations.

Add `tests/server/text/test_vllm_tokenizer_cache.py` covering all three offline fixtures:
vocab/length/special IDs, EOS aggregation, UTF-8 bytes split across tokens, unchanged
encode/decode/template IDs, and pickle round-trip. Keep all chat goldens unchanged. Measure
metadata-access cost before describing any serving speedup; our wrapper already caches some
of this information. If the helper provides no useful benefit, stop without enabling it.

Acceptance (CPU; the first named suite must collect and pass its new tests):

```sh
scripts/gate.sh && .venv/bin/pytest -q \
  tests/server/text/test_vllm_tokenizer_cache.py \
  tests/server/text tests/server/models/test_import_boundary.py
```

## 2. B02 — prepare Kimi MXFP4 weights for Marlin

Implement a worker-owned tensor preparation helper under `superinfer/models/ports/`; its
eventual loader is supplied through `worker.py:64`'s `runtime_factory`. There is no existing
Kimi GPU loader to patch. First build the required repack operator and scale-permutation
closure without moving vendor pins. Record exact dependency/build versions and copied source
files, preserving Marlin's original author/modified-by notice. An unavailable build is a
failed prerequisite, not permission to switch to a different quantization format.

Map the two checkpoint expert matrices and group-32 E8M0 scales exactly as B02 specifies.
Select W4A16 BF16 explicitly and retain the packed checkpoint source. The helper returns
owned tensors; it must not overwrite checkpoint files or expose a supported family flag.
Add `tests/server/models/test_vllm_marlin_repack.py` with host contract tests plus GPU tests
that decode repacked weights back to an independent E2M1/E8M0 reference. Cover signed values,
scale extremes, gate/up order, several experts/shards, repeat loads and absent bias. This
accepts repack correctness only; B04 is needed for a working expert computation.

Acceptance (CPU contract followed by H200 tensor validation):

```sh
scripts/gate.sh && .venv/bin/pytest -q -m 'not gpu' \
  tests/server/models/test_vllm_marlin_repack.py \
  tests/server/models/test_kimi_k3.py tests/server/models/test_h200_profiles.py
```

```sh
scripts/gate.sh && \
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.get_device_capability() == (9, 0)' && \
.venv/bin/pytest -q -m gpu tests/server/models/test_vllm_marlin_repack.py \
  --junitxml=.cache/vreuse/marlin-repack.xml && \
.venv/bin/python - .cache/vreuse/marlin-repack.xml <<'PY'
import sys, xml.etree.ElementTree as ET
cases = ET.parse(sys.argv[1]).findall('.//testcase')
assert cases and all(c.find('skipped') is None and c.find('failure') is None
                     and c.find('error') is None for c in cases)
PY
```

## 3. B03 — adapt the FlashInfer block-FP8 MoE call for GLM

Extract the block-scale call mapping, retaining local route ownership. Use FlashInfer's
public CUTLASS entry with unexpanded BF16 inputs, FP8 weights, explicit 128-block scales and
router weights applied once. Do not reuse the incompatible whole CUTLASS frontend (D10).
Build/probe the exact FlashInfer/CUDA dependency and record its version; source inspection
alone does not establish that the local installation supports the call.

The future concrete `PortRuntime.moe` binding receives the call at `runtime.py:48`; loading
parameters, generating routes and owning collectives are prerequisites outside the shim.
Use injected tiny tensors for standalone validation until that runtime exists. Keep the
family unavailable for serving until its full runtime is verified.

Add `tests/server/models/test_vllm_flashinfer_moe.py` with CPU mapping/refusal tests and GPU
comparisons to an independent dequantized expert reference. Exercise block boundaries,
nonuniform router weights, empty experts, GLM SwiGLU/clamping, reordered batches, graph
replay and wrong scale/layout rejection. Establish TP=EP=1 first. Before enabling the EP
profile, the same suite must include real multi-rank cases for shard offsets, dispatch,
weighting and final collective ownership; missing ranks must skip, causing acceptance below
to fail. Tests may spawn ranks themselves on the configured H200 host(s).

Acceptance:

```sh
scripts/gate.sh && .venv/bin/pytest -q -m 'not gpu' \
  tests/server/models/test_vllm_flashinfer_moe.py \
  tests/server/models/test_glm53.py tests/server/models/test_h200_profiles.py
```

```sh
scripts/gate.sh && \
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.get_device_capability() == (9, 0)' && \
.venv/bin/pytest -q -m gpu tests/server/models/test_vllm_flashinfer_moe.py \
  --junitxml=.cache/vreuse/flashinfer-moe.xml && \
.venv/bin/python - .cache/vreuse/flashinfer-moe.xml <<'PY'
import sys, xml.etree.ElementTree as ET
cases = ET.parse(sys.argv[1]).findall('.//testcase')
assert cases and all(c.find('skipped') is None and c.find('failure') is None
                     and c.find('error') is None for c in cases)
PY
```

## 4. B04 — bind Marlin expert computation to the Kimi runtime

Requires accepted B02 and the Marlin GEMM, alignment, SiTU and reduction build closure.
Implement the bounded tensor shim at the `PortRuntime.moe` boundary. Keep both SiTU
coefficients, top-16 routing, global/local expert IDs and workspaces explicit. Latent
projections, shared experts, normalization and collectives remain the runtime's responsibility;
the Marlin call alone is not a Kimi model port. Never use the top-k=1 input-weight shortcut.

Add `tests/server/models/test_vllm_marlin_moe.py` with host mapping tests and H200 tests against
an independent dequantized BF16 expert reference. Include nontrivial MXFP4 weights/scales,
SiTU coefficients, empty experts, top-16 weights, shard maps, latent/shared components around
the call, graph replay and repeated/permuted/mixed batches. Check both toleranced numerics
against the oracle and exact invariance where the local contract requires it; failures must
disable the candidate, not relax the existing property. Record workspace size and compile
versions. Only after complete family loader/cache/logit/sampling validation may the separate
family support flag change; that larger port is outside these four extraction steps.

Acceptance:

```sh
scripts/gate.sh && .venv/bin/pytest -q -m 'not gpu' \
  tests/server/models/test_vllm_marlin_moe.py \
  tests/server/models/test_kimi_k3.py tests/server/models/test_worker.py
```

```sh
scripts/gate.sh && \
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.get_device_capability() == (9, 0)' && \
.venv/bin/pytest -q -m gpu tests/server/models/test_vllm_marlin_moe.py \
  --junitxml=.cache/vreuse/marlin-moe.xml && \
.venv/bin/python - .cache/vreuse/marlin-moe.xml <<'PY'
import sys, xml.etree.ElementTree as ET
cases = ET.parse(sys.argv[1]).findall('.//testcase')
assert cases and all(c.find('skipped') is None and c.find('failure') is None
                     and c.find('error') is None for c in cases)
PY
```

## Rejected and deferred work

D01–D16 have no adoption step. Keep local strict config/registry/weight coverage, templates,
attention/cache ABI, sampling and xgrammar state, grouped-GEMM stage boundaries, scheduler,
prefix ownership and PD room protocol. Their preservation tests are identified in the
inventory; GPU tests were not run in this documentation round. A different leaf extraction
or cache/transport redesign requires a new scoped proposal and contract proof, rather than
silently extending this plan. No decision here authorizes Mooncake/NIXL or vendor pin changes.
