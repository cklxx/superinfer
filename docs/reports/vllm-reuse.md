# VREUSE report

Completed the documentation scope of `docs/brief-vllm-reuse.md`: a source-pinned inventory,
an ordered adoption plan with future acceptance commands, and this report. No adoption
step was implemented. The shared CPU gate has a pre-existing failure, detailed below;
this is not a clean-gate acceptance claim.

The inventory reads `vllm-project/vllm@65bc698356b4b0106630788536b6af6a916308e9` against
local base `9891ea0f51b32f1dc5e6c93ff78a0b6e55ddb220`. Full upstream paths, local line anchors,
signature differences, LOC estimates, dependencies and attribution text are in
[vllm-reuse.md](../vllm-reuse.md). DeepInfer's independent lineage and the established
adjacent-kernel provenance are unchanged.

| Verdict | Count | IDs |
|---|---:|---|
| Take as-is | 0 | No inspected whole file meets the pure-kernel/drop-in definition |
| Take with an adapter | 4 | B01–B04 |
| Do not take | 16 | D01–D16 |
| Total | 20 | Every required area is covered |

## Best value for effort

1. **B01, tokenizer metadata cache:** 10–20 integration LOC plus 61 copied lines. It can
   be isolated behind our current HF wrapper and checked with offline fixtures. Expected
   benefit is metadata access only; our wrapper already caches some values and no speedup
   was measured. Keep all model-specific templates and EOS/byte behavior.
2. **B02, Marlin MXFP4 weight preparation:** 70–120 handwritten shim LOC. It preserves
   Kimi's group-32 E2M1/E8M0 format and enables the later Marlin expert call without an
   invented native-FP4 H200 path. Value is as a prerequisite; it is not independently a
   working Kimi runtime. Repack/scale kernels, build work and GPU tests are additional.
3. **B03, FlashInfer CUTLASS block-FP8 call mapping:** 90–160 handwritten shim LOC. It
   targets GLM's actual 128-block scales through a public dependency entry, without the
   incompatible whole MoE frontend. The concrete family runtime, build and multi-rank
   ownership proof are still required; selector tests cannot establish execution.

B04, Marlin expert computation, follows B02 at 150–250 shim LOC plus its compiled closure.
These are engineering estimates, not measured implementation costs or performance results.
The [plan](../vllm-reuse-plan.md) explicitly names missing prerequisites, future test files
and non-skipping H200 acceptance gates. No change here enables an unavailable model.

## One silent break in an already tested property

**Sampling cutoff ties.** For 1,024 zero logits with `top_k=768, top_p=1`, vLLM's native
`apply_top_k_top_p_pytorch` removes only values strictly below the kth value and therefore
keeps all 1,024. Our `_check_signed_zero` requires at most 768 kept entries and a contiguous
token-ID prefix (`deepinfer/model_executor/layers/tilelang_ops/fused_sample.py:653`,
`:674`, `:680`; included by `test_fused_sample` at `:738`). Copying that filter silently
changes a contract we already test. This counterexample follows directly from the source;
the device test was not executed here. Upstream's deterministic modes do not remove this
particular compatibility mismatch. Position-keyed RNG/replay is a separate preservation rule.

## Validation actually performed

Created this worktree's Python 3.12.13 `.venv` from `requirements-server.txt`; no requirements
or tracked environment files changed. Ran the required shared gate **before editing any
tracked file**:

```sh
scripts/gate.sh
```

Exit code: **1**. Output tail:

```text
FAILED tests/server/bench/test_toxicity.py::test_every_call_site_resolves_to_its_anchor
FAILED tests/server/bench/test_toxicity.py::test_calls_and_launches_per_step
FAILED tests/server/bench/test_toxicity.py::test_dense_torch_indexer_scales_with_max_model_len_not_context
FAILED tests/server/bench/test_toxicity.py::test_routed_expert_bytes_follow_the_touched_experts
FAILED tests/server/bench/test_toxicity.py::test_static_cli_writes_the_artifact
5 failed, 1070 passed, 142 skipped, 1 warning in 40.33s
```

All five fail in existing `bench/tox/model.py:239` source-anchor resolution, including:

```text
LookupError: deepinfer/model_executor/models/v4_modules/index_attn.py: anchor 'return deep_gemm.fp8_fp4_paged_mqa_logits(' matches 0 lines
```

The import check loaded 54 modules and the route check listed 8 routes before pytest. The warning is Starlette's deprecated
AnyIO `BlockingPortal` alias. These are observed baseline failures, not documentation-induced
regressions. The docs-only brief does not authorize repairing benchmark/runtime code; the
benchmark owner must restore the shared gate. No test was removed, skipped or altered to
make this report green. Local captured log: `.cache/vreuse/gate.log` (ignored, not committed).

Tests added: **0**; test collection remains **1,217 cases** before/after (1,070 passed +
142 skipped + 5 failed in the observed baseline; no test source changed). No repeated full
run is claimed. No CUDA/H200, RDMA, numerical-kernel or full-model validation was performed.

Documentation acceptance commands (the audit script is a local ignored research artifact):

```sh
.venv/bin/python .cache/vreuse/audit_docs.py && git diff --cached --check
```

Exit code: **0**. Audit output:

```text
PASS: 20 candidates (0 as-is / 4 adapters / 16 rejections), 32 pinned upstream links, 64 local line references, 7 shell blocks, exactly 3 documentation files
```

`git diff --cached --check` produced no errors. The audit checks all upstream path/line targets
against the downloaded immutable source, local path/line targets against this tree, exact
row IDs/counts, required coverage, planned acceptance shell syntax and the three-file scope.
It validates documentation consistency, not the proposed adapters' numerical correctness.

## Scope and remaining constraints

| File changed | Added lines |
|---|---:|
| `docs/vllm-reuse.md` | 140 |
| `docs/vllm-reuse-plan.md` | 179 |
| `docs/reports/vllm-reuse.md` | 124 |

All are new documentation files. No runtime, test, vendor pin or frozen seam changed.
No `docs/CHANGE-REQUESTS.md` entry is needed; no seam change is proposed for this round.
No test caught a new skeleton defect; the existing benchmark source-anchor defect was
exposed by the baseline gate.

Waiting on: nothing blocks the inventory itself. Future acceptance needs the benchmark
owner's baseline repair, concrete GLM/Kimi runtime loaders, compiled dependency closure and
H200 validation. C-1/C-2 still block native prefix retention/PD; D-1 remains loopback only,
D-2 forbids DeepInfer edits, and D-14 freezes vendor pins. The common brief defers D-3,
D-6, D-12, D-15 and D-16; this audit does not resolve them or infer deployment support from
upstream features. Changes are committed on the worker branch only; no push or merge.
