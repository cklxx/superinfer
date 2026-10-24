# SM90 compatibility report

Implemented the brief's precision profile, architecture selectors and DSA indexer
work, in that order, under D-19. The implementation and CPU tests are committed
as `cfc87ed`. H200 execution, compilation, capacity, capture and model quality
remain unverified. No performance measurements or performance claims are made.

## Precision and checkpoint contract

`deepinfer/platform.py:21` defines the immutable shared profile;
`deepinfer/platform.py:97` resolves it from platform and checkpoint. HF config
publishes the same object to the platform and model config before allocation.
The visible CUDA device chooses the architecture; CPU-only metadata defaults to
the existing SM100 profile. Tests select explicit profiles or mock capability.

On SM90, FP4 E2M1 experts are decoded at load time to FP32, then requantized to
FP8 by default. `DEEPINFER_SM90_EXPERT_DTYPE=bf16` selects BF16 expert weights and
activations; shared MoE projections also use BF16 through the existing MLP flag.
Attention projections remain FP8. Dense checkpoint scales with shape blocks
`[32,32]` or `[128,128]`, encoded as UE8M0 or FP32, are decoded and converted to
FP8 with FP32 power-of-two scales and block shape `[128,128]`. Expert source
scales remain per-row UE8M0 with block shape `[1,32]`, independent of dense scales.
Conversion fills the existing transposed expert containers and preserves replica
ordering. It never invokes FP4 compute on Hopper.

GEMM SF dtype is separate from UE8M0 cache packing. Main/SWA cache records keep
shape `[blocks,page,1,528]`; SM90 compressed KV also uses FP8. Index-cache records
change from `[blocks,page,1,68]` to `[blocks,page,1,132]`, containing FP8 values and
per-token FP32 scales in block-wide sections. Allocation, writes and reads select
the same descriptor. FP8 index-Q scales are folded into FP32 head weights, so
DeepGEMM receives `q_sf=None` on its non-MX path.

The native superinfer JSON deployment profile can remain `precision=checkpoint`;
the environment flag above selects the native conversion. This work does not
change the server deployment schema or its existing alternative-precision check.

## Resolution table

Kernel choices below are source decisions pinned by CPU tests, not observed H200
launches. Mega-MoE additionally retains the existing NVLink-domain condition;
fused attention and mega-mHC retain their existing shape conditions.

| Platform × checkpoint / flag | Runtime precision | Selected kernels |
|---|---|---|
| SM100 × existing FP4 experts, FP8 dense, UE8M0 `[32,32]` | Existing FP4 experts, FP8 activations, packed UE8M0 SFs; existing FP4 indexer | `fp8_fp4_mega_moe`, `bf16_mega_gate`, `mega_mhc`, eligible `fused_norm_rope_attn_rope_cast`; existing native dense/paged/sparse indexer calls |
| SM90 × same checkpoint, default | Converted FP8 experts and dense weights; FP32 SFs with `[128,128]` weight blocks; FP8 non-MX indexer | DeepEP plus `m_grouped_fp8_fp4_gemm_nt_contiguous` with FP8 operands and PSUM layout; `fp8_fp4_gemm_nt`; `bf16_gemm_nt+moe_topk_gate`; `tile_kernels.mhc`; `torch_sparse_attention` |
| SM90 × FP4 experts, FP8 dense with UE8M0 or FP32 `[128,128]` | Same converted SM90 layout | Same SM90 kernels; source scale granularity does not select SM100 compute |
| SM90 × accepted checkpoint, `DEEPINFER_SM90_EXPERT_DTYPE=bf16` | BF16 experts/MLP activations/shared projections; FP8 attention projections and indexer | `m_grouped_bf16_gemm_nt_contiguous` with PSUM layout; same portable attention, gate and mHC choices |
| Ascend × existing checkpoint | Existing dtype and scale behavior | Existing non-fused attention, gate and mHC; existing FP4 mega-MoE eligibility retained |
| SM90 × Engram checkpoint, unsupported index dimensions, unaligned dimensions or unsupported quantization metadata | Refused before model allocation | Actionable export/layout/SM100 guidance; no silent dtype or sparse-layout substitution |

For SM90 index scoring, dense prefill selects `fp8_fp4_mqa_logits` in non-MX mode.
Dense decode with page shape `[64]` selects `fp8_fp4_paged_mqa_logits`, omitting
the unsupported SM100 varlen hint. Other page layouts and candidate sparse
prefill/decode select `torch_candidate_mqa_logits`. Its compact column order,
unaligned gathered-key offsets, partial blocks, negative sentinels and physical
page restoration retain the existing top-k contract. Shared prefill index-K
consumers reuse the source's loaded cache object.

Portable attention uses PyTorch gathers, FP32 score/softmax math and BF16 output.
It consumes the existing V4.1 FP8 record format and supports sinks, sparse lengths
and extra SWA/CA cache inputs. It does not import FlashMLA on SM90. The absorbed
output projection decodes its converted scales once and uses BF16 `torch.einsum`.
SM100 still imports its original FlashMLA schedule class and native calls.

## CPU evidence and SM100 defaults

Before this work: **562 passed, 3 skipped** in the server gate. After this work:
**656 passed, 3 skipped**, including **94 SM90 tests**. The dedicated SM90 command
also reports **94 passed**, with no skipped tensor tests in this environment.
The worktree venv uses the server requirements plus CPU PyTorch and NumPy;
no CUDA torch or GPU was used. Source definitions that import CUDA-only packages
are executed with explicit dependency doubles; native calls are inspected using
spies. These prove Python decisions and tensor semantics, not device kernels.

| Tests | Proof / unchanged default |
|---|---|
| `test_profile.py` | Platform/checkpoint resolution, precise kernel names, source scale inventory, actionable refusal, shared profile identity; SM100 retains FP4 experts, FP4 compressed cache and existing FP8 flags |
| `test_weights.py` | Real safetensors shards, E2M1 nibble/sign decoding, scale validation and conversion, expert replica order; SM100 ordinary FP8 and packed FP4 expert loads remain byte-exact; default dtype mismatch rejection retained |
| `test_selectors.py` | Executes production selector expressions for SM100/SM90/Ascend; pins mega-MoE, mega-gate, mega-mHC, fused attention and FP8-einsum output decisions; dense/grouped recipes and PSUM preservation; index allocation/metadata consistency; unchanged host-view guard and profile-aware logging |
| `test_indexer.py` | Constructor and Q casting select the same cache profile; non-MX weights/scales; fixed FP8 logits and selected indices against BF16 fixture math, including unaligned offsets and candidate layouts; paged block-wide sections and shared-cache reuse; SM100 native operands and metadata hint remain unchanged |
| `test_attention.py` | Fixed sparse prefill/decode outputs, sink handling, invalid entries and lengths, extra cache, padded page strides; SM100 still calls original native functions with the original schedule object; both metadata modules import that same selected schedule type |

The baseline selector defect is pinned explicitly: the former bare `is_gpu`
mega-gate choice treated Hopper as eligible for an SM100-only kernel. The new
selector test expects `bf16_gemm_nt+moe_topk_gate` on SM90 and `bf16_mega_gate` on
SM100. Mega-mHC and attention fusion have equivalent architecture assertions.

The first combined gate exposed a test isolation issue: collecting the new tensor
tests imported heavy modules before the existing adapter import test ran. Heavy
test imports now occur inside fixtures; the existing isolation test is unchanged.

## Acceptance

The shell inherited `PYTHON` pointing at the main checkout's venv. It was set to
this worktree's interpreter before running the exact requested command:

```sh
export PYTHON="$PWD/.venv/bin/python"
scripts/gate.sh && .venv/bin/pytest -q tests/server/sm90 && ! grep -rn "PLATFORM.is_gpu" deepinfer/model_executor/models/v4_modules/
```

Real exit code: **0**. Result tail, with elapsed-time fields omitted:

```text
656 passed, 3 skipped, 1 warning
94 passed, 1 warning
```

The final grep emitted no matches. The warning is the existing Starlette/AnyIO
deprecation. Changed production Python files pass Ruff, and `git diff --check`
passes. No `csrc/`, `vendor/`, dependency pin or frozen API file changed.

## Changed files and ownership

The initial D-19 allowlist edits are `platform.py`, HF `config.py`, `loading.py`,
`weights.py`, layer `linear.py`, and V4 `mlp.py`, `index_attn.py`, `attn.py`.
Each is covered by the tests mapped above. Before touching additional paths,
`docs/CHANGE-REQUESTS.md` recorded mHC/Engram selectors, index cache allocation and
metadata, the portable attention backend and its metadata import boundary, and
conditional precision logging. These extensions keep SM100 behavior behind the
same default profile. No frozen seam was changed and no further approval was
requested.

Line deltas are against the starting checkout, including tests and this report:

| File | Added / removed lines |
|---|---|
| `deepinfer/hugging_face/config.py` | +7 / -15 |
| `deepinfer/hugging_face/loading.py` | +7 / -1 |
| `deepinfer/hugging_face/weights.py` | +109 / -2 |
| `deepinfer/model_executor/input_metadata/dflash.py` | +1 / -1 |
| `deepinfer/model_executor/input_metadata/input_metadata.py` | +1 / -1 |
| `deepinfer/model_executor/layers/attention_backend.py` | +125 / -2 |
| `deepinfer/model_executor/layers/linear.py` | +11 / -5 |
| `deepinfer/model_executor/model_metadata_utils.py` | +2 / -2 |
| `deepinfer/model_executor/models/deepseek.py` | +5 / -2 |
| `deepinfer/model_executor/models/v4_modules/attn.py` | +23 / -4 |
| `deepinfer/model_executor/models/v4_modules/engram.py` | +1 / -1 |
| `deepinfer/model_executor/models/v4_modules/hc.py` | +3 / -1 |
| `deepinfer/model_executor/models/v4_modules/index_attn.py` | +124 / -12 |
| `deepinfer/model_executor/models/v4_modules/mlp.py` | +9 / -6 |
| `deepinfer/platform.py` | +147 / -1 |
| `deepinfer/worker/cache_engine.py` | +2 / -2 |
| `docs/CHANGE-REQUESTS.md` | +18 / -0 |
| `tests/server/sm90/__init__.py` | +0 / -0 |
| `tests/server/sm90/_support.py` | +41 / -0 |
| `tests/server/sm90/fixtures/checkpoint.json` | +21 / -0 |
| `tests/server/sm90/test_attention.py` | +151 / -0 |
| `tests/server/sm90/test_indexer.py` | +298 / -0 |
| `tests/server/sm90/test_profile.py` | +133 / -0 |
| `tests/server/sm90/test_selectors.py` | +242 / -0 |
| `tests/server/sm90/test_weights.py` | +172 / -0 |
| `docs/reports/group-SM90.md` | +186 / -0 |

## Still needs H200

The comparison cells below quote the required review entries at
`docs/reviews/sm90-gaps.md:89`, `docs/reviews/sm90-gaps.md:90` and
`docs/reviews/sm90-gaps.md:91`. They are proposed checks; none was executed here.
The review's allocation budgets are not measurements and are not reproduced.

**M1 — comparison quoted from `docs/reviews/sm90-gaps.md`**

> On one GPU, extract real dense/expert N,K and weights; sweep M={1,8,32,128,512}. Compare FP32/128 converted FP8 against BF16 reference; then automatic BF16 dispatch vs deterministic SM90 DeepGEMM. Record numerical max/RMS error, GEMM+cast+SF-transform time, kernel names, whether a two-CTA multicast launch is selected, and HBM read bytes using a short Nsight Compute sample. Keep deterministic policy for correctness reasons if required, not merely for a favorable kernel name ([DG-API]; `deepinfer/model_executor/layers/linear.py:150`).

**M2 — comparison quoted from `docs/reviews/sm90-gaps.md`**

> After a compatible backend exists, use actual head/dim/sink values; B={1,32,128}, query count={1,2,6}, context={8K,128K}, top-k from config. Compare BF16 reference with chosen FP8 layout, paged writes/reads, extra SWA/CA cache and sparse prefill. Report output errors and end-to-end attention-chain latency including quantize/norm/RoPE/cast. Inspect cluster size; an h64 launch cannot be credited with DSM crossover. Compare h128 crossover enabled/disabled only with a controlled library variant; head padding alone is not a valid quality-equivalent benchmark ([MLA-DSM]; `deepinfer/model_executor/layers/attention_backend.py:125`; `deepinfer/model_executor/models/v4_modules/attn.py:640`).

**M3 — comparison quoted from `docs/reviews/sm90-gaps.md`**

> For fixed real checkpoint Q/K, compare FP8 non-MX and BF16 reference indexer logits, top-k set overlap and downstream attention outputs at context={8K,128K}, B={1,32}, including candidate/shared-cache cases. Measure score+top-k+cast/cache-write time. Then run a fixed 8K-token validation corpus on the integrated converted model and compare NLL/token changes against the checkpoint reference; publish the delta, not an invented quality threshold (`deepinfer/model_executor/models/v4_modules/index_attn.py:299`; `deepinfer/model_executor/models/v4_modules/index_attn.py:434`; [DG-SF] §6.1).

Before those checks, build the unchanged dependency pins for the target, validate
the TileLang cache writes/loads and FP8 casts, exercise actual dense/grouped GEMM
operands, and test graph capture/replay with native and portable index paths.
Measure converted-model capacity and compare checkpoint quality; fixed CPU
fixtures establish neither full-model top-k agreement nor downstream quality.
The portable PyTorch fallback is a compatibility implementation without a
performance certification. The current Engram refusal is deliberate and remains
until its embedding-scale/projection path is adapted and tested.

Owner decisions D-3, D-6, D-12, D-15 and D-16 remain deferred to the H200 round as
specified by the common brief. D-14 pins are unchanged. No missing owner decision
blocked the CPU compatibility work.
