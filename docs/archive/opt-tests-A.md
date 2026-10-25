# OPT-A: attention numerics

Branch: `opt-tests-a`. Briefs: `docs/brief-opt-tests-A.md` and
`docs/brief-opt-tests-common.md`. Three covered rows, 12 parametrized cases,
11 proposed gaps. Only the four owned paths were changed.

The tests are present and the worker uniqueness check passes. The shared-venv
server suite passes. **The unmodified gate is blocked by its pending-map check**:
it does not pass `--worker OPT-A`, while the brief forbids this worker from
updating the map. The lead must mark the three implemented rows covered and the
other eleven rows as gaps. No map, gate, production, legacy-test, vendor or venv
files were edited. Nothing was installed or downloaded.

## Rows

“Covered” means a numerics test exists, not that the device kernel has passed.
All real device cases skipped on the RTX 4070 Ti SUPER, SM89 (pinned SM90 profile).
M1–M3 below are supplementary **CPU adapter-only** mutation evidence with API
doubles; they do not certify FlashMLA or FlashInfer device arithmetic.

| family/role/kernel | status | device observation or gap reason | fails-on-old-code evidence |
|---|---|---|---|
| deepseek_v4_1/attention/fused_norm_rope_attn_rope_cast | covered | 4 skipped: current fused FlashMLA targets SM100; device SM89 | M3: disabling Q norm fails both norm cases; zeroing positions fails all 4; actual GPU sensitivity unverified |
| deepseek_v4_1/attention/flash_mla | covered | 4 skipped: pinned FlashMLA targets SM100; device SM89 | M1: halving forwarded scale fails all 4; actual GPU sensitivity unverified |
| deepseek_v4_1/attention/flashinfer_mla_sparse_sm90 | covered | 4 skipped: FA3 MLA targets SM90; device SM89 | M2: halving scale fails all 4; dropping sink scaling fails both sink cases; actual GPU sensitivity unverified |
| glm_5_3/flash_kda.prefill/flashkda_prefill | gap: no engine KDA prefill adapter or in-tree implementation | External FlashKDA registration absent; `torch.ops._flashkda_C.fwd` unavailable | Not applicable: no covered adapter to mutate |
| glm_5_3/flash_kda.prefill/chunk_kda_with_fused_gate | gap: no engine KDA prefill adapter or in-tree implementation | Only an upstream vLLM Triton fallback reference; vLLM absent | Not applicable: no covered adapter to mutate |
| glm_5_3/kda.decode/fused_kda_decode | gap: no engine KDA decode adapter or in-tree implementation | vLLM absent; `torch.ops._C.fused_kda_decode` unavailable | Not applicable: no covered adapter to mutate |
| glm_5_3/kda.decode/fused_recurrent_kda | gap: no engine KDA decode adapter or in-tree implementation | Only an upstream fallback reference; vLLM/FLA absent | Not applicable: no covered adapter to mutate |
| glm_5_3/flashinfer.mla_sparse_sm90/flashinfer_mla_sparse_sm90 | gap: no GLM sparse MLA adapter | PortRuntime hook only; upstream vLLM backend and FlashInfer absent; DSV4 adapter is not GLM coverage | Not applicable: no GLM adapter to mutate |
| kimi_k3/kimi_k3.attn_res/attn_res_triton | gap: no concrete AttnRes adapter or in-tree implementation | Upstream vLLM kernel/package absent | Not applicable: no covered adapter to mutate |
| kimi_k3/flash_kda.prefill_k3/flash_kda_prefill | gap: no concrete KDA prefill adapter or in-tree implementation | `flash_kda` package absent | Not applicable: no covered adapter to mutate |
| kimi_k3/flash_kda.prefill_k3/fla_chunk_kda | gap: no concrete KDA prefill adapter or in-tree implementation | FLA fallback package absent | Not applicable: no covered adapter to mutate |
| kimi_k3/kda.decode_k3/fused_kda_decode | gap: no concrete KDA decode adapter or in-tree implementation | vLLM absent; `torch.ops._C.fused_kda_decode` unavailable | Not applicable: no covered adapter to mutate |
| kimi_k3/kda.decode_k3/fla_fused_recurrent_kda | gap: no concrete KDA decode adapter or in-tree implementation | FLA fallback package absent | Not applicable: no covered adapter to mutate |
| kimi_k3/flash_mla.dense_nope_576/flashmla_dense_nope_576 | gap: no concrete dense NoPE-576 adapter | External vLLM FlashMLA path absent; `flash_mla` absent; vendor submodule empty | Not applicable: no covered adapter to mutate |

Gap evidence: `superinfer/models/ports/README.md:3-5` explicitly states that no
concrete checkpoint/kernel/cache runtime exists. `runtime.py:16-26` defines the
protocol, and `runtime.py:38-45` dispatches injected methods. GLM/K3 plan code
does not implement these kernels. `deepinfer/kernels.toml:812-832`, `869-877`
and `1022-1063` name their upstream implementations. Package discovery in the
existing venvs found no `vllm`, `flash_kda`, `flashkda`, `fla`, `flashinfer` or
`flash_mla`; neither CUDA custom operator was registered. `rg --files vendor`
returned no files. The GLM/K3 bucket modules contain the numerics marker and
an explanation, with no permanently skipping placeholder test functions.

## Test design and source contracts

Each DeepSeek row has exactly the map's function name and `kernel_role` marker.
Tests use `definitions()` to load production adapter definitions, with the real
package functions injected, and select the named option directly. The docstring
explains why direct selection is necessary when `env.kernel("attention")`
selects the existing torch fallback. Package/architecture failures use the
shared recorded `skip()` helper. There are no API doubles in the committed tests.

All cases use deterministic `env.randn` inputs and a float32 gathered-attention
reference, independent of the legacy torch attention test. Prefill and decode
cover nondefault scale, variable lengths, masked slots and sink normalization.
Decode includes separately truncated main/extra caches and noncontiguous page
storage. FlashMLA exercises head padding from 16 to 64. FlashInfer exercises
empty rows and verifies exactly zero output / negative-infinity LSE separately.
Output and finite LSE both go through `env.check` with declared tolerances.

The fused cases cover Q norm on/off, nonzero RoPE positions, inverse output
RoPE, the 16-element Q projection permutation, eight heads per output group,
and unpacking the output's per-32 E4M3/UE8M0 representation. Their reference
keeps Q RoPE and RMS normalization in float32. The actual kernel rounds Q RoPE
to bf16 before the dot and folds RMS scale into logits; that rounding is
explicitly included in the tolerance, rather than using kernel output in the
reference. Output quantization is part of this fused operator's comparison.

| quantity | bound | reason |
|---|---|---|
| FlashMLA output | 0.0078125 | bf16 output rounding and attention reduction order |
| FlashInfer output | 0.01171875 | bf16 attention output, sink-rescale cast and reduction order |
| Fused output | 0.078125 | E4M3 output rounding plus bf16 intermediate effects |
| FlashMLA / FlashInfer LSE | 0.001 | fp32 logsumexp and kernel exponential approximation |
| Fused LSE | 0.00390625 | bf16 Q-RoPE before the dot, fp32 RMS scaling and logsumexp |

These bounds remain unmeasured on the real kernels. No bound was relaxed after
a failed comparison.

API/layout verification used already-existing local source snapshots, read-only:

- `git ls-tree HEAD vendor/FlashMLA` pins
  `2e5429fc5653bab6e081f09477126f731882a6a9`, matching
  `/tmp/einsum-src/FlashMLA`. Its `flash_mla_interface.py` specifies the current
  scheduler/API and interleaved 528-byte KV records. Native sparse prefill and
  decode require SM100. Both ordinary and fused decode require page strides
  divisible by 528 (`csrc/cuda_kernels/sm100/kv_cache_utils.cuh`); the fixture
  allocates 32 spare records per page. Decode uses only `-1` padding because
  positive out-of-range ids are unsafe for native TMA loads.
- The fused permutation/group contracts come from that same revision's
  `permute_q_b_proj/kernel.cu`, `core_attn/config.h`, `core_attn/kernel.cuh` and
  `tests/test-fused-norm-rope-attn-rope-cast.py`. H64 requires eight groups.
- FlashInfer follows the existing adapter and the 0.7.2.post1 call contract
  already recorded in `tests/server/sm90/test_flashinfer_attention.py`. Its FA3
  backend targets architecture major 9. New tests skip incompatible architecture
  families instead of assuming that a newer major supports the same kernel.
- The older `/tmp/attn-src/flashmla` snapshot (`ba89a34`) has a different cache
  layout/API. It was inspected and excluded as a source for the new tests.

## Validation

```text
$ .venv/bin/python scripts/check_test_uniqueness.py --worker OPT-A -v
kernel test map: 72 option rows, 15 covered, 57 pending, 0 gap; 15 numerics test functions; 0 errors

$ .venv/bin/python -m pytest -q -m numerics -p no:cacheprovider -rs tests/server/kernels/numerics/test_attn_dsv4.py tests/server/kernels/numerics/test_attn_glm53.py tests/server/kernels/numerics/test_attn_k3.py
12 skipped, 1 warning
# Every case: torch is not importable (No module named 'torch'). Exit 0.

$ PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python -m pytest -q -m numerics -p no:cacheprovider -rs tests/server/kernels/numerics/test_attn_dsv4.py tests/server/kernels/numerics/test_attn_glm53.py tests/server/kernels/numerics/test_attn_k3.py
12 skipped, 1 warning
# 8 cases target SM100; 4 target SM90; actual device SM89. Exit 0.

$ scripts/gate.sh
# Import check: 60 modules. Route table: 8 routes. Then 3 pending-map errors.
kernel test map: 72 option rows, 12 covered, 60 pending, 0 gap; 15 numerics test functions; 3 errors
# Exact last line above; exit 1. Pytest stage is not reached.

$ .venv/bin/python -m pytest -q tests/server
1089 passed, 196 skipped, 1 warning in 40.12s
```

The baseline gate, run before the three DeepSeek test functions were added,
passed with `1089 passed, 184 skipped, 1 warning in 41.00s`. The final server
suite adds exactly 12 skips. The warning in both is the existing Starlette
`BlockingPortal` deprecation.

## Fails-on-old-code evidence: local adapter mutations

M1–M3 were run through the actual new test functions using the existing CUDA
venv's Python with torch tensors on **CPU**, one thread, and synthetic capability
values solely to permit the adapter experiment. `definitions()` still loaded
the production source. Temporary `sys.modules` API doubles supplied arithmetic
where the unavailable packages normally would. Mutations patched `Path.read_text`
only for the relevant adapter source, in memory. They never modified repository
source. Each context restored all monkeypatches and checked unchanged source
SHA256. `attention_backend.py` remained
`3ef0092df3f0c2aa7de05a0863bd26542a047cdf6cd796c4732d5580cdf4a1dd`;
`attn.py` remained
`884c5ae4c2099f3e39972e1b2a6f163135943d27be002e7e5ce92a6c8061dd7c`.

The experiments establish that adapter regressions affect these assertions.
They do not establish that a real GPU kernel passes, or that its internal
mutation would fail. That further evidence is unavailable here because both
packages are absent and the GPU is SM89.

### M1: FlashMLA forwarding and shape adaptation

API doubles used the current scheduler type and checked padded input shapes,
then delegated arithmetic to the separately loaded existing torch attention
implementation. The test's reference remained the independent gathered oracle.
Replacing forwarded `sm_scale=softmax_scale` and
`softmax_scale=softmax_scale` with half-scale values caused all four tests to
fail against the declared output tolerance.

| case | baseline output error | baseline LSE error | half-scale error (failure) |
|---|---|---|---|
| prefill, no sink | 0.003130 | 0 | 0.5036 |
| prefill, sink | 0.001965 | 0 | 0.5244 |
| decode, no sink | 0.002621 | 0 | 0.4730 |
| decode, sink | 0.001948 | 0 | 0.5348 |

### M2: FlashInfer scale and sink folding

Used the existing `BatchMLAPagedAttentionWrapper` / `MLAPlanMetadata` CPU
contract doubles from `tests/server/sm90/test_flashinfer_attention.py`.
Mutations were `sm_scale=scale * 0.5` in the adapter's `plan()` call, and
replacing its sink-rescale statement with `output = output`.

| case | baseline output error | baseline LSE error | half-scale error (failure) | dropped-sink error (failure) |
|---|---|---|---|---|
| prefill, no sink | 0.002338 | 8.772e-8 | 0.5985 | not applicable |
| prefill, sink | 0.004415 | 8.772e-8 | 0.6005 | 0.6298 |
| decode, no sink | 0.002021 | 8.228e-8 | 0.6825 | not applicable |
| decode, sink | 0.003785 | 8.228e-8 | 0.6960 | 0.2938 |

### M3: fused norm/RoPE arguments

The CPU double used independent complex-multiply RoPE, `torch.nn.functional.rms_norm`,
the existing torch attention implementation, and independent FP8 output packing.
It did not call the new test's reference, RoPE or unpack helpers. Mutating
`V4AttentionBase._fused_norm_rope_cast_kwargs` to set `enable_q_norm=False`
failed both norm-enabled cases; forwarding `token_positions=positions * 0`
failed all four cases.

| case | baseline output error | disabled-norm error (failure) | zero-position error (failure) |
|---|---|---|---|
| prefill, no norm | 0.04887 | not applicable | 1.314 |
| prefill, norm | 0.04334 | 0.6018 | 0.9081 |
| decode, no norm | 0.03352 | not applicable | 0.8261 |
| decode, norm | 0.03470 | 0.5306 | 0.7418 |

Maximum baseline fused LSE error was 0.0002526. A separate output-layout
round-trip with noncontiguous packed scales and negative packed INT32 words
reconstructed the expected values exactly (maximum absolute error 0).

## Defects outside owned paths

1. `scripts/gate.sh` invokes the checker without `--worker`; the checker rejects
   a new function while its row remains `pending`. This conflicts with the brief's
   requirement for a green worker gate while forbidding map/gate edits. Final
   worker uniqueness and the server suite pass; the raw gate remains red until
   the lead updates the map or enables worker-aware checking.
2. DSV4 FlashMLA probe metadata in `deepinfer/kernels.toml` still declares SM90
   for the historical native paths, while the actual `2e5429f` vendor pin's CUDA
   sparse prefill/decode implementations require SM100. The tests follow the
   current pinned source. No metadata was changed.
