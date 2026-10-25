# OPT-E: cache and glue operator numerics

Branch: `opt-tests-e`. Baseline: `92673ea`. Scope follows
`docs/brief-opt-tests-E.md` and `docs/brief-opt-tests-common.md`.

Three DeepSeek rows have engine adapters and receive tests in
`tests/server/kernels/numerics/test_cache_dsv4.py`. The three GLM rows are proposed
gaps: there is no implementation to exercise in this checkout. No hollow tests or
`test_cache_glm53.py` were added. The lead must update the six map statuses; this
worker does not own `docs/kernel-test-map.md`.

| family/role/kernel | status proposed to lead | observed error and device, or skip reason | fails-on-old-code evidence |
|---|---|---|---|
| deepseek_v4_1/mhc/mega_mhc | covered | 4 skips: needs SM100; RTX 4070 Ti SUPER SM89, pinned SM90 profile | CPU adapter mutation: 4/4 fail after halving RMSNorm scale; real kernel mutation unavailable on SM89 |
| deepseek_v4_1/absorb_einsum/fp8_einsum_fp8_out | covered | 2 skips: needs SM100; RTX 4070 Ti SUPER SM89, pinned SM90 profile | CPU adapter mutation: 2/2 fail after halving stored Wv values; real kernel mutation unavailable on SM89 |
| deepseek_v4_1/absorb_einsum/fp8_einsum_bf16_out | covered | 4 skips: DeepGEMM needs SM90+; RTX 4070 Ti SUPER SM89, pinned SM90 profile | CPU adapter mutation: 8/8 fail after halving stored Wv values, across simulated SM90 and SM100 profiles; real kernel mutation unavailable on SM89 |
| glm_5_3/kda.state_checkpoint/kda_checkpoint | gap: no engine adapter, source implementation, or importable vLLM package | No kernel to execute; no test added | Not applicable to a gap |
| glm_5_3/mhc.tilelang/mhc_tilelang | gap: no engine adapter, source implementation, or importable vLLM package | No kernel to execute; no test added | Not applicable to a gap |
| glm_5_3/mhc.tilelang/mhc_triton | gap: registry fallback only, with no engine call site, source, or importable vLLM package | No kernel to execute; no test added | Not applicable to a gap |

## Test contracts

Each covered row has exactly the mapped function name and `kernel_role` marker.
Inputs use distinct deterministic `env.randn` salts, references use float32 torch,
and each comparison passes its declared, justified module-level tolerance to
`env.check`. Tests use actual definitions loaded from the engine adapters.

- `mega_mhc`: `HCLayerMixin._mega_mhc`, shifted and unshifted, one and 17 tokens,
  four streams and hidden size 1024. Checks residual update, next post mix,
  Sinkhorn residual mix, next shifted pre mix, and RMSNorm output, plus consumption
  of the old lazy state. The BF16 storage boundaries match the pinned upstream
  reference. This covers the BF16 output route, not routed/shared FP8 output buffers.
- Absorb einsum: `V4AttentionBase._init_wv_o_proj` and `_wv_and_o_proj`, one and 17
  tokens, two groups, output dimension 256 and contraction dimension 512. Tests
  exercise checkpoint block-scale conversion, input quantization, and both BF16
  and packed-scale FP8 output contracts. BF16 also covers the optional clamp.
  Position-zero inverse RoPE and the subsequent dense projection are identities
  to isolate the absorb operation. The FP32 oracle decodes the input FP8 operands;
  input storage error is therefore excluded from the error bound. Tuple-context
  input and fused-attention weight permutation are not exercised.

The module docstring explains explicit option selection where the fixture's
profile selects another option. SM100-only rows skip on H200; BF16 absorb is the
row that exercises H200's selected SM90 path. Tolerances are 0.01 for mHC and BF16
absorb, and 0.08 for FP8 absorb, including E4M3 output rounding. These are declared
arithmetic bounds, not measured DeepGEMM accuracy claims.

## GLM gap evidence

`deepinfer/kernels.toml` points `kda.state_checkpoint` to
`vllm.model_executor.layers.mamba.kda_checkpoint` and `mhc.tilelang` to
`vllm.model_executor.kernels.mhc.tilelang_kernels:mhc_pre_tilelang`; the latter's
fallback text names `mhc/triton.py`. Neither the shared nor designated CUDA Python
can find `vllm` or `sglang`. `vendor/` has no source files and all six submodules are
uninitialized. No downloads or installs were attempted.

Searching `deepinfer/`, `superinfer/`, and `tests/` for these kernel names and the
checkpoint gather/scatter helpers finds no numerical call site. The GLM model port
delegates to `PortRuntime` in `superinfer/models/ports/runtime.py`, while
`superinfer/models/ports/worker.py` still marks the GPU runtime factory as a TODO.
The installed `tile_kernels.mhc` serves the separate DeepSeek row and cannot stand
in for either GLM option. Likewise, `tests/worker/test_state_cache_ops.py` exercises
DeepInfer cache transfers, not the external KDA checkpoint implementation.

## Validation

Before adding tests, literal `scripts/gate.sh` exited 0; its last line was:

```text
1089 passed, 184 skipped, 1 warning in 40.84s
```

Final focused commands, both exit 0:

```sh
.venv/bin/python -m pytest -q -m numerics -p no:cacheprovider -rs tests/server/kernels/numerics/test_cache_dsv4.py
# 10 skipped, 1 warning in 0.02s

PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python -m pytest -q -m numerics -p no:cacheprovider -rs tests/server/kernels/numerics/test_cache_dsv4.py
# 10 skipped, 1 warning in 1.12s
```

The laptop skip is `numerics need torch with CUDA; torch is not importable here
(No module named 'torch')`. The device skip reasons are in the row table above.
Neither venv contains DeepGEMM. No actual DeepGEMM output was measured.

Worker uniqueness command, exit 0:

```text
$ .venv/bin/python scripts/check_test_uniqueness.py --worker OPT-E -v
kernel test map: 72 option rows, 15 covered, 57 pending, 0 gap; 15 numerics test functions; 0 errors
```

The global counts still include other workers' pending rows and the three proposed
GLM gaps awaiting the lead's map edit.

Final literal `scripts/gate.sh` exits **1** at the map check. Imports (60 modules)
and routes (8) pass. Its three errors are exactly the new DeepSeek tests whose map
rows remain `pending`; its last line is:

```text
kernel test map: 72 option rows, 12 covered, 60 pending, 0 gap; 15 numerics test functions; 3 errors
```

The literal gate is **not green**. To verify every remaining gate check without
changing files outside ownership, run the existing gate with only its checker
invocation receiving the supported worker option:

```sh
opt_e_python() {
  if [[ "${1-}" == "scripts/check_test_uniqueness.py" ]]; then
    shift
    .venv/bin/python scripts/check_test_uniqueness.py --worker OPT-E "$@"
  else
    .venv/bin/python "$@"
  fi
}
export -f opt_e_python
PYTHON=opt_e_python scripts/gate.sh
```

Worker-scoped gate exits **0**; its last line is:

```text
1089 passed, 194 skipped, 1 warning in 40.47s
```

The pass count is unchanged from baseline; the ten additional skips are the new
parameterized tests. The warning is the pre-existing Starlette/AnyIO deprecation.
Full literal-gate acceptance remains blocked only by the shared map-status
workflow described above.

## Mutation evidence and limits

The real kernels cannot execute on this SM89 machine, and network/package installs
are prohibited. Therefore a real-kernel old-revision or mutation failure is
unverified. As supplementary evidence, a one-off CPU harness calls the same test
functions with arithmetic contract doubles and simulates the relevant profiles.
The mHC double uses the independent upstream `mhc_reference` from the already
available `/tmp/einsum-src/dg` checkout at DeepGEMM pin
`1fc9c66975ee322d628b3288534ca0e9ce12a64d`. Its source also confirms the adapter's
API signatures, hidden-size divisibility, BF16 boundaries, and packed-scale layout.
It is source evidence, not an installed runtime.

The harness mutates actual adapter source **in memory** while `definitions()` reads
it, with a scoped `Path.read_text` patch. No candidate tensor or comparison helper
is changed. Each patch is undone before the next case; production files remain
unchanged. The same tests first pass with unmodified adapters:

| row | local adapter mutation | baseline pass count | mutation failure count | maximum baseline error | mutation error range | tolerance |
|---|---|---|---|---|---|---|
| `mega_mhc` | In `hc.py`, pass `rmsnorm_scale=hc_modules.layer_norm.out_scale * 0.5` | 4 | 4 | 0.002673 | 0.4987–0.5013 | 0.01 |
| `fp8_einsum_fp8_out` | In `attn.py`, store `nn.Parameter((wv_weight.float() * 0.5).to(wv_weight.dtype))`, preserving scales | 2 | 2 | 0.03974 | 0.4988–0.5087 | 0.08 |
| `fp8_einsum_bf16_out` | Same stored-weight mutation; both SM90 and SM100 precision layouts | 8 | 8 | 0.002787 | 0.4950–0.5011 | 0.01 |

All numbers in this table are **CPU contract-double results**, not observed
DeepGEMM accuracy. There are 14 harness cases because BF16 absorb is repeated under
both simulated profiles; pytest collects 10 cases on one device. The unchanged
device tests always require the real library and appropriate architecture.

Executed command (exit 0), with full harness preserved in the appendix:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD" /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python /tmp/opt-e-dsv4-mutation.py
```

Summary output:

```text
CPU ADAPTER SENSITIVITY SUMMARY: {('mega_mhc', False): (4, 0), ('mega_mhc', True): (0, 4), ('fp8_einsum_fp8_out', False): (2, 0), ('fp8_einsum_fp8_out', True): (0, 2), ('fp8_einsum_bf16_out', False): (8, 0), ('fp8_einsum_bf16_out', True): (0, 8)}
```

## Existing tests outside the map rows

These are a source inventory, not additional test-run claims. No tests were added
for the operations below.

| operation | existing coverage under `tests/` | missing coverage |
|---|---|---|
| Generic/DeepSeek paged KV write/read | `server/sm90/test_attention.py::test_paged_decode_matches_prefill_with_extra_cache` compares CPU decode/prefill over FP8 pages and padded/extra cache; `server/kernels/numerics/test_attention.py::test_attention_decode` compares the selected CUDA sparse decoder with a float32 oracle. `server/sm90/test_indexer.py::test_paged_fp8_layout_and_candidate_indices` checks layouts; `server/kernels/test_indexer_decode.py::test_triton_matches_reference_and_engine` and `server/kernels/numerics/test_index.py::test_decode_index` cover paged index-reader numerics. `worker/test_state_cache_ops.py` has CUDA byte round trips, including `test_yoco_swa_disk_and_ce`. | No direct `tests/` numerical test of the standalone TileLang `store_cache`/`store_kv_cache` and `load_paged_kv_cache` kernels. The indexer's `test_shared_prefill_index_cache_is_loaded_once` mocks the loader. State/cache transfer tests do not fill this gap. |
| Engram | `server/sm90/test_engram.py` tests exact shared-exponent requantization, the half-subnormal error bound, zero/nonfinite handling, and table loading. Its gather/allocation tests use doubles; `server/sm90/test_selectors.py::test_engram_host_view_default_guard_and_precision_log` checks AST/guards. | No `tests/` GPU numerics for `engram_hash`, `engram_gate_fwd`, or `fused_weight`. |
| Sampling/argmax | `models/test_sampler.py::test_sampler_correctness` is a nightly full-model randomized-PIT/KS test for greedy and temperature/top-p sampling. `server/adapter/test_speculation_gpu.py::test_speculative_tokens_invariant_to_batch_neighbours` is opt-in engine determinism at temperatures 0 and 0.8. HTTP/conversion tests validate parameters; `server/kernels/test_mpk.py::test_deterministic_logprobs_and_sampling_forwarding` uses `FakeDevice`. | No standalone numerical oracle under `tests/` invoking real `random_sampling`, `fused_sample`, or argmax. Full-model checks need model/distributed runtime. |

Inline tests exist outside `tests/`, in
`deepinfer/model_executor/layers/tilelang_ops/{store_kv_cache,load_paged_kv_cache,gather_engram_tokens_zos,random_sampling,fused_sample}.py`.
They are outside the server gate. Generic paged store/load, Engram, and
sampling/argmax are not family role options in `kernels.toml`; some have probe
inventory entries. Kimi's distinct `fused_kimi_k3_mla_kv_insert` **is** a mapped
option owned by OPT-D and is not part of this excluded generic cache scope.

## Findings outside owned paths

1. `scripts/gate.sh` invokes the uniqueness checker without `--worker`. The checker
   rejects existing tests whose rows remain `pending`, while the brief reserves map
   updates to the lead. Therefore adding the required tests makes the literal gate
   fail until the lead updates their statuses. A worker-scoped gate run can check
   all remaining stages without editing the map or gate; it is reported separately.
2. Legacy `test_absorb_einsum.py::test_absorb_einsum` targets removed
   `torch_bf16_einsum` and always skips. The map already documents this. The new
   tests target the two actual FP8 einsum options. The existing SM90 selector test
   checks the block-scale recipe with a fake DeepGEMM implementation, not hardware.
3. Legacy `test_mhc.py` covers `tile_kernels.mhc`, with an FP32 prenorm double when
   DeepGEMM is absent; it does not cover `mega_mhc` or either GLM mHC option. The GLM
   model tests verify inventory dimensions and recorded dispatch events rather than
   numerical implementations.

All changes stay within OPT-E's owned paths. No production adapter, shared fixture,
map, vendor source, or environment was modified.

## Appendix: CPU adapter sensitivity harness

Save this as `/tmp/opt-e-dsv4-mutation.py` to reproduce the command above.
It requires the pre-existing pinned source path shown in the code; it does not
download sources or load a GPU kernel.

```python
"""One-off CPU adapter sensitivity evidence; this does not run or certify GPU kernels."""
import ast
import importlib
import os
from pathlib import Path
import sys
import types

import pytest
import torch

torch.set_num_threads(1)
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'tests' / 'server' / 'kernels'))
bucket = importlib.import_module('numerics.test_cache_dsv4')
fixture = importlib.import_module('numerics._fixture')
from deepinfer.platform import build_profile

# Independent arithmetic contract double from the locally available pinned DeepGEMM source.
source = Path('/tmp/einsum-src/dg/tests/test_mega_mhc.py')
tree = ast.parse(source.read_text())
ns = {'torch': torch}
exec(compile(ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
    and node.name in {'_sinkhorn_reference', 'mhc_reference'}], type_ignores=[]), str(source), 'exec'), ns)

def mega_mhc(x, residual, shifted_prev_mix, post_mix, comb_res_mix, **kwargs):
    inputs = {key: value for key, value in kwargs.items() if key in (
        'fn', 'mix_scales', 'mix_bases', 'hc_mult', 'hc_norm_eps', 'hc_pre_eps', 'hc_post_scale',
        'sinkhorn_eps', 'num_sinkhorn_iters', 'rmsnorm_weight', 'rmsnorm_eps', 'rmsnorm_scale')}
    result = ns['mhc_reference'](x, residual, post_mix, comb_res_mix,
        shifted_prev_mix=shifted_prev_mix, **inputs)
    for key, value in result.items():
        kwargs[key].copy_(value)

def pack(sf):
    return (torch.log2(sf).to(torch.int32) + 127).to(torch.uint8).contiguous().view(torch.int32)

def unpack(sf):
    return torch.exp2(sf.contiguous().view(torch.uint8).to(torch.int32).float() - 127)

def cast(x, *, num_per_channels, use_packed_ue8m0, **kwargs):
    q, sf, _ = fixture.fp8_rows(torch, x, num_per_channels, power_of_two=True)
    return q, pack(sf) if use_packed_ue8m0 else sf

def transform(sf, mn, k, *, num_groups, recipe, is_sfa):
    # Tests use FP32 128x128 weights on SM90 and packed UE8M0 32-wide weights on SM100.
    if recipe[2] == 128:
        return sf
    return pack(sf.repeat_interleave(recipe[1], -2))

def fp8_einsum(expr, a, b, output, *, recipe):
    aq, asf = a
    bq, bsf = b
    sa = unpack(asf) if asf.dtype == torch.int32 else asf
    sb = unpack(bsf) if bsf.dtype == torch.int32 else bsf.repeat_interleave(recipe[1], -2)
    av = aq.float() * sa.repeat_interleave(recipe[2], -1)
    bv = bq.float() * sb.repeat_interleave(recipe[2], -1)
    result = torch.einsum(expr, av, bv).bfloat16()
    if isinstance(output, tuple):
        q, sf = cast(result.flatten(1), num_per_channels=32, use_packed_ue8m0=True)
        output[0].copy_(q.reshape(result.shape))
        output[1].copy_(sf)
    else:
        output.copy_(result)

double = types.SimpleNamespace(mega_mhc=mega_mhc, fp8_einsum=fp8_einsum,
    transform_sf_into_required_layout=transform,
    get_tma_aligned_size=lambda count, element_size: (count + 3) // 4 * 4)
tile = types.ModuleType('tile_kernels')
tile.quant = types.SimpleNamespace(per_token_cast=cast)
original_read = Path.read_text
mutations = {
    'mega_mhc': ('deepinfer/model_executor/models/v4_modules/hc.py',
        'rmsnorm_scale=hc_modules.layer_norm.out_scale,',
        'rmsnorm_scale=hc_modules.layer_norm.out_scale * 0.5,'),
    'fp8_einsum_fp8_out': ('deepinfer/model_executor/models/v4_modules/attn.py',
        'self.wv_weight = nn.Parameter(wv_weight)',
        'self.wv_weight = nn.Parameter((wv_weight.float() * 0.5).to(wv_weight.dtype))'),
    'fp8_einsum_bf16_out': ('deepinfer/model_executor/models/v4_modules/attn.py',
        'self.wv_weight = nn.Parameter(wv_weight)',
        'self.wv_weight = nn.Parameter((wv_weight.float() * 0.5).to(wv_weight.dtype))'),
}
counts = {}
for kernel in mutations:
    for mutated in (False, True):
        failures = passes = 0
        arches = (90, 100) if kernel == 'fp8_einsum_bf16_out' else (100,)
        for arch in arches:
            cases = [(n, flag) for n in (1, 17) for flag in ((False, True) if kernel == 'mega_mhc' else
                ((None, 0.7) if kernel == 'fp8_einsum_bf16_out' else (None,)))]
            for tokens, option in cases:
                with pytest.MonkeyPatch.context() as mp:
                    mp.setitem(sys.modules, 'tile_kernels', tile)
                    mp.setattr(fixture.Env, 'require_deep_gemm', lambda *args: double)
                    if mutated:
                        path, before, after = mutations[kernel]
                        def read(path_obj, *args, **kwargs):
                            text = original_read(path_obj, *args, **kwargs)
                            if path_obj == ROOT / path:
                                assert text.count(before) == 1
                                return text.replace(before, after)
                            return text
                        mp.setattr(Path, 'read_text', read)
                    profile = build_profile('sm100' if arch == 100 else 'sm90')
                    env = fixture.Env(torch, 'cpu', (arch // 10, arch % 10), profile,
                        types.SimpleNamespace(profile=profile, fp8_sf_type=torch.int32),
                        f'CPU contract double, simulated sm{arch}; no GPU kernel')
                    try:
                        if kernel == 'mega_mhc':
                            bucket.test_cache_dsv4_mhc_mega_mhc(env, mp, option, tokens)
                        elif kernel == 'fp8_einsum_fp8_out':
                            bucket.test_cache_dsv4_absorb_einsum_fp8_einsum_fp8_out(env, mp, tokens)
                        else:
                            bucket.test_cache_dsv4_absorb_einsum_fp8_einsum_bf16_out(env, mp, tokens, option)
                    except AssertionError as exc:
                        failures += 1
                        print(f'EXPECTED MUTATION FAILURE: {kernel} arch={arch} tokens={tokens} case={option}: {exc}')
                        if not mutated:
                            raise
                    else:
                        passes += 1
                        assert not mutated, f'mutation survived: {kernel}'
        counts[(kernel, mutated)] = (passes, failures)
print('CPU ADAPTER SENSITIVITY SUMMARY:', counts)
```
