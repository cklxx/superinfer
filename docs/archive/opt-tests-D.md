# OPT-D small-operator numerics

Branch: `opt-tests-d`. Two mapped rows are covered by eight CUDA cases; twelve rows
are proposed gaps because this checkout has no executable GLM/Kimi kernel adapters.
Only the four paths owned by `docs/brief-opt-tests-D.md` are changed.

The worker uniqueness check and CPU/CUDA tests pass. **The unmodified gate fails
at its map check**, because it does not pass `--worker OPT-D` while the two new
rows are still `pending`. The brief prohibits this worker from editing either
the map or the gate. Full gate acceptance therefore remains outstanding for
the map/harness owner; the independent server pytest run is green.

## Per-row disposition

Device measurements below are from NVIDIA GeForce RTX 4070 Ti SUPER, SM89 with
the fixture's SM90 profile, torch `2.14.1+cu130`. They are not H200 measurements.
Errors use `max(abs(candidate-reference)) / max(abs(reference))`. `M1` is the
adapter mutation reproduced below. Gaps have no test function and are not counted
as passing or skipped numerical coverage.

| family/role/kernel | status | observed error and device, or reason no execution exists | fails-on-old-code evidence |
|---|---|---|---|
| deepseek_v4_1/rope_cast/triton_rope_cast | covered | SM89: 4 cases pass; prefix max 3.960e-2, rotated suffix max 4.370e-2, scale error 0; bound 7.03125e-2 | M1: all 4 fail, rotated-suffix errors 1.695–1.913 |
| deepseek_v4_1/rope_cast/rotary+per_token_cast | covered | SM89: 4 cases pass; prefix max 3.960e-2, rotated suffix max 4.370e-2, scale error 0; bound 7.03125e-2 | M1: all 4 fail, rotated-suffix errors 1.695–1.913 |
| glm_5_3/causal_conv1d/causal_conv1d | gap: no GLM engine call site or local implementation | vLLM and causal_conv1d absent; external probe at `deepinfer/kernels.toml:836` | N/A: no adapter to mutate |
| glm_5_3/fla.fused_rms_norm_gated/fused_rms_norm_gated | gap: no GLM engine call site or local implementation | vLLM/FLA absent; external probe at `deepinfer/kernels.toml:847` | N/A: no adapter to mutate |
| glm_5_3/fp8.scaled_mm_blockwise/scaled_mm_blockwise_sm90_fp8 | gap: no GLM engine call site or local implementation | `torch.ops._C.cutlass_scaled_mm` unavailable; probe at `deepinfer/kernels.toml:957` | N/A: no adapter to mutate |
| glm_5_3/fp8.scaled_mm_blockwise/deepgemm_fp8_gemm_nt | gap: no GLM engine call site; DeepGEMM absent | Declaration at `deepinfer/kernels.toml:381`; `superinfer/bench/kernels.py:220` is only a benchmark call, not a GLM adapter | N/A: no GLM adapter to mutate |
| glm_5_3/fp8.per_token_group_quant/per_token_group_quant | gap: no GLM engine call site or local implementation | `torch.ops._C.per_token_group_fp8_quant` unavailable; probe at `deepinfer/kernels.toml:968` | N/A: no adapter to mutate |
| kimi_k3/kimi_k3.mla_kv_insert/fused_kimi_k3_mla_kv_insert | gap: no Kimi engine call site or local implementation | vLLM absent; external probe at `deepinfer/kernels.toml:1067` | N/A: no adapter to mutate |
| kimi_k3/causal_conv1d_k3/causal_conv1d | gap: no Kimi engine call site or local implementation | causal_conv1d absent; external probe at `deepinfer/kernels.toml:1078` | N/A: no adapter to mutate |
| kimi_k3/causal_conv1d_k3/fla_causal_conv1d | gap: no Kimi fallback adapter or local implementation | FLA absent; fallback source named at `deepinfer/kernels.toml:1085` | N/A: no adapter to mutate |
| kimi_k3/act.situ_and_mul/situ_and_mul | gap: no Kimi engine call site or registered implementation | `torch.ops._C.situ_and_mul` unavailable; external probe at `deepinfer/kernels.toml:1089` | N/A: no adapter to mutate |
| kimi_k3/fla.fused_rms_norm_gated_k3/fused_rms_norm_gated | gap: no Kimi engine call site or local implementation | FLA absent; external probe at `deepinfer/kernels.toml:1133` | N/A: no adapter to mutate |
| kimi_k3/kimi_k3.low_latency_proj/kimi_k3_projections_sm90 | gap: no Kimi projection adapter or local implementation | vLLM absent; external selection-table probe at `deepinfer/kernels.toml:1144` | N/A: no adapter to mutate |
| kimi_k3/kimi_k3.low_latency_proj/torch_mm | gap: no Kimi projection adapter implements this fallback | torch.mm exists, but calling it directly would not test engine code; declaration at `deepinfer/kernels.toml:506` | N/A: no adapter to mutate |

## Covered behavior

`test_small_dsv4.py` loads `V4AttentionBase._wv_and_o_proj`, the linear FP8
parameter helpers, and `RotaryEmbedding` from their actual engine definitions.
The fixture selects `rotary+per_token_cast`; the Triton row explicitly sets that
option in a local copy of the adapter profile, as documented in the module.
The real kernels rotate and quantize the input. A capturing DeepGEMM consumer
stops execution at the absorb boundary and exposes the actual FP8 values and
scales; it performs no arithmetic and substitutes no part of the tested role.
The downstream absorb GEMM and output projection belong to other rows.

Cases use 1 and 7 tokens, 4 heads, head dimension 512, rotary dimension 64,
Neox and interleaved layouts, nonconsecutive/repeated positions and deterministic
independently seeded context/cache tensors. The reference imports `rope_ref`
with float32 input, preserving float32 rotation output. The decoded FP8 output
is checked separately over the untouched prefix and rotated suffix so an error
in the rotation cannot hide behind the prefix maximum. The imported
`per_token_cast_ref` also supplies the expected dequantization scales after the
engine's required bf16 intermediate rounding.

The predeclared bound is `2^-4 + 2^-7 = 0.0703125`: E4M3 rounding plus bf16
rotation rounding and float32 arithmetic. Unlike a comparison with an already
quantized reference, this deliberately includes the format conversion's error.
Power-of-two scales matched exactly in all eight device cases. No tolerance was
changed to fit an observation.

## Checks

Run from the worktree root:

```sh
.venv/bin/python scripts/check_test_uniqueness.py --worker OPT-D -v
```

Exit 0; last line:

```text
kernel test map: 72 option rows, 14 covered, 58 pending, 0 gap; 14 numerics test functions; 0 errors
```

Those counts describe the shared map with the worker override. The twelve gap
proposals above are still pending in that map until its owner updates it.

```sh
.venv/bin/python -m pytest -q -m numerics -p no:cacheprovider -rs \
  tests/server/kernels/numerics/test_small_dsv4.py \
  tests/server/kernels/numerics/test_small_glm53.py \
  tests/server/kernels/numerics/test_small_k3.py
```

Exit 0: `8 skipped, 1 warning`. Every collected case skips with
`numerics need torch with CUDA; torch is not importable here (No module named 'torch')`.
The two gap-only modules intentionally collect no tests.

```sh
PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python \
  -m pytest -q -m numerics -p no:cacheprovider -rs -s \
  tests/server/kernels/numerics/test_small_dsv4.py \
  tests/server/kernels/numerics/test_small_glm53.py \
  tests/server/kernels/numerics/test_small_k3.py
```

Exit 0: `8 passed, 1 warning in 11.76s`. The venv was used read-only; no packages
were installed, no network access was used, and no vendor files were changed.

```sh
scripts/gate.sh
```

Exit 1 after importing 60 modules and enumerating 8 routes. Its exact last line:

```text
kernel test map: 72 option rows, 12 covered, 60 pending, 0 gap; 14 numerics test functions; 2 errors
```

Both errors are `exists but the row is still pending; mark it covered` for the
two DeepSeek tests. The gate invokes the checker without `--worker` at
`scripts/gate.sh:29`; `scripts/check_test_uniqueness.py:137` accepts new tests
against pending rows only with that worker argument. No map, script or fixture
was changed to bypass this failure. Running the gate's remaining test command
independently succeeds:

```text
$ .venv/bin/python -m pytest -q tests/server
1089 passed, 192 skipped, 1 warning in 41.47s
```

The warning is the existing Starlette/AnyIO `BlockingPortal` deprecation.

## M1: adapter mutation evidence

The unchanged test functions detect changing inverse rotation into forward
rotation in both branches of the actual adapter. This process-local mutation
intercepts only the source read used by `definitions()`; it never edits an
unowned source file. The original reader is restored before process exit.

```sh
PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python - <<'PY'
from pathlib import Path
import pytest

adapter = Path('deepinfer/model_executor/models/v4_modules/attn.py').resolve()
read_text = Path.read_text

def mutated_read_text(path, *args, **kwargs):
    source = read_text(path, *args, **kwargs)
    if path.resolve() == adapter:
        assert source.count('conjugate=True') == 2
        source = source.replace('conjugate=True', 'conjugate=False')
    return source

Path.read_text = mutated_read_text
try:
    result = pytest.main(['-q', '-m', 'numerics', '-p', 'no:cacheprovider', '--tb=line',
                         'tests/server/kernels/numerics/test_small_dsv4.py'])
finally:
    Path.read_text = read_text
assert result == pytest.ExitCode.TESTS_FAILED, result
PY
```

Observed: `8 failed, 1 warning in 9.78s`. Every case failed the numerical
rotated-suffix assertion, not an import, shape or harness assertion. Errors for
`(Neox, tokens)` were `(True, 1): 1.695`, `(True, 7): 1.742`,
`(False, 1): 1.913`, `(False, 7): 1.766`, for each kernel, versus `0.0703125`.
This is mutation evidence, not a claim to have run a historical commit.
After the mutation process exited, the final unmodified CUDA command (without
`-s`) passed again: `8 passed, 1 warning in 6.17s`. The shared-venv rerun gave
`8 skipped, 1 warning in 0.03s`, and the worker uniqueness check still reported
`0 errors`.

## Outside-owned-path findings

The gate/worker conflict above prevents the brief's green-gate criterion and
requires the map/harness owner to resolve it.

The GLM/Kimi gaps are corroborated by
`superinfer/models/ports/README.md:3` (no concrete checkpoint/kernel/cache runtime),
`superinfer/models/ports/runtime.py:16` (runtime protocol only), and
`superinfer/models/ports/worker.py:8` (runtime factory still TODO).
Source searches found the mapped names in the catalog/probes but no family
adapter implementations. The CUDA venv has no `vllm`, `causal_conv1d`, `fla`, or
`deep_gemm`; the three native operators named in the row table are unregistered;
vendor directories contain no implementation files. The shared venv also has
no torch. The existing DeepSeek linear path calls `tile_kernels.quant.per_token_cast`
and `deep_gemm.fp8_fp4_gemm_nt` (`linear.py:150`, `:165`), which are different
implementations from the GLM rows. A generic torch matrix multiply cannot cover
the absent Kimi projection adapter. No implementation fixes outside OPT-D's
four owned files were attempted.
