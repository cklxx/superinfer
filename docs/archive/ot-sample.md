# OT-SAMPLE: engram and sampling numerics

Completed on branch `ot-sample`, based on `9a90ae2`, on 2026-10-25. Only this
report and `tests/server/kernels/numerics/test_glue_sample.py` are changed.

The production CUDA run is **5 passed, 8 skipped** on RTX 4070 Ti SUPER SM89
(fixture pins the SM90 profile), torch 2.14.1+cu130, TileLang 0.1.15. All five
engram cases execute real kernels. Sampling skips because its unconditional PDL
operations cannot compile for SM89. The shared venv skips all 13 cases because
torch is absent. The gate's only blocker is the expected map registration owned
by the lead; it is **not green** on this branch.

## Exact function names for the lead's map entry

These are seven unique definitions under `tests/`, expanding to 13 cases. They
belong in the map's other numerics functions, with no `kernel_role` marker:

| Test function | Cases | Contract |
|---|---:|---|
| `test_glue_sample_engram_hash` | 2 | Exact prefix-XOR hash, modulo and offsets; image mask absent/present |
| `test_glue_sample_engram_fused_weight` | 1 | Exact FP32 product of BF16 weights |
| `test_glue_sample_engram_gate` | 2 | FP32 gate reference; in-place output and exact image preservation |
| `test_glue_sample_greedy` | 1 | Exact unique maxima and seeded two/four-way ties |
| `test_glue_sample_top_k_top_p_mask` | 2 | Exact retained sets and FP32 logprobs, vocabularies 32 and 264 |
| `test_glue_sample_random_distribution` | 4 | Standalone/fused sampler, each with two RNG namespaces |
| `test_glue_sample_argmax_zero_residual` | 1 | Exact first-maximum fallback, including ties in the last partial tile |

All new helpers are private. No production public symbol/signature was added.

## References and production results

| Operation | Production SM89 result | Bound and rationale |
|---|---|---|
| `engram_hash` | Both cases: observed `0.000e+00` | Zero: integer XOR/modulo/offsets, additionally checked with `torch.equal` |
| `fused_weight` | Observed `0.000e+00` | Zero: BF16 products fit exactly in FP32 |
| `Engram.forward` / `engram_gate_fwd` | Both cases: observed `0.003216946271841529` | `0.0078125`: BF16 output rounding plus FP32 reduction order |
| Greedy / `fused_sample` | Skip: PDL requires SM90+ | Exact IDs; independent FP32 probability/Philox oracle |
| Top-k/top-p / `fused_sample` | Two skips: PDL requires SM90+ | Exact sets; retained logprobs bound `2e-6` for FP32 reductions/exp/log |
| `random_sampling` | Two skips: PDL requires SM90+ | Pearson chi-square, 3 degrees of freedom, threshold `30.66485` |
| Random `fused_sample` | Two skips: PDL requires SM90+ | Same chi-square contract |
| Argmax fallback / `fused_sample` | Skip: PDL requires SM90+ | Exact IDs, lowest index wins ties |

The engram hash uses 37 tokens, two layers, four ngram positions and three heads;
large int64 multipliers exercise high bits without overflow, with nonzero table
offsets and zero/repeated token IDs. Its reference uses int64 arithmetic so it
does not lose hash bits through FP32; final indices fit exactly in FP32 for the
common error recorder. Exact comparisons shift values by one to avoid the
shared fixture's undefined all-zero reference scale, and also use `torch.equal`.

The gate uses `[7,4,512]` hidden states, `[7,5,512]` KV, epsilon `1e-3`, and clamp
`0.04`. Its independent reference forms the weighted dot product, two RMS
normalizers, signed square root, sigmoid, and residual addition. Cases include
zero/tiny hidden states, positive/negative correlated keys, and image tokens.
It executes the real `Engram.forward` definition, including reshape, mask and
in-place flags. The preceding projection is an identity supplying prepared KV;
projection GEMM and distributed embedding fetch are outside this test's scope.

Sampling tests execute the real engine adapter definitions and real CUDA
factories directly, avoiding unrelated native imports. The private metadata
records carry the same tensors the native containers expose; native parameter
preparation itself is not tested. These operations have no profile role to
resolve with `env.kernel`.

The engine converts temperature zero to `1e-5`, with top-p `1` and top-k `-1`.
**Greedy ties are seeded random choices among equal maxima**, not first-index
argmax. The exact oracle implements Philox4x32-10, its rejection/modulo draw and
integer CDF over FP32 probabilities. Seed 1 exercises consumption of a second
Philox block. Philox constants/counter layout were checked against the installed
CUDA `curand_philox4x32_x.h` and `curand_kernel.h`. Near-equal logits closer than
the temperature scale are not claimed to behave as mathematical argmax.

Top-k/top-p use stable descending order, breaking ties by increasing token ID.
Top-p retains a token when the probability mass preceding it is at most p, then
top-k intersects that prefix. Cases cover disabled filters, each filter alone,
both together, signed zero, other ties, masked logits and temperature scaling.
Thresholds avoid ambiguous FP32 cumulative-mass boundaries. Argmax exercises the
actual zero-fixed-point-residual rejection fallback: three rows, vocabulary
129280, normalized target/draft probabilities, rejected draft IDs, and both tied
and unique maxima. It compares directly against FP32 `torch.argmax`.

The CUDA sampler is **not** the colocated SplitMix64 reference and does not use
the Gumbel/exponential trick. It uses Philox and `floor(p * 2**31)` weights.
The statistical option therefore tests 16384 draws from four supported tokens
with probabilities `[1/8,1/8,1/4,1/2]`, padded to vocabulary 8 or 32. These masses
are exactly representable in fixed point. Each chi-square test has nominal
asymptotic false-alarm probability `1e-6`; the four cases together have nominal
family-wise probability at most `4e-6` by the union bound, assuming ideal
independent uniform RNG samples. Expected counts are at least 2048. The recorder
encodes the statistic as `reference=1, candidate=1+chi_square`, so its observed
error is the statistic, not a tensor accuracy measurement. Unsupported tokens
must never be drawn, and fixed seeds/positions must replay exactly. The tests
exercise both namespaces but do not claim to prove statistical independence
between them. Draws, histogram and statistic are timed below 10 seconds per case;
JIT compilation and the replay assertion are excluded.

## Commands and final lines

Baseline, before adding the file:

```sh
scripts/gate.sh
# exit 0: 1161 passed, 224 skipped, 1 warning in 41.90s
```

Final focused runs:

```sh
.venv/bin/python -m pytest -q -m numerics -p no:cacheprovider -rs tests/server/kernels/numerics/test_glue_sample.py
# exit 0: 13 skipped, 1 warning in 0.03s

PYTHONPATH=$PWD KERNEL_NUMERICS_OUT=/tmp/ot-sample-numerics-final.jsonl /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python -m pytest -q -m numerics -p no:cacheprovider -rs tests/server/kernels/numerics/test_glue_sample.py
# exit 0: 5 passed, 8 skipped, 1 warning in 5.95s
```

The laptop skip is `numerics need torch with CUDA; torch is not importable here
(No module named 'torch')`. The CUDA skip is:

```text
unconditional T.pdl_sync/T.pdl_trigger require SM90+; TileLang compilation on SM89 reports: PDL is not supported
```

This was established by running all tests **before** adding the architecture
guard, with the same CUDA command plus `-s` (log `/tmp/ot-sample-gpu-first.log`):

```text
tvm.error.InternalError: Check failed: (!mutator.has_trigger_launch_ && !mutator.has_grid_sync_) is false: PDL is not supported
/project/src/cuda/transform/lower_pdl.cc:44: InternalError
8 failed, 5 passed, 47 warnings in 61.04s (0:01:01)
```

Final map and gate checks:

```sh
.venv/bin/python scripts/check_test_uniqueness.py --worker OT-SAMPLE -v
scripts/gate.sh
# Both exit 1, with the same sole map error and last line:
# FAIL: (d) tests/server/kernels/numerics/test_glue_sample.py is not listed in docs/kernel-test-map.md
# kernel test map: 72 option rows, 28 covered, 0 pending, 44 gap; 35 numerics test functions; 1 errors

.venv/bin/python -m pytest -q tests/server
# exit 1: 2 failed, 1159 passed, 237 skipped, 1 warning in 41.78s
```

The literal gate imports 60 modules and checks eight routes before stopping at
the map. Running its pytest stage separately finds exactly two failures:
`test_registry_real_tree_has_no_errors` and
`test_registry_real_map_matches_distinct_toml_options_and_cli_count`, both solely
the same rule-(d) map error. No interface-freeze failure or other regression was
observed. A separate AST scan over all `tests/**/*.py` reports
`OT-SAMPLE names: 7 unique definitions under tests/`.

## Mutation evidence and additional diagnostic results

Local mutations were applied **in memory**, while `definitions()` read adapter
source, using a scoped `Path.read_text` patch. Hash/weight mutations load the
installed library's real wrappers; gate mutations load the engine adapter.
Each baseline passed, each mutant failed, and all patches were restored on
leaving the context. Candidate tensors and comparison helpers were not changed.

For sampling only, a separate diagnostic context replaced `T.pdl_sync` and
`T.pdl_trigger` with `T.evaluate(0)` and bypassed the test's architecture guard.
The compiler still targeted the physical SM89 GPU. This is an altered launch
implementation, **not production SM89 support or verification of SM90 PDL**.
No such override is in the committed tests. Kernel cache keys include the
generated PrimFunc, so these altered IR variants do not replace production
entries. No engine, installed-package or vendor source file was edited.

All eight sampling cases pass in that diagnostic context:

| Diagnostic case | Observed |
|---|---|
| Greedy and argmax | Exact, error `0` |
| Masks, vocab 32 / 264 | Exact, error `0` / `0` |
| Retained logprobs, vocab 32 / 264 | `6.365e-08` / `8.972e-08` against `2e-6` |
| Standalone random, default / nextn | Chi-square `2.447` / `1.361` |
| Fused random, default / draft | Chi-square `0.5570` / `2.122` |

Observed distribution counts, in token order `[0,1,2,4]`, were
`[2087,2091,4095,8111]`, `[2055,2082,4124,8123]`,
`[2033,2069,4069,8213]`, and `[2034,2104,4051,8195]` respectively.
The diagnostic draw/statistic interval was 0.0005–0.0757 seconds across runs;
the initial diagnostic JIT took longer and is excluded from that interval.

| Mutation | Execution scope | Failure observed |
|---|---|---|
| Hash wrapper passes `offsets + 1` | Real SM89 engram | Error `6.575e-04`, bound 0 |
| Weight wrapper passes `weight_hidden * 0.5` | Real SM89 engram | Error `0.5`, bound 0 |
| `Engram.forward` negates `weight_fused` | Real SM89 engram | Error `0.6874`, bound `0.0078125` |
| Fused adapter changes default seed offset from 0 to 17 | PDL-removed diagnostic | Greedy IDs differ, error `0.875` |
| Fused adapter disables top-k | PDL-removed diagnostic | Retained mask differs, error `0.5` |
| Standalone adapter swaps probabilities of tokens 0 and 4 | PDL-removed diagnostic | Same support, chi-square `2.365e+04` exceeds `30.66485` |
| Fused adapter swaps logits of tokens 0 and 4 | PDL-removed diagnostic | Same support, chi-square `2.290e+04` exceeds `30.66485` |
| Fused adapter reverses vocabulary without remapping draft | PDL-removed diagnostic | Argmax IDs differ, error approximately `1` |

Two additional mutations rolled probability/logit columns by one; each failed
the exact zero-probability-support assertion. Initial mutation commands used the
designated CUDA Python with heredoc scripts; their logs are
`/tmp/ot-sample-mutations.log` and `/tmp/ot-sample-distribution-mutations.log`.
Last lines were:

```text
MUTATIONS: 8 baseline passes, 8 expected failures; 3 production engram, 5 PDL-removed sampling diagnostics
SUPPORT-PRESERVING MUTATIONS: 2 baseline passes, 2 chi-square failures
```

The consolidated reproducible harness below checks all eight sampling cases,
then the eight mutations in the table. It also exited 0, with the same
`MUTATIONS: 8 baseline passes, 8 expected failures; 3 production engram, 5 PDL-removed sampling diagnostics`
last line (log `/tmp/ot-sample-report-harness.log`). It runs directly from this
appendix without creating a third repository file:

```sh
PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python - <<'PY'
from pathlib import Path
report = Path('docs/reports/ot-sample.md').read_text()
source = report.split('<!-- mutation-harness -->\n```python\n', 1)[1].split('\n```', 1)[0]
exec(compile(source, '<ot-sample-mutations>', 'exec'))
PY
```

Production sampling outputs, SM90 PDL synchronization and production statistical
timing remain unverified because no SM90+ device is available. The direct
gather-engram-token kernel, projection GEMM and full distributed sampler are not
claimed as covered. No network, downloads, installs or integration commands were
used. The lead must register the seven names above to resolve the gate failure.

## Reproduction appendix

<!-- mutation-harness -->
```python
import importlib
from pathlib import Path
import sys
import pytest
import tilelang.language as T

sys.path.insert(0, 'tests/server/kernels')
b = importlib.import_module('numerics.test_glue_sample')
f = importlib.import_module('numerics._fixture')
engram = importlib.import_module('tile_kernels.engram')
root = Path.cwd()
engram_path = Path(engram.__file__).parent
adapter = root / 'deepinfer/model_executor/layers/tilelang_ops'

def diagnostic(mp):
    env = f.make_env(mp)
    env.capability = (9, 0)  # Guard only; actual compiler target remains SM89.
    env.label = 'SM89 diagnostic: PDL removed in memory, not the production kernel'
    mp.setattr(T, 'pdl_sync', lambda: T.evaluate(0))
    mp.setattr(T, 'pdl_trigger', lambda: T.evaluate(0))
    return env

with pytest.MonkeyPatch.context() as mp:
    env = diagnostic(mp)
    b.test_glue_sample_greedy(env, mp)
    for vocab in (32, 264):
        b.test_glue_sample_top_k_top_p_mask(env, mp, vocab)
    for kernel in ('random_sampling', 'fused_sample'):
        for variant in (False, True):
            b.test_glue_sample_random_distribution(env, mp, kernel, variant)
    b.test_glue_sample_argmax_zero_residual(env, mp)
print('PDL-REMOVED DIAGNOSTIC: 8 passed; production SM89 sampling remains unsupported')

cases = [
    ('hash', engram_path / 'engram_hash_kernel.py',
     'vocab_sizes, offsets, image_token_mask, output)',
     'vocab_sizes, offsets + 1, image_token_mask, output)', 'engram_hash',
     lambda env, mp: b.test_glue_sample_engram_hash(env, True)),
    ('weight', engram_path / 'engram_fused_weight_kernel.py',
     'kernel(weight_hidden, weight_embed, weight_fused)',
     'kernel(weight_hidden * 0.5, weight_embed, weight_fused)', 'fused_weight',
     lambda env, mp: b.test_glue_sample_engram_fused_weight(env)),
    ('gate', root / 'deepinfer/model_executor/models/v4_modules/engram.py',
     '            self.weight_fused,', '            -self.weight_fused,', None,
     lambda env, mp: b.test_glue_sample_engram_gate(env, mp, True)),
    ('greedy', adapter / 'fused_sample.py',
     'seed_offset = 0 if tag == "default" else _MTP_SEED_OFFSET',
     'seed_offset = 17 if tag == "default" else _MTP_SEED_OFFSET', None,
     lambda env, mp: b.test_glue_sample_greedy(env, mp)),
    ('mask', adapter / 'fused_sample.py', '        transform_inputs.top_ks,',
     '        torch.full_like(transform_inputs.top_ks, -1),', None,
     lambda env, mp: b.test_glue_sample_top_k_top_p_mask(env, mp, 264)),
    ('random_distribution', adapter / 'random_sampling.py',
     'kernel(probs, seq_seeds, sample_positions, out)',
     'kernel(torch.cat((probs[:, 4:5], probs[:, 1:4], probs[:, :1], probs[:, 5:]), dim=1), seq_seeds, sample_positions, out)', None,
     lambda env, mp: b.test_glue_sample_random_distribution(env, mp, 'random_sampling', False)),
    ('fused_distribution', adapter / 'fused_sample.py',
     '        logits,\n        transform_inputs.temperatures,',
     '        torch.cat((logits[:, 4:5], logits[:, 1:4], logits[:, :1], logits[:, 5:]), dim=1),\n        transform_inputs.temperatures,', None,
     lambda env, mp: b.test_glue_sample_random_distribution(env, mp, 'fused_sample', False)),
    ('argmax', adapter / 'fused_sample.py',
     '        logits,\n        transform_inputs.temperatures,',
     '        logits.flip(1),\n        transform_inputs.temperatures,', None,
     lambda env, mp: b.test_glue_sample_argmax_zero_residual(env, mp)),
]
original_read = Path.read_text
for name, path, before, after, symbol, run in cases:
    with pytest.MonkeyPatch.context() as mp:
        env = f.make_env(mp) if name in ('hash', 'weight', 'gate') else diagnostic(mp)
        run(env, mp)
        print('BASELINE PASS:', name)
        def read(candidate, *args, **kwargs):
            source = original_read(candidate, *args, **kwargs)
            if candidate == path:
                assert before in source, (name, before)
                source = source.replace(before, after)
            return source
        mp.setattr(Path, 'read_text', read)
        if symbol:
            original = getattr(engram, symbol)
            mutated = f.definitions(mp, str(path), {symbol}, **original.__globals__.copy())
            mp.setattr(engram, symbol, getattr(mutated, symbol))
        try:
            run(env, mp)
        except AssertionError as exc:
            print('EXPECTED MUTATION FAILURE:', name, str(exc))
        else:
            raise AssertionError('mutation survived: ' + name)
print('MUTATIONS: 8 baseline passes, 8 expected failures; 3 production engram, 5 PDL-removed sampling diagnostics')
```
