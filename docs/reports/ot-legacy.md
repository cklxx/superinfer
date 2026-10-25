# OT-LEGACY: explicit legacy index options

Completed on 2026-10-25 on branch `ot-legacy`, based on
`9a90ae2d42dd5881e2162f683f68e33c4c9b5f45`. The CUDA tests pass or record an
architecture skip. The gate has exactly the expected stale map-row error described below.

`test_candidate_index` now explicitly runs both mapped options. `test_decode_index`
explicitly runs all four mapped options: torch and Triton each use the original four
page/candidate cases; DeepGEMM dense uses page64 without candidates, and DeepGEMM
plus candidate gather uses page64 with candidates. These are the supported non-MX
combinations in `deepinfer/kernels.toml`. Each parameter has a `kernel_role` marker
and an option-specific ID. Missing Triton and unsupported FP8 E4M3 architectures
use recorded `skip()` calls. Triton's E4M3 input type requires SM89+ even for the
candidate kernel that upcasts before its dot product.

The engine adapter, float32 reference, deterministic inputs, invalid-column checks,
and `_fixture.py` tolerances are unchanged. The only new helper is private
(`_require_triton`); no production interface declaration is needed. All three
retained test function names are unique under `tests/`.

## Absorb decision and lead-owned cleanup

`rg -n 'torch_bf16_einsum' deepinfer/` returned no matches (exit 1).
`V4AttentionBase._wv_and_o_proj` now calls `deep_gemm.fp8_einsum`
(`deepinfer/model_executor/models/v4_modules/attn.py:236`). The live options,
`fp8_einsum_fp8_out` and `fp8_einsum_bf16_out`, already belong to OPT-E's tests.
Deleted `tests/server/kernels/numerics/test_absorb_einsum.py` as instructed.

The lead must remove its stale entry from the **Other test functions in `numerics/`**
table at `docs/kernel-test-map.md:149`. This is the sole checker/gate error:

```text
FAIL: (d) map lists tests/server/kernels/numerics/test_absorb_einsum.py::test_absorb_einsum, which does not exist
kernel test map: 72 option rows, 28 covered, 0 pending, 44 gap; 27 numerics test functions; 1 errors
```

The same row causes both server-suite failures:

- `tests/server/kernels/test_registry.py::test_registry_real_tree_has_no_errors`
- `tests/server/kernels/test_registry.py::test_registry_real_map_matches_distinct_toml_options_and_cli_count`

No map, fixture, engine, vendor, environment, or other worker file was edited.
The dead absorb tolerance remains in the read-only shared fixture.

## Observed CUDA errors

Device: NVIDIA GeForce RTX 4070 Ti SUPER, SM89, using the fixture's SM90 profile.
Read-only CUDA venv: `/home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu`;
torch `2.14.1+cu130`, Triton `3.8.0`; `deep_gemm` is absent.
Runs were small and serial on the shared GPU.

Metric: `max(abs(candidate - reference)) / max(abs(reference))`, printed by
`env.check`. Candidate and decode torch bounds are `1e-5` for float32 reduction
order; candidate Triton uses the same bound for exact FP8-to-FP16 upcasts; paged
Triton keeps `1e-3` for FP8 MMA accumulation. DeepGEMM keeps `1e-2`. The one-line
justifications remain in `_fixture.py`.

| Role | Explicit option | Case | Observed error | Tolerance / result |
| --- | --- | --- | ---: | --- |
| candidate_index | `torch_candidate_mqa_logits` | q=20, kv=512, candidates=10x16, unaligned starts | 3.358243439872935e-07 | 1e-5, pass |
| candidate_index | `triton_candidate_mqa_logits` | q=20, kv=512, candidates=10x16, unaligned starts | 3.358243439872935e-07 | 1e-5, pass |
| decode_index | `torch_candidate_mqa_logits` | page64, dense | 2.897603334330109e-07 | 1e-5, pass |
| decode_index | `torch_candidate_mqa_logits` | page64, candidates=12x16 | 2.897603334330109e-07 | 1e-5, pass |
| decode_index | `torch_candidate_mqa_logits` | page32, dense | 2.0638612325750776e-07 | 1e-5, pass |
| decode_index | `torch_candidate_mqa_logits` | page128, candidates=12x16 | 1.9616675769894038e-07 | 1e-5, pass |
| decode_index | `triton_paged_mqa_logits` | page64, dense | 1.6648723258018828e-04 | 1e-3, pass |
| decode_index | `triton_paged_mqa_logits` | page64, candidates=12x16 | 1.6648723258018828e-04 | 1e-3, pass |
| decode_index | `triton_paged_mqa_logits` | page32, dense | 1.4178726667790783e-04 | 1e-3, pass |
| decode_index | `triton_paged_mqa_logits` | page128, candidates=12x16 | 1.9832459203362874e-04 | 1e-3, pass |
| decode_index | `fp8_fp4_paged_mqa_logits` | page64, dense | unmeasured | skip: deep_gemm kernels need SM90+ |
| decode_index | `fp8_paged_mqa_logits+candidate_gather` | page64, candidates=12x16 | unmeasured | skip: deep_gemm kernels need SM90+ |
| index (unchanged) | `fp8_fp4_mqa_logits(non-MX)` | dense prefill | unmeasured | skip: deep_gemm kernels need SM90+ |

Decode uses batch 6 and shuffled physical page tables. Lengths are
`[319, 310, 301, 292, 283, 274]` for page64,
`[159, 150, 141, 132, 123, 114]` for page32, and
`[639, 630, 621, 612, 603, 594]` for page128.

## Commands and last lines

All commands ran from this worktree root.

```bash
.venv/bin/python -m pytest -q -m numerics -p no:cacheprovider -rs tests/server/kernels/numerics/test_index.py
```

Exit 0: `13 skipped, 1 warning in 0.03s`. Every case reports
`numerics need torch with CUDA; torch is not importable here (No module named 'torch')`.

```bash
PYTHONPATH=$PWD KERNEL_NUMERICS_OUT=/tmp/ot-legacy-cuda-final.jsonl /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python -m pytest -q -s -m numerics -p no:cacheprovider -rs tests/server/kernels/numerics/test_index.py
```

Exit 0: `10 passed, 3 skipped, 1 warning in 1.99s`. This final run used the restored,
unmutated adapter and final skip helper. Earlier clean runs gave the same errors
and `10 passed, 3 skipped` (2.16s and 2.29s).

```bash
.venv/bin/python scripts/check_test_uniqueness.py --worker OT-LEGACY -v
scripts/gate.sh
```

Both exit 1 with the exact map summary quoted above. The gate first successfully
prints `imported 60 modules` and `8 routes`, then stops at the stale absorb row;
it does not reach pytest. The brief explicitly assigns that row's removal to the lead.

```bash
.venv/bin/python -m pytest -q tests/server
```

Exit 1: `2 failed, 1159 passed, 230 skipped, 1 warning in 42.26s`.
Only the two registry failures listed above occurred; interface checks passed.
An earlier run had identical counts in 41.71s; the suite was repeated after
restoring the test file used in the baseline mutation comparison.

`git diff --check` exited 0 with no output. An AST scan of `test_*.py`
recursively under `tests/` found one definition each of `test_index`,
`test_candidate_index`, and `test_decode_index`, and no `test_absorb_einsum`.

## Fails-on-broken-code evidence

Locally doubled the key scale inside the engine's `_torch_candidate_mqa_chunk`:
`keys = keys * sf[..., None]` became `keys = keys * (2.0 * sf[..., None])`.
The mutation recompiles that actual engine function **in memory**, after the
test loads it with `definitions()`. This respects engine-file ownership while
mutating the covered fallback. No reference, tolerance, or Triton code was mutated.

The baseline test file from `9a90ae2d42dd5881e2162f683f68e33c4c9b5f45` still passed:
`4 passed, 1 skipped, 1 deselected, 1 warning in 1.84s` (exit 0).
It selected Triton for all runnable cases and never invoked the broken fallback.

The new tests failed every torch case:

| Torch case | Mutated observed error | Bound |
| --- | ---: | ---: |
| candidate_index | 1.0000001343297376 | 1e-5 |
| decode_index, page64 dense | 0.9999997681917333 | 1e-5 |
| decode_index, page64 candidates | 0.9999997681917333 | 1e-5 |
| decode_index, page32 dense | 1.0000004127722466 | 1e-5 |
| decode_index, page128 candidates | 1.0000001307778386 | 1e-5 |

Last line: `5 failed, 5 passed, 2 skipped, 1 deselected, 1 warning in 2.01s`
(expected exit 1). The five Triton cases stayed green as controls. This is a
deliberate mutation experiment, not a claim that historical engine code was wrong.

The command used was the following. At execution `HEAD` was the baseline hash
above; substitute that hash for `HEAD` when reproducing after this commit.
It temporarily swaps only the owned test file, restores it in `finally`, and each
mutation disappears with its subprocess. Local JSONL/log artifacts are under `/tmp`.

```bash
PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python - <<'PY'
import os
from pathlib import Path
import subprocess
import sys

path = Path('tests/server/kernels/numerics/test_index.py')
updated = path.read_text()
original = subprocess.check_output(['git', 'show', f'HEAD:{path}'], text=True)
harness = r'''
import inspect
import pytest

class _MutateFallback:
    def pytest_collection_modifyitems(self, items):
        module = items[0].module
        load = module.index_module
        def mutated_index_module(env, monkeypatch):
            adapter = load(env, monkeypatch)
            source = inspect.getsource(adapter._torch_candidate_mqa_chunk)
            old = "keys = keys * sf[..., None]"
            assert source.count(old) == 1
            source = source.replace(old, "keys = keys * (2.0 * sf[..., None])")
            exec(compile("from __future__ import annotations\n" + source,
                         "<ot-legacy-doubled-key-scale>", "exec"), adapter.__dict__)
            return adapter
        module.index_module = mutated_index_module

raise SystemExit(pytest.main([
    '-q', '-s', '-m', 'numerics', '-p', 'no:cacheprovider', '-rs', '--tb=short',
    'tests/server/kernels/numerics/test_index.py',
    '-k', 'test_candidate_index or test_decode_index',
], plugins=[_MutateFallback()]))
'''
try:
    for label, source, expected in [('old-tests', original, 0), ('new-tests', updated, 1)]:
        path.write_text(source)
        env = dict(os.environ, KERNEL_NUMERICS_OUT=f'/tmp/ot-legacy-mutation-{label}.jsonl')
        result = subprocess.run([sys.executable, '-c', harness], env=env, text=True, capture_output=True)
        output = result.stdout + result.stderr
        Path(f'/tmp/ot-legacy-mutation-{label}.log').write_text(output)
        print(f'=== doubled key scale with {label}: exit {result.returncode} (expected {expected}) ===')
        print(output)
        assert result.returncode == expected
finally:
    path.write_text(updated)
PY
```

## Optional-environment checks and remaining limits

The following helper check ran without torch or CUDA. It simulates missing Triton
and SM80 separately for both options; it does not claim device coverage on SM80.

```bash
.venv/bin/python - <<'PY'
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from tests.server.kernels.numerics import test_index

for row, kernel in [('candidate_index', 'triton_candidate_mqa_logits'), ('decode_index', 'triton_paged_mqa_logits')]:
    for capability, error, reason in [((8, 9), ImportError('simulated missing Triton'), 'Triton is not importable'), ((8, 0), None, 'Triton FP8 E4M3 inputs need SM89+')]:
        env = SimpleNamespace(capability=capability, label=f'simulated sm{capability[0]}{capability[1]}')
        with patch.object(test_index.importlib, 'import_module', side_effect=error):
            with pytest.raises(pytest.skip.Exception, match=reason.replace('+', r'\+')):
                test_index._require_triton(env, row, kernel)
        print(f'{row}/{kernel}: recorded skip for {reason}')
print('4 optional-package/architecture skip checks passed (simulated)')
PY
```

Exit 0: `4 optional-package/architecture skip checks passed (simulated)`.

The real DeepGEMM dense and dense-plus-gather paths, and their mutation sensitivity,
remain unverified: this device is SM89 and the CUDA venv has no DeepGEMM. They are
now explicit, recorded skips, ready for an SM90+ run with that package. The shared
venv establishes clean missing-torch skips only. No network access, installations,
push, or merge was performed.
