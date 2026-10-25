# OT-CACHE: standalone paged KV store/load numerics

Branch `ot-cache`, starting revision `9a90ae2`. Scope:
`docs/brief-ot-cache.md` and `docs/brief-opt-tests-common.md`.

Added `tests/server/kernels/numerics/test_glue_cache.py`: two test functions,
24 parameterized cases. Both environments exit successfully with recorded skips.
The unchanged CUDA kernels cannot compile on this SM89 device because they use
PDL. The literal gate has exactly the expected missing-map-entry failure; the
lead must register the two functions below. No production/interface/map file was
edited.

## Exact test names for the lead

Add both under **Other test functions in `numerics/`** in
`docs/kernel-test-map.md`, using file
`tests/server/kernels/numerics/test_glue_cache.py`:

- `test_glue_cache_round_trip`
- `test_glue_cache_load_segments`

Both names are unique across all Python files under `tests/` (checked by AST).
They have the `numerics` marker and use the shared `env` fixture. They have no
`kernel_role` marker because these glue kernels are not `kernels.toml` options.
All added helpers are private; no production public symbol or signature changed.

## Coverage and independent references

Each function runs the following 12 cases:

| `cache_common.py` format | Page sizes | Stored values/scales |
|---|---|---|
| `V41_FORMAT` | 64, 133 | 512 E4M3 values + 16 UE8M0 scale bytes, interleaved per token |
| `V41_FP4_FORMAT` | 64, 133 | 256 packed E2M1 bytes + 32 E4M3 scale bytes, interleaved per token |
| `FP4_INDEX_KV_FORMAT` | 32, 64 | 64 packed E2M1 bytes + 4 UE8M0 scale bytes, block-wide sections |
| `FP8_FLOAT32_SF_INDEX_KV_FORMAT` | 32, 64 | 128 E4M3 bytes + one FP32 scale, block-wide sections |
| `MXFP8_INDEX_KV_FORMAT` | 32, 64 | 128 E4M3 bytes + 4 UE8M0 scale bytes, block-wide sections |
| Explicit plain BF16 `KVCacheFormat` | 64, 133 | Four 128-wide heads; exact-copy branch |

The five named descriptors cover the supported cache format list, including the
legacy FP32-scale index representation. Plain BF16 additionally covers the
store/load APIs' supported explicit unquantized layout; it is not claimed to be
one of the five inferred byte-cache formats. Tests supply explicit layouts,
including the two ambiguous 132-byte index formats.

`test_glue_cache_round_trip` uses 19 deterministic input tokens with unique,
nonmonotonic valid slots, four `-1` entries, unwritten holes, slot zero, page
boundaries and the final physical slot. It checks the entire byte backing after
store, another all-padding store and an empty store. Loads retrieve valid tokens
in reverse order plus a zero-fill segment. The BF16 input is a strided slice of a
fused KV tensor. Inputs include zero groups, tiny groups exercising FP8's amax
floor, and distinct magnitudes across scale groups.

`test_glue_cache_load_segments` fills the physical cache independently of the
store kernel, so a store/load pair cannot hide a shared addressing error. It
checks full pages, unaligned short segments, repeated source pages, reordered
destination ranges, empty ranges, `-1` zero fill, and initialized BF16 output
holes. Empty metadata must preserve supplied BF16 output. Both tests use four
pages with a nonzero storage offset, enlarged page stride, and prefix/suffix/page
gap canaries, and check that loading does not change the backing.

Adapters are loaded with the shared `definitions()` helper and bound to the real
CUDA TileLang factories. This avoids the unrelated all-backend dispatcher import;
there are no kernel doubles in the committed tests. The oracle uses independent
torch FP32 arithmetic, E4M3 casts, an E2M1 table with nearest-even ties and signed
zero, and explicit physical byte offsets. It does not call the engine's
`ref_cast_*`, `store_kv_cache_ref`, `load_paged_kv_cache_ref` or `split_kv_cache`
to construct expected output. FP4's FP32 reciprocal-multiply rounding boundary is
modeled before nearest-even conversion. Both FP8 scale representations round up
to powers of two and use the engine contract's `1e-4` amax floor.

Every numerical check calls `env.check(..., tolerance=...)`, prints the observed
scaled maximum error and uses a module-level tolerance with a reason. Exact byte
checks also assert `torch.equal`. A shared nonzero sentinel avoids the fixture's
undefined relative metric for entirely zero byte buffers, without changing the
zero-error acceptance bound.

| Comparison | Bound | Reason |
|---|---|---|
| Stored bytes, index value/scale bytes, canaries, BF16 copies | 0 | Exact storage/copy |
| Load versus independent FP32 decode | `2^-8 = 0.00390625` | One BF16 output rounding; index outputs additionally require exact bytes |
| FP8 round trip versus FP32 view of BF16 input | `2^-4 + 2^-8 = 0.06640625` | E4M3 storage and BF16 output rounding |
| FP4 round trip versus FP32 view of BF16 input | `0.25 + 2^-8 = 0.25390625` | E2M1 nearest rounding, including subnormals, and BF16 output rounding |

## Unchanged-kernel acceptance

Device: **NVIDIA GeForce RTX 4070 Ti SUPER, SM89, 16 GB**, with the fixture's
pinned SM90 profile. CUDA environment: torch `2.14.1+cu130`, TileLang `0.1.15`.
The designated venv was used read-only, with no installs/downloads. GPU runs were
serial and used only small caches.

Final commands and last lines:

```sh
.venv/bin/python -m pytest -q -m numerics -p no:cacheprovider -rs tests/server/kernels/numerics/test_glue_cache.py
# exit 0: 24 skipped, 1 warning in 0.04s

PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python -m pytest -q -s -m numerics -p no:cacheprovider -rs tests/server/kernels/numerics/test_glue_cache.py
# exit 0: 24 skipped, 77 warnings in 18.45s

.venv/bin/python scripts/check_test_uniqueness.py --worker OT-CACHE -v
# exit 1: kernel test map: 72 option rows, 28 covered, 0 pending, 44 gap; 30 numerics test functions; 1 errors

scripts/gate.sh
# exit 1: kernel test map: 72 option rows, 28 covered, 0 pending, 44 gap; 30 numerics test functions; 1 errors

.venv/bin/python -m pytest -q tests/server
# exit 1: 2 failed, 1159 passed, 248 skipped, 1 warning in 43.70s
```

The no-torch skip is:

```text
numerics need torch with CUDA; torch is not importable here (No module named 'torch')
```

All 12 store cases and all 12 independent load cases were actually submitted to
TileLang compilation. Both factories fail in
`/project/src/cuda/transform/lower_pdl.cc:44`, with:

```text
tvm.error.InternalError: Check failed: (!mutator.has_trigger_launch_ && !mutator.has_grid_sync_) is false: PDL is not supported
```

The recorded reasons name TileLang `0.1.15` and respectively `store_kv_cache` or
`load_paged_kv_cache`, and include that compiler message. The skip handler only
recognizes this `InternalError` on devices below SM90; other compiler/runtime
failures propagate. This is an out-of-scope engine/device limitation, originating
from the unconditional `T.pdl_sync()` in both CUDA kernels. It was not patched in
the repository. **There are no observed numerical errors for unchanged kernels
on this device: compilation stops before launch.**

The gate's import check passes (60 modules) and route table passes (8 routes).
Its sole checker error is:

```text
FAIL: (d) tests/server/kernels/numerics/test_glue_cache.py is not listed in docs/kernel-test-map.md
```

The full server suite was run separately because the gate stops at that error.
Its two failures are `test_registry_real_tree_has_no_errors` and
`test_registry_real_map_matches_distinct_toml_options_and_cli_count`; both assert
against the same single map error. Every other server test passes or skips.
The literal gate is **not green**; map registration is the only remaining gate
action for the lead. No interface declaration is needed.

## Supplementary data-path and mutation evidence

To exercise the assertions despite the compiler limitation, a separate process
temporarily replaced **only `tilelang.language.pdl_sync` with a no-op in memory**.
The actual CUDA stores, conversions and loads then compiled and ran. This changes
the kernels' synchronization semantics: it is supplementary evidence for this
serialized data path, **not acceptance of the unchanged kernels**, dependency
launch behavior, PDL correctness, or SM90/SM100 hardware. No such workaround is
present in the test file. All 24 cases passed in this diagnostic mode.

Observed scaled maximum errors (both page sizes gave the listed round-trip
error):

| Format | Round trip versus FP32 input | Load versus FP32 decode | All exact byte checks |
|---|---|---|---|
| `V41_FORMAT` | `3.828e-02` | `0.000e+00` | `0.000e+00` |
| `V41_FP4_FORMAT` | `1.340e-01` | `0.000e+00` | `0.000e+00` |
| `FP4_INDEX_KV_FORMAT` | `1.343e-01` | `0.000e+00` | `0.000e+00` |
| `FP8_FLOAT32_SF_INDEX_KV_FORMAT` | `3.292e-02` | `0.000e+00` | `0.000e+00` |
| `MXFP8_INDEX_KV_FORMAT` | `3.704e-02` | `0.000e+00` | `0.000e+00` |
| BF16 | `0.000e+00` | `0.000e+00` | `0.000e+00` |

Three process-local mutations of the actual adapter source were then applied
individually via `Path.read_text`, retaining the same diagnostic PDL omission:

| Mutation | Test | Observed failures | Scaled error range |
|---|---|---|---|
| Increment valid store slots modulo cache capacity | `test_glue_cache_round_trip` | 12/12 | `0.9686`–`1.0000`, byte tolerance 0 |
| Clamp store padding `-1` to slot zero | `test_glue_cache_round_trip` | 12/12 | `0.8465`–`0.9686`, byte tolerance 0 |
| Load the next physical page modulo page count | `test_glue_cache_load_segments` | 12/12 | `1.361`–`1.750`, decode tolerance `0.00390625` |

Each failure came from `env.check`'s numerical assertion, not a setup error or
skip. No mutation survived. The patches were restored on leaving their
`MonkeyPatch` context, and the final unchanged-kernel run above again reported
24 PDL compiler skips. No engine file was edited, even temporarily.

Reproducible diagnostic baseline command (exit 0):

```sh
PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python - <<'PY'
import pytest
import tilelang.language as T
from tests.server.kernels.numerics._fixture import make_env
from tests.server.kernels.numerics import test_glue_cache as cache
counts = {'pass': 0, 'error': 0}
with pytest.MonkeyPatch.context() as mp:
    env = make_env(mp)
    mp.setattr(T, 'pdl_sync', lambda: None)
    print('SUPPLEMENTARY ONLY: PDL omitted in memory; synchronization semantics changed', flush=True)
    for test in (cache.test_glue_cache_round_trip, cache.test_glue_cache_load_segments):
        for name, page in cache._CASES:
            print(f'BEGIN {test.__name__} {name} {page}', flush=True)
            try:
                test(env, mp, name, page)
            except Exception as exc:
                counts['error'] += 1
                print(f'SUPPLEMENTARY ERROR {test.__name__} {name} {page}: {type(exc).__name__}: {exc}', flush=True)
            else:
                counts['pass'] += 1
                print(f'SUPPLEMENTARY PASS {test.__name__} {name} {page}', flush=True)
print('SUPPLEMENTARY SUMMARY', counts)
PY
# SUPPLEMENTARY SUMMARY {'pass': 24, 'error': 0}
```

Reproducible mutation command (exit 0):

```sh
PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python - <<'PY'
from pathlib import Path
import pytest
import tilelang.language as T
from tests.server.kernels.numerics._fixture import ROOT, make_env
from tests.server.kernels.numerics import test_glue_cache as cache
original_read = Path.read_text
store_path = ROOT / cache._BASE / 'store_kv_cache.py'
load_path = ROOT / cache._BASE / 'load_paged_kv_cache.py'
store_call = '    store_kernel = ops.store_kv_cache_tl(layout, block_size, **kernel_kwargs)'
load_call = '    load_kernel(load_segments, kv, kv_sf, cache_value, cache_sf)'
mutations = {
    'store-slot-plus-one': (store_path, store_call,
        '    slot_mapping = torch.where(slot_mapping >= 0, (slot_mapping + 1) % (kv_cache.shape[0] * kv_cache.shape[1]), slot_mapping)\n' + store_call,
        cache.test_glue_cache_round_trip),
    'store-padding-to-zero': (store_path, store_call,
        '    slot_mapping = slot_mapping.clamp_min(0)\n' + store_call,
        cache.test_glue_cache_round_trip),
    'load-next-page': (load_path, load_call,
        '    load_segments = load_segments.clone()\n    load_segments[:, 0] = torch.where(load_segments[:, 0] >= 0, (load_segments[:, 0] + 1) % kv_cache.shape[0], load_segments[:, 0])\n' + load_call,
        cache.test_glue_cache_load_segments),
}
counts = {}
print('SUPPLEMENTARY MUTATIONS ONLY: T.pdl_sync omitted; source replacement is process-local', flush=True)
for label, (path, before, after, test) in mutations.items():
    failures = 0
    def read(self, *args, **kwargs):
        source = original_read(self, *args, **kwargs)
        if self == path:
            assert source.count(before) == 1
            return source.replace(before, after)
        return source
    with pytest.MonkeyPatch.context() as mp:
        env = make_env(mp)
        mp.setattr(T, 'pdl_sync', lambda: None)
        mp.setattr(Path, 'read_text', read)
        for name, page in cache._CASES:
            try:
                test(env, mp, name, page)
            except AssertionError as exc:
                assert 'scaled max error' in str(exc), f'unexpected assertion: {exc}'
                failures += 1
                print(f'EXPECTED FAILURE {label} {name} page={page}: {exc}', flush=True)
            else:
                raise AssertionError(f'MUTATION SURVIVED: {label} {name} {page}')
    counts[label] = failures
print('MUTATION SUMMARY', counts)
assert counts == {key: 12 for key in mutations}
PY
# MUTATION SUMMARY {'store-slot-plus-one': 12, 'store-padding-to-zero': 12, 'load-next-page': 12}
```

Actual unchanged-kernel numerical accuracy, synchronization behavior and device
execution on SM90/SM100 remain unverified. The committed tests retain the real
PDL operations and will attempt them on a supporting device. No pushes, merges,
network operations, dependency installs or changes outside the two owned files
were made.
