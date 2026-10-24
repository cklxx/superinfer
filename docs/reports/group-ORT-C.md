# ORT-C: consumer migration and legacy profile removal

Worktree: `/home/ckl/projects/superinfer-wt/ORT-C`, branch `ort-c`.
No installation, push, merge, rebase, pull, or cherry-pick. No main-checkout edits.
CPU validation only; no GPU correctness or performance claim.

## Implementation

All 13 engine consumers use the appropriate `Profile` axis. `resolve_checkpoint`
rebuilds from the current profile's platform name, reads the expert override only
without `fp4_mma`, and returns the new shared `Profile`. GEMM scale storage reads
`Precision.packed_scales`.

H200 profiles resolve ordered kernel choices and fallbacks from the canonical table,
filtering declared expert-parallel facts and skipping roles with no matching options.
Only deployment facts remain in the family-keyed dictionary. Importing the module
keeps deepinfer unloaded; the engine imports occur inside `profile_for`.

Drift test 1 now AST-checks engine kernel role reads/selections, equality/inequality
kernel literals in either operand position, suffix matches, and runtime capability
names against `load_kernel_table`. It rejects table implementation literals in h200.py.
The existing native import/name checks and the other table tests remain intact.

SM90 fixtures inject `Profile` and read its axes. All 30 parametrization decorators
were compared by exact source text against `main`: byte-identical. Expected outputs,
numbers, and kernel names remain unchanged except the requested precision-log literal.
The SM100 log line was compared against `main` and is byte-identical.

## Equivalence arguments for nontrivial mappings

- `linear.py:170` and `mlp.py:126`: the old conditional yielded weight blocks
  `(1, 32)` on SM100/Ascend and `(128, 128)` on SM90. These are exactly
  `precision.weight_block`; the activation recipe and FP4 column special case stay.
- `mlp.py:187-191`: the preceding assertion limits MMA to the same three valid
  values as the removed redundant membership condition. The table selects mega
  only for supported MMA and an NVL-local expert group; nonlocal selection returns
  a grouped kernel whose name does not end in `mega_moe`.
- `attn.py:126,203`: `torch_bf16_einsum` is selected exactly on SM90, where the
  old conversion flag selected the portable absorb path. SM100 selects FP8 output
  and Ascend BF16 output through DeepGEMM.
- `attn.py:160`: the `fp8_einsum_fp8_out` table option requires SM100 and granularity
  32, exactly the old fused-attention/32 conjunction. The clamp guard remains.
- `index_attn.py:164` versus dtype/format kwargs: cache allocation reads `cache.index_kv`;
  query/K formats read `precision.index_dtype`. Their equality is the declared
  cache-to-precision crossing in `docs/ortho.md`, rather than a kernel shortcut.
- `index_attn.py:386`: the table selects `torch_candidate_mqa_logits` exactly for
  the non-MX index dtype. `:477,525` pass page size and candidate presence explicitly;
  FP8 uses the paged kernel only for page 64 without candidates, as before.
- `index_attn.py:358,412`: `cuda_runtime` is present on both CUDA platforms and absent
  on Ascend, preserving the prior unaligned-K option without a platform-name test.
  Other runtime guards in indexer, MLP and Engram use the same capability.
- `config.py:253-297`: expert allocation reads precision, whereas sparse main KV
  reads cache. SM90 forces FP8 cache independently of FP8/BF16 experts; SM100/Ascend
  retain the checkpoint's sparse-KV flag, defaulting to FP4.
- `model_metadata_utils.py:65` and `cache_engine.py:78`: both consume the cache axis;
  the byte formulas remain `d//2 + d//32` for FP4 and `d + 4` for FP8.
- `deepseek.py:460-461`: the logging guard retains dequant-on-load behavior, but the
  diagnostic prints the three independent axes. The SM100 else line is unchanged.
- `weights.py`, `loading.py`: conversion and source-block decisions remain precision
  decisions; expert allocation still uses the same FP8/BF16 targets and scale layout.
- `h200.py`: table ordering supplies the existing implementation/fallback ordering.
  GLM EP false/true and Kimi parity plus existing H200 profile tests remain unchanged.

ORT-A's legacy parity inventory passed during migration: it covers all three platforms,
FP8/BF16 expert flags, checkpoint scale inventories, sparse-KV flags, MMA/NVL facts,
page/candidate facts and cache-byte formulas. No clean axis is impossible in an engine
consumer; the only scope conflict found is in the transition tests described below.

## Test evidence so far

| Scope | Before edits | Migration focused check |
|---|---|---|
| Shared venv, SM90 + ortho + kernels + models | 339 passed, 69 skipped | pending complete ortho migration |
| CPU torch, full `tests/server`, no cache provider | 924 passed, 3 skipped | pending complete ortho migration |
| Shared venv, SM90 + kernels + models + legacy parity | not separately run | 277 passed, 66 skipped |
| CPU torch, same focused scope, no cache provider | not separately run | 343 passed |

Every completed focused check above exited 0 and emitted the existing Starlette/AnyIO
warning. Legacy parity contributes 131 cases and is still present at this migration stage.

## Scope conflict requiring clarification

`tests/server/ortho/test_axes.py:13,28` imports the API required to be deleted;
`:285,296-297` injects the old object and asserts the old checkpoint return.
`tests/server/ortho/test_selectors.py:14` reads the old attribute. The former is
explicitly hands off and the latter is unowned. Asked for authorization to migrate
only these fixtures/assertions, preserving parametrizations and coverage.

The first gate run after migration exited **1**, solely on the four parameter cases
of `test_checkpoint_refreshes_both_profiles_and_preserves_old_return`:

```text
FAILED tests/server/ortho/test_axes.py::test_checkpoint_refreshes_both_profiles_and_preserves_old_return[sm100-None]
FAILED tests/server/ortho/test_axes.py::test_checkpoint_refreshes_both_profiles_and_preserves_old_return[sm90-None]
FAILED tests/server/ortho/test_axes.py::test_checkpoint_refreshes_both_profiles_and_preserves_old_return[sm90-bf16]
FAILED tests/server/ortho/test_axes.py::test_checkpoint_refreshes_both_profiles_and_preserves_old_return[ascend-None]
4 failed, 851 passed, 72 skipped, 1 warning in 25.04s
```

No kernel-table changes or frozen-seam changes are needed. No change request has
been written. Final acceptance, deletion, commits, and final diff statistics remain
pending this scope clarification.

## Completion by the lead (2026-10-25)

The worker stopped before committing and asked for authorization on the transition tests. The lead authorized it,
since the conflict came from the lead's brief, and finished the remaining steps in this worktree:

- `tests/server/ortho/test_axes.py`: replaced `test_checkpoint_refreshes_both_profiles_and_preserves_old_return` with
  `test_checkpoint_rebuilds_profile_on_the_same_platform` (same 4 parametrizations; asserts the returned value
  `is platform.profile` and equals `build_profile(...)`) and dropped the `resolve_precision_profile` import.
  `tests/server/ortho/test_selectors.py:14` now asserts only `profile.platform.name`.
- Commit 1 (migration, old API present): gate 855 passed / 72 skipped; CPU-torch `tests/server` 924 passed / 3 skipped,
  including ORT-A's 131 parity cases.
- Commit 2 (deletion): removed `PrecisionProfile`, `resolve_precision_profile`, the `precision_profile` property and the
  `PlatformGPU` assignment, plus `tests/server/ortho/test_parity.py`.
- Acceptance on commit 2: gate 724 passed / 72 skipped; focused 208 passed / 69 skipped; CPU-torch `tests/server`
  793 passed / 3 skipped. The 131 fewer cases are exactly the deleted parity test. Both greps are clean once the pattern is
  anchored on the attribute dot (`\.kernel_names\(` etc.). The brief's unanchored `kernel_names\(` also matched
  `code_kernel_names(` and a test function name, a defect in the brief's grep, not in the code.
