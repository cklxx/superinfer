# BOOT-ENG report: SM90 Engram layers for the real DeepSeek-V4.1 checkpoint

Branch `boot-eng`, based on `ac05d76`. Before this branch, `build_profile("sm90", checkpoint=<deepseek_v4_1 config>)`
raised `MissingCapability: ... SM90 Engram weight conversion is unsupported`. On this branch it resolves to
`fp8 / packed_scales=False / granularity=128`, and SM100 does not change.

## Lead facts checked against the source

- The real config has `engram_layer_ids [1, 14]`, `engram_head_dim 256` and `engram_n_heads 8`. It has 3 n-gram
  tables of `engram_vocab_size 16M`, so a layer holds about 384M rows × 256 E4M3 bytes.
- DeepEP (`/tmp/deepep.5rGP`) defines `sf_pack_t` as `union { float fp32; int ue8m0x4; }` (`common/compiled.cuh:59`).
  `write` checks `sf.element_size() == sizeof(sf_pack_t)` and `num_packs == num_sf_packs`. `fetch` allocates the
  fetched scale with `sf_dtype` taken from the written tensor, laid out TMA-aligned column-major
  (`align(num_tokens, 4)`). Its own FP8 test writes FP32 1×128 scales with `num_sf_packs = ceil_div(hidden, 128)`.
  All of this matches the lead's facts.
- SM90 `apply_weight_fp8` asserts `x[1].dtype == gemm_sf_type` (FP32 when `packed_scales` is false) and uses
  `recipe=(1, 128, 128)`. On SM90 the fetched FP32 [tokens, 24·2] scale for K = 6144 meets both.

## Changes (`git diff --stat ac05d76`)

```
 deepinfer/hugging_face/weights.py                  |  28 ++-
 .../model_executor/models/v4_modules/containers.py |   4 +-
 .../model_executor/models/v4_modules/engram.py     |  13 +-
 deepinfer/platform.py                              |   5 +-
 docs/CHANGE-REQUESTS.md                            |   3 +
 tests/server/ortho/test_axes.py                    |  13 +-
 tests/server/sm90/test_engram.py                   | 228 +++++++++++++++++++++
 tests/server/sm90/test_profile.py                  |   2 +-
```

- `platform.py` `resolve_precision`: the Engram refusal is gone, with no new boolean. `engram_head_dim` joins the
  divisible-by-128 check that SM90 already applies to `hidden_size` and the other widths. A table row must hold
  whole 1×128 blocks.
- `weights.py`: adds `requantize_engram_rows(weight, scale, granularity)`. It is
  `dequantize_checkpoint_weight(..., block=(1, 32))` followed by the existing power-of-two `quantize_sm90_weight(...,
  (1, granularity))`, so no second scale helper. `_load_engram_tables` uses it per chunk when
  `precision.packed_scales` is false. Conversion chunks are budgeted in FP32 bytes (4× fewer rows). The packed (SM100)
  chunk statements are unchanged. Alignment rows still get zero weights and unit scale.
- `engram.py`: `gather_sf` skips `_pack_ue8m0_to_int` without packed scales. `EngramRuntime.allocate` uses
  `num_sf_packs = n_embed_per_head // granularity` (2 for width 256, the same count as SM100's 8 groups / 4). The
  SM100 branch is byte-for-byte the old one. This file has the one `TODO(h200)`.
- `containers.py` `prepare_meta_fp8`: the Engram width assertion is `4 * block` with packed scales and `block`
  otherwise.
- `kernels.toml`: unchanged. `tile_kernels.engram` on SM90 stays `TODO(research)`.
- `CHANGE-REQUESTS.md`: two BOOT-ENG lines were appended, for `engram.py` and `containers.py`.

## Requantization error (measured, CPU torch 2.14)

Inputs: every finite E4M3 code at random, HF UE8M0 group exponents drawn independently per 1×32 group. Error is
`|requantized − source|` after both are dequantized.

| per-group exponent spread | max error / 128-block amax | relative L2 | elements changed |
|---|---|---|---|
| 0 (groups share one exponent) | 0 (exact) | 0 | 0 % |
| ±1 | 4.069e-6 | 2.66e-6 | 4.7 % |
| ±4 | 4.069e-6 | 4.65e-6 | 16.3 % |
| ±12 | 4.069e-6 | 4.70e-6 | 43.2 % |

- **Measured max relative error: 4.069e-6 of the 128-block absolute maximum.** The analytic bound is
  2⁻¹⁰ / 224 ≈ 4.36e-6. Only elements that fall below the E4M3 normal range of the new block scale move, by at most
  half a subnormal step (2⁻¹⁰ · new scale). Every element still in the normal range is exact.
- Element by element, a value that was already tiny can flush to zero (elementwise relative error 1.0). These
  elements are below 2⁻⁶ of the new scale, i.e. below 1/14336 of the block max.
- The uniform-code input above is a worst case. Real table distributions are unmeasured.

## Tests

On old code each test ran in a temporary worktree at `ac05d76` with this branch's tests applied, then the worktree
was removed. Failure lines from that run:

| test node id | failure on old code |
|---|---|
| `tests/server/sm90/test_engram.py::test_real_checkpoint_resolves_on_sm90_and_sm100_is_unchanged` | `deepinfer/platform.py:274: deepinfer.platform.MissingCapability: sm90 lacks capability 'fp4_mma': SM90 Engram weight conversion is unsupported; use an Engram-free checkpoint or SM100` |
| `tests/server/sm90/test_engram.py::test_sm100_engram_branches_are_untouched` | `test_engram.py:47: AssertionError: assert '_pack_ue8m0_to_int(self.sf) if PLATFORM.profile.precision.packed_scales else self.sf' in 'def gather_sf(self) ...` |
| `tests/server/sm90/test_engram.py::test_requant_is_exact_when_groups_share_an_exponent` | `test_engram.py:96: AttributeError: module 'deepinfer.hugging_face.weights' has no attribute 'requantize_engram_rows'` |
| `tests/server/sm90/test_engram.py::test_requant_error_is_bounded_by_half_a_subnormal_step` | `test_engram.py:107: AttributeError: ... no attribute 'requantize_engram_rows'` |
| `tests/server/sm90/test_engram.py::test_requant_zero_rows_and_finite_checks` | `test_engram.py:125: AttributeError: ... no attribute 'requantize_engram_rows'` |
| `tests/server/sm90/test_engram.py::test_table_loader_converts_on_sm90_and_keeps_sm100_bytes[sm90]` | `torch/utils/_device.py:122: RuntimeError: The size of tensor a (2) must match the size of tensor b (8) at non-singleton dimension 1` |
| `tests/server/sm90/test_engram.py::test_gather_sf_and_allocate_follow_precision[sm90-float32-2]` | `deepinfer/model_executor/models/v4_modules/engram.py:29: AssertionError` (`_pack_ue8m0_to_int` rejects FP32 1×128 scales) |
| `tests/server/sm90/test_engram.py::test_prepare_meta_fp8_sizes_engram_scales_from_precision[sm90-sf_shape1]` | `deepinfer/model_executor/models/v4_modules/containers.py:126: AssertionError` |
| `tests/server/sm90/test_profile.py::test_layout_refusal[engram_head_dim-96-engram_head_dim divisible by 128]` (replaces the `engram_layer_ids` case) | `test_profile.py:97: Failed: DID NOT RAISE <class 'ValueError'>` |
| `tests/server/ortho/test_axes.py::test_sm90_engram_is_a_precision_conversion_not_a_refusal` | `deepinfer/platform.py:274: deepinfer.platform.MissingCapability: ... SM90 Engram weight conversion is unsupported ...` |

- The SM100 parametrizations (`[sm100]`, `[sm100-int32-2]`, `[sm100-sf_shape0]`) pass on old and new code. They pin
  that SM100 stays the same.
- `tests/server/ortho/test_axes.py::test_missing_fp4_capability_is_named[True|False]` was changed to the new truth:
  `expert_dtype="fp4"` on SM90 is refused with or without Engram. It also passes on old code, because it is a
  rewritten refusal test, not a fix test.

## Acceptance

- `PYTHON=/home/ckl/projects/superinfer/.venv/bin/python bash scripts/gate.sh` → exit 0, tail
  `728 passed, 81 skipped, 1 warning in 24.97s`.
- `$TORCH_PY -m pytest -p no:cacheprovider -q tests/server/sm90 tests/server/ortho` → exit 0, tail
  `172 passed, 1 warning in 2.02s`, with 0 skips (so 0 in `test_engram.py`).
- Under the no-torch `$PYTHON`, the two profile and AST tests in `test_engram.py` run, and the 9 torch tests skip
  through `importorskip`.

## Not done: needs an H200

Everything here is unverified on H200. The remaining check is the `TODO(h200)` in `engram.py`: run vendor/DeepEP
`tests/engram/test_engram.py --use-fp8` on 8×H200, then compare the Engram layer output (FP32 1×128 fetched scales
into SM90 `fp8_fp4_gemm_nt`, recipe (1,128,128)) against the BF16 reference. The DeepEP fetch, the DeepGEMM
consumption of the fetched column-major FP32 scales, and a full-size load were not run here: no GPU, no
checkpoint. Load time for converting about 98 GB per layer is also unmeasured. Conversion runs on the scale's
device, which is the Engram host device (CPU) in `deepseek.py`.

## Incident

All worktrees share one `refs/stash`. My `git stash push/pop` to prove failures on old code ran in the same second
as BOOT-API's and swapped the two stashes. I restored my tree from my own stash commit `ffa75bc` and dropped the
BOOT-API edits that had landed here after checking they were byte-identical to `e556de4`. I told the lead, who
confirmed that BOOT-API is intact. Later I ran one more `git stash` by mistake inside a lint command. I restored that entry by its hash (`536ad19`, `WIP on boot-eng`) and dropped it only after checking it was still `stash@{0}`; nothing of anyone else's was involved. Later proofs used a temporary detached worktree instead.
