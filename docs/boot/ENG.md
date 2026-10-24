# Worker brief — BOOT-ENG: serve the real DeepSeek-V4.1 checkpoint's Engram layers on SM90

Branch `boot-eng`, cut from `main` at `b194c8c`. Read `docs/boot/common.md` first, then
`docs/verify/V2.md` (the "SM90 Engram weight conversion" rows), `docs/ortho.md`, `deepinfer/platform.py`,
`deepinfer/hugging_face/config.py` (`_build_engram`), `deepinfer/hugging_face/weights.py`
(`_load_engram_tables`), `deepinfer/model_executor/models/v4_modules/{engram.py,engram_parameters.py,containers.py}`
(`prepare_meta_fp8`), `deepinfer/model_executor/layers/linear.py` (`apply_weight_fp8`).

## Why this is the critical path

The real checkpoint, `tests/server/models/checkpoints/deepseek_v4_1/config.json` (revision
`1bae0e10`), has `engram_layer_ids: [1, 14]`. Today `resolve_precision` refuses every SM90 checkpoint
with Engram layers (`platform.py` ~line 273), so DeepSeek-V4.1-Flash cannot start on an H200 at all:

    build_profile("sm90", checkpoint=<real config>)  ->  MissingCapability: ... SM90 Engram weight conversion is unsupported

## Facts the lead established (verify them, do not take them on trust)

- Each Engram layer table is ~384M rows × 256 FP8 E4M3 bytes (~98 GB), with HF per-row UE8M0 scales
  in 1×32 groups (8 per row). BF16 tables (~197 GB/layer) do not fit 8×H200 next to FP8 experts,
  so the SM90 path must keep the table in FP8.
- DeepEP's `EngramBuffer` (pinned `vendor/DeepEP` `f6aa38fe`; source fetched read-only at
  `/tmp/deepep.5rGP`, see `csrc/buffers/engram.hpp` lines 110–245 and `tests/engram/test_engram.py`)
  stores scale factors as opaque 4-byte packs, `num_sf_packs` per row. The fetched scale tensor keeps
  the dtype that was written (`sf_dtype = sfs->front().scalar_type()`) and is returned
  TMA-aligned column-major. DeepEP's own FP8 test writes FP32 scales at 1×128 (`num_sf_packs = hidden/128`).
- On SM100, deepinfer writes 4 packed UE8M0 bytes per int32: 256/32/4 = 2 packs per row.
  On SM90, FP32 1×128 scales are also 256/128 = 2 packs per row: the buffer size is identical.
- SM90 `apply_weight_fp8` requires `x[1].dtype == PLATFORM.gemm_sf_type` (FP32 on SM90) and uses
  `recipe=(1, 128, 128)` — exactly what a FP32 1×128 column-major activation scale satisfies.
- `prepare_meta_fp8` already sizes the Engram `sf` as `[rows, dim // granularity]` FP32 (2 per row on
  SM90) but asserts `dim % (4 * block) == 0`, which fails for dim 256, block 128.

## Your job

1. Lift the SM90 Engram refusal in `resolve_precision`. No new boolean: the conversion is decided by the
   existing `Precision` fields (`packed_scales`, `granularity`). Update the refusal tests that
   encoded the old behaviour (`tests/server/ortho/test_axes.py` `test_missing_fp4_capability_is_named`,
   `tests/server/sm90/test_profile.py` the `engram_layer_ids` case) to the new truth.
2. Load-time conversion in `deepinfer/hugging_face/weights.py`: when the precision is not packed /
   granularity 128, requantize each row's 1×32 UE8M0 groups into 1×128 FP32 groups while reading
   chunks: dequantize the four 32-groups, take the 128-block max, choose the power-of-two scale that
   SM90 DeepGEMM casts use elsewhere in `weights.py` (reuse that helper; do not write a second one),
   re-encode E4M3. Write a pure-torch helper and unit-test it: exact round-trip when all four groups
   share an exponent, bounded error otherwise (state the measured max relative error), zero rows,
   alignment rows (zero weights, unit scale), finite checks. SM100 path byte-identical.
3. `engram.py` `gather_sf` / `EngramRuntime.allocate`: on non-packed precision, gather the FP32
   scales unpacked (no `_pack_ue8m0_to_int`) and compute `num_sf_packs` from the precision, so the
   SM100 count is unchanged. `containers.py` `prepare_meta_fp8`: the divisibility assertion follows the
   precision (`4 * 32` packed, `granularity` otherwise). These two files are outside D-19: append one
   line each to `docs/CHANGE-REQUESTS.md` ("BOOT-ENG: … profile-gated, SM100 unchanged") — the lead approves.
4. Tests in `tests/server/sm90/test_engram.py`: torch tests skip without torch
   (`pytest.importorskip("torch")`) and must pass under `$TORCH_PY`; the profile test runs without torch:
   `build_profile("sm90", checkpoint=<real config>)` resolves, and `build_profile("sm100", …)` is unchanged.
   Add an AST/static test like the existing ones in `tests/server/sm90/test_selectors.py` proving the SM100
   Engram branch is untouched.
5. Record in `deepinfer/kernels.toml` nothing new unless a kernel changes; `tile_kernels.engram` on SM90
   stays `TODO(research)`. Add one `TODO(h200)` in `engram.py`: "run vendor/DeepEP tests/engram/test_engram.py
   --use-fp8 on 8×H200 and compare Engram layer output against the BF16 reference" — and nothing else.

## Owned paths

`deepinfer/platform.py` (resolve_precision Engram branch only), `deepinfer/hugging_face/weights.py`,
`deepinfer/hugging_face/config.py`, `deepinfer/model_executor/models/v4_modules/engram.py`,
`deepinfer/model_executor/models/v4_modules/containers.py` (prepare_meta_fp8 only),
`docs/CHANGE-REQUESTS.md` (append), `tests/server/sm90/`, `tests/server/ortho/test_axes.py` (the Engram case only).

## Acceptance

`PYTHON=$PYTHON scripts/gate.sh` green; `$TORCH_PY -m pytest -p no:cacheprovider -q tests/server/sm90 tests/server/ortho`
green with 0 skips in `test_engram.py`. Report: `docs/reports/boot-ENG.md`, including the measured
requantization error and the exact remaining H200 check.
