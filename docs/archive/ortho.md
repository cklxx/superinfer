# Orthogonality round — report

Lead: o55. Workers: codex (`scripts/launch-group.sh`), groups ORT-A, ORT-B, ORT-C. Design: `docs/ortho.md`.
Branches merged into `main` in dependency order: `ort-a` → `ort-b` → `ort-c`, with the gate run after each merge.
CPU only, no GPU, no new dependency, no performance claim.

## 1. The axes

Coordinates (inputs): **platform × family × checkpoint**. One pure function,
`build_profile(platform, family, checkpoint, *, expert_dtype, table)` (`deepinfer/platform.py`),
returns `Profile(platform, family, precision, kernels, cache)`.

| Axis | Object | Fields | Built by | Reads |
|---|---|---|---|---|
| Precision | `Precision` | `expert_dtype`, `granularity`, `weight_block`, `packed_scales`, `dequant_on_load`, `index_dtype`, `source_{expert_dtype,block,scale}` | `resolve_precision` | platform capabilities, checkpoint quant/layout, expert flag |
| Kernels | `KernelSet` | `(role, facts, options)` per role, from `deepinfer/kernels.toml` | `resolve_kernels` | platform name, family, the `Precision` fields named in `when`, call facts at `select` |
| Cache | `CacheFormat` | `main_kv`, `index_kv`, `index_cache_bytes(d)` | `resolve_cache` | platform capabilities, `use_fp4_sparse_kv`, `Precision.index_dtype` |

Platforms are described only by capability (`cuda_runtime`, `fp4_mma`, `packed_ue8m0_scales`,
`fp8_block32`). Booleans like `mega_gate`, `mega_mhc`, `fused_attention`, `convert_weights`, `index_fp4` and `cuda_runtime`
no longer exist as profile fields. Consumers now either compare a role's kernel name, read a precision or cache field, or ask
`platform.has("<capability>")`.

## 2. What moved where

| From | To | Lines |
|---|---|---|
| `PrecisionProfile` + `resolve_precision_profile` (`deepinfer/platform.py:21-140` at `776cea3`, ≈120 lines) | `Precision`/`KernelSet`/`CacheFormat`/`Profile` + 5 resolvers + table loader | `platform.py` 373 → 577 lines (+295/−91) |
| `kernel_names()`, `moe_kernel()`, `decode_index_kernel()`, the 4 boolean selectors | role options in `deepinfer/kernels.toml` (8 DeepSeek roles, 23 options) | table 1091 lines, of which 179 are the lead's role section |
| `superinfer/kernels/probe.py` `_KERNELS` (56 literal rows) | `[[probe]]` rows in the table (57 rows), read via `superinfer/kernels/table.py` (43 lines) | `probe.py` 149 → 79 lines |
| 56 hand-written rows in `docs/kernels.md` | rendered between `<!-- kernels:<family> -->` markers by `superinfer/kernels/render.py` (57 lines) | docs diff +20/−1 |
| `superinfer/models/ports/h200.py` 29 literal `KernelChoice(...)` constructions | GLM (16 roles) and Kimi (13 roles) in the table; `profile_for` resolves through `deepinfer.platform.resolve_kernels` (function-level import) | `h200.py` 80 → 58 lines |
| 13 consumers reading `PLATFORM.precision_profile` (the brief's 11 plus `config.py` and `loading.py`, which it missed) and 2 `PLATFORM.is_npu` checks in `index_attn.py` | `PLATFORM.profile.{precision,kernels,cache,platform}` | 110 changed lines over the 13 files (`git diff --stat 776cea3`: index_attn 34, mlp 16, weights 16, attn 10, config 8, attention_backend 6, linear 6, deepseek 4, 5 files × 2) |
| `tests/server/sm90` injection via `precision_profile=` | `profile=build_profile(...)`. All 30 parametrize decorators and every expected literal are byte-identical; the lead checked the diff | 102 changed lines |

Total `776cea3..main` over code and tests: 31 files, +2232/−336.

## 3. Proof

**Parity.** ORT-A's `tests/server/ortho/test_parity.py` (131 cases) compared old against new on
{sm100, sm90, sm90+bf16, ascend}, crossed with checkpoint scale/block inventories, `use_fp4_sparse_kv` T/F/absent, refusals,
3 mma × 2 nvl, 4 pages × candidates and 3 head dims. It was green on ORT-C commit 1, where the consumers already ran on
the new API and the old one still existed (`f8c6b31`: gate 855/72 skipped, torch 924/3). ORT-C commit 2 then deleted the test along with
the old object. Delete, not deprecate. The lead's pre-freeze prototype ran 96 equivalence checks before any code existed.

**Orthogonality** (`tests/server/ortho/test_axes.py`). Each test changes one input and asserts the other two outputs are equal:
precision (expert flag fp8→bf16; scales ue8m0/32→fp32/128 on sm90), kernels (the table with sm100 removed from the fused
attention option), cache (`use_fp4_sparse_kv` True→False on sm100). Construction fails with `MissingCapability` naming
the role (no sm90 `attention` option) or the capability (`sm90 lacks capability 'fp4_mma': …`).

**The three drift tests** (`tests/server/kernels/test_table.py`):

1. `test_code_names`: an AST scan of `deepinfer/**`. Every `deep_gemm.<x>`, `from deep_gemm|flash_mla import <x>`,
   `kernels["role"]`, `kernels.select("role")` and `platform.has("cap")`, plus every literal compared against them, must be in
   the table. It also asserts `h200.py` holds no kernel-name literals. **On its first run it caught a real drift:**
   `deepinfer/model_executor/models/v4_modules/mhc_ops.py:6` imports `deep_gemm.tf32_hc_prenorm_gemm`, which was in none of
   the 56 rows. It is now row 57, so the probe/table pin moved 56 → 57 on purpose.
2. `test_matrix_parity`: `probe()` rows == table `[[probe]]` rows == `docs/kernels.md` rows, in order, 57, no duplicates.
3. `test_docs_are_rendered` / `test_render_check_and_repair`: `render(docs) == docs`; `--check` exits 1 on a stale copy.

Mutation check by the lead, run in a scratch worktree and reverted. Adding `deep_gemm.fake_mega_kernel` to `hc.py` fails test 1.
Comparing `kernels["mhc"]` to `"mega_mhc_v2"` fails test 1. Renaming the `deep_gemm.mega_mhc` row fails 4 tests (references,
parity, docs, render).

## 4. Gate output, before and after

Before (`776cea3`):

```text
== import check
imported 42 modules
== route table
... 8 routes
== pytest
653 passed, 69 skipped, 1 warning in 23.26s
```

After (`main`, merge of `ort-c`):

```text
== import check
imported 44 modules
== route table
... 8 routes
== pytest
724 passed, 72 skipped, 1 warning in 25.29s
```

| Suite | Before | After |
|---|---|---|
| `scripts/gate.sh` (no torch) | 653 passed, 69 skipped | 724 passed, 72 skipped |
| `tests/server` with CPU torch (`~/projects/superinfer-wt/SM90/.venv`) | 719 passed, 3 skipped | 793 passed, 3 skipped |
| `tests/server/sm90` pins, torch / no torch | 94 / 28 | 94 / 28 |
| `python -m superinfer.kernels.probe` rows | 56 | 57 |

Gate was green after every merge: ort-a 846/72, ort-b 855/72, ort-c 724/72. The drop is the deleted parity test.

## 5. Where a clean axis was impossible

1. **Index cache ← indexer precision.** `deepinfer/platform.py:317` builds `CacheFormat(..., precision.index_dtype)`.
   The indexer computes Q·K in the dtype the index cache stores (`index_attn.py:164` reads the cache, `:165` the precision),
   so these two cannot vary independently. The crossing is declared in `docs/ortho.md` §2.
2. **Decode-index kernel ← cache page size.** `index_attn.py:477,525`: `select("decode_index", page_size=…)`. The non-MX
   paged kernel accepts only page 64 (`deepinfer/kernels.toml:156`). Page size is engine cache config, so it enters as a
   declared call fact, not a profile output.
3. **MoE kernel ← loaded weight dtype.** `mlp.py:183-184` derives `mma_type` from the module's weight dtype, not from
   `Precision`, so `moe` takes `mma` as a call fact (`mlp.py:188`) instead of a resolved name.
4. **Absorb einsum ← precision granularity.** `deepinfer/kernels.toml:167` `when = { granularity = [32] }`. FP8-output einsum
   needs 32-wide scales; the kernel axis reads one precision field.
5. **Port families have no precision or cache axis yet.** `deepinfer/platform.py:220` (`_require_native`) rejects GLM/Kimi in
   `resolve_precision`/`resolve_cache`, and `superinfer/models/ports/h200.py:43-45` keeps `kv_dtype="bfloat16"` as a
   deployment literal. Their KernelSet comes from the table with `precision=None`. A real GLM/Kimi precision axis needs their
   checkpoint validators (D-18) and the KV decision (D-15, open).
6. **Probe evidence and runtime selection are two fields of one row, and they disagree today.** `[[probe]].architectures`
   is the conservative SM90 probe allowlist; option `platforms` is what the engine selects. On sm90 the engine selects
   `fp8_fp4_paged_mqa_logits` (non-MX, page 64, `kernels.toml:156`), while its probe row says `[100]` (`kernels.toml:589`).
   The same holds for `fp8_fp4_mqa_logits(non-MX)` (`kernels.toml:124`, row `[100]`). Conversely, `flash_mla_sparse_fwd`'s row
   allows 90 but the engine never selects it on sm90 (`kernels.toml:60`, `platforms = ["sm100","ascend"]`), because DeepInfer's
   FlashMLA pin dropped it (D-14). Both are now visible in one file, but no test forces them to agree. That needs H200 evidence
   (`TODO(research)` rows).
7. **The platform coordinate is still read directly**, by capability name, at 9 sites: `index_attn.py:358,412,484,554,669`,
   `mlp.py:294,605`, `engram.py:198`. These are CUDA-vs-Ascend runtime calling conventions (SM-count arguments, host views,
   `use_unaligned_ks`), not precision, kernel or cache decisions.
8. **Outside the allowlist, 37 `is_npu`/`is_gpu` branches remain in 19 deepinfer files** (mostly
   `layers/tilelang_ops/*`, `worker/runtime_config.py`). They need CR entries before anyone touches them. This round
   removed the 2 in `index_attn.py`.
9. **The native family is a constant.** `deepinfer/platform.py:19` `NATIVE_FAMILY = "deepseek_v4_1"`, the default of
   `build_profile` (`:322`), and `hugging_face/config.py:248` (`model_type == "deepseek_v41"`). DeepInfer serves one family
   natively. The table's family keys are tested equal to `ModelFamily` values (drift test 1), which is the declared
   crossing with `superinfer/models/registry.py`.

## 6. Process notes

- The seam held. The serving layer reads `deepinfer/kernels.toml` by path (`importlib.util.find_spec`, no import), and
  `tests/server/test_engine_seam.py` plus `tests/server/models/test_import_boundary.py` are unchanged and green.
- Change requests: CR-ORT-1/2/3 in `docs/CHANGE-REQUESTS.md` cover the new table file plus `setup.py` package data, the re-edited
  SM90 extension files and `index_attn.py:358,412`, and the injection-only test edits.
- Defect in the lead's ORT-C brief: it put `tests/server/ortho/test_axes.py` off-limits, yet ORT-A's transition test there
  referenced the API ORT-C had to delete. ORT-C finished the migration, stopped uncommitted and asked. The lead finished
  ORT-C in its worktree: rewrote that one test (same 4 cases) and `ortho/test_selectors.py:14`, made commit 1
  (parity green) and commit 2 (deletion). See `docs/reports/group-ORT-C.md` §"Completion by the lead". The brief's acceptance grep
  `kernel_names\(` also matched `code_kernel_names(`; anchored as `\.kernel_names\(`, it is clean.
- The codex logs carry repeated `403 unsupported_country_region_territory` token-refresh errors. They did not stop the
  workers: all three exited 0.
- Group reports: `docs/reports/group-ORT-{A,B,C}.md`.
