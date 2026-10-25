# Worker brief — ORT-C: move every consumer off the god object, then delete it

Repo worktree: your current directory (branch `ort-c`, cut from `main` after ORT-A and ORT-B merged).
Work only here. Commit on `ort-c`. Never push, never merge, never touch `~/projects/superinfer` (the main checkout).

Read, in order: `docs/ortho.md` (binding), `docs/brief-common.md` (rules, except where this brief
overrides), `docs/reports/group-ORT-A.md`, `docs/reports/group-ORT-B.md`, `deepinfer/platform.py`
(the new API beside the old one), `deepinfer/kernels.toml`, `tests/server/ortho/`, `tests/server/kernels/test_table.py`.

## Environment

- `$PYTHON` (shared venv, no torch): `$PYTHON -m pytest`, `PYTHON=$PYTHON scripts/gate.sh`.
- `TORCH_PY=/home/ckl/projects/superinfer-wt/SM90/.venv/bin/python`: CPU torch. Run it from this worktree root with
  `-p no:cacheprovider`; it imports this worktree's code. With it, `tests/server/sm90` runs all 94 tests, versus 28 under `$PYTHON`.
  Those 94 are the regression pin. Install nothing.

## Your job: two commits, gate green at each

**Commit 1: migrate.** Old API still present. `tests/server/ortho/test_parity.py` must be green on this commit.
Write `P` for `PLATFORM.profile`. Apply exactly this mapping; behaviour is identical on sm100, sm90 and ascend
(parity is proven by ORT-A's test):

| File:line (main at cut) | Old read | New read |
|---|---|---|
| `layers/linear.py:14` | `precision_profile.granularity` | `P.precision.granularity` |
| `layers/linear.py:22` | `packed_gemm_scales` | `P.precision.packed_scales` |
| `layers/linear.py:170` | `recipe=(1, gran if convert_weights else 1, gran)` | `recipe=(1, *P.precision.weight_block)` |
| `v4_modules/mlp.py:80` | `not …packed_gemm_scales` | `not P.precision.packed_scales` |
| `v4_modules/mlp.py:126` | `gran if convert_weights else 1` | `P.precision.weight_block[0]` |
| `v4_modules/mlp.py:187-191` | `moe_kernel(mma).endswith("mega_moe") and mma in (...) and PG.is_within_nvl_domain(...)` | `P.kernels.select("moe", mma=self.mma_type, within_nvl=PG.is_within_nvl_domain(PG.expert_parallel_group())).endswith("mega_moe")` |
| `v4_modules/mlp.py:231` | `mega_gate` | `P.kernels["gate"] == "bf16_mega_gate"` |
| `v4_modules/mlp.py:294,605` | `cuda_runtime` | `P.platform.has("cuda_runtime")` |
| `v4_modules/attn.py:91` | `fused_attention` | `P.kernels["attention"] == "fused_norm_rope_attn_rope_cast"` |
| `v4_modules/attn.py:126,203` | `if …convert_weights:` | `if P.kernels["absorb_einsum"] == "torch_bf16_einsum":` |
| `v4_modules/attn.py:160` | `fused_attention and gran == 32 and clamp is None` | `P.kernels["absorb_einsum"] == "fp8_einsum_fp8_out" and self.einsum_out_clamp_value is None` |
| `v4_modules/attn.py:220` | `packed_gemm_scales` | `P.precision.packed_scales` |
| `v4_modules/hc.py:100` | `mega_mhc` | `P.kernels["mhc"] == "mega_mhc"` |
| `v4_modules/engram.py:198` | `not …cuda_runtime` | `not P.platform.has("cuda_runtime")` |
| `layers/attention_backend.py:5,154,215` | `attention_kernel == "torch_sparse_attention"` | `P.kernels["attention"] == "torch_sparse_attention"` |
| `v4_modules/index_attn.py:163` | `self.profile = PLATFORM.precision_profile` | `self.profile = PLATFORM.profile` |
| `index_attn.py:164` | `index_fp4` → cache format | `self.profile.cache.index_kv == "fp4"` |
| `index_attn.py:165,428,485,489,552,578,657` | `index_fp4` (dtype / kwarg format) | `self.profile.precision.index_dtype == "fp4"` (negate where the old code negated) |
| `index_attn.py:386` | `if not index_fp4: return torch_candidate_mqa_logits(...)` | `if self.profile.kernels["candidate_index"] == "torch_candidate_mqa_logits":` |
| `index_attn.py:477,525` | `decode_index_kernel(page, cand)` | `self.profile.kernels.select("decode_index", page_size=page, candidates=cand)` |
| `index_attn.py:484,554,669` | `PLATFORM.precision_profile.cuda_runtime` | `self.profile.platform.has("cuda_runtime")` (or `PLATFORM.profile…` outside methods with `self.profile`) |
| `index_attn.py:358,412` | `{} if PLATFORM.is_npu else {"use_unaligned_ks": True}` | `{"use_unaligned_ks": True} if P.platform.has("cuda_runtime") else {}` |
| `model_metadata_utils.py:65` | `index_fp4` | `P.cache.index_kv == "fp4"` |
| `worker/cache_engine.py:78` | `index_cache_bytes(d)` | `P.cache.index_cache_bytes(d)` |
| `models/deepseek.py:460-461` | `if convert_weights: log profile` | `if P.precision.dequant_on_load: logger.info(f"Precision: {P.precision}; Kernels: {P.kernels.names()}; Cache: {P.cache}; Main KV: {main_kv_dtype}")`. Keep the SM100 `else` line byte-identical |
| `hugging_face/config.py:253-297` | `profile.expert_dtype`, `convert_weights`, `precision_profile=profile` | `profile.precision.expert_dtype`; `use_fp4_sparse_kv=profile.cache.main_kv == "fp4"`; cfg key `profile=profile` |
| `hugging_face/loading.py:119` | `convert_weights` | `P.precision.dequant_on_load` |
| `hugging_face/weights.py:364,408,515,517,525` | `convert_weights`, `expert_dtype`, `source_block` | `P.precision.dequant_on_load`, `.expert_dtype`, `.source_block` |

`deepinfer/platform.py`: `resolve_checkpoint` now returns the `Profile`. It rebuilds from
`self.profile.platform.name` and reads the env flag only when `not self.profile.platform.has("fp4_mma")`.
`gemm_sf_type` reads `self.profile.precision.packed_scales`.

`superinfer/models/ports/h200.py`: `profile_for` builds `kernels` from the table, never from literals.
Inside the function, `from deepinfer.platform import platform_facts, resolve_kernels`, then
`resolve_kernels(platform_facts("sm90"), family.value, None)`. For each `(role, facts, _)` in `.roles`, take
`options(role, expert_parallel=…)` if the role declares that fact, else `options(role)`. Skip roles with no options.
Each kept role becomes `KernelChoice(role, options[0].kernel, options[1].kernel if len(options) > 1 else None)`.
Deployment facts (`kv_dtype`, `max_context`, `min_gpus`, `prefix_reuse`) stay in h200.py as one dict keyed by family.
`ValueError("No group-E H200 profile …")` stays for other families. Importing the module must still pull no deepinfer
(`tests/server/models/test_import_boundary.py`). `tests/server/models/test_h200_profiles.py` and ORT-B's
h200-parity test stay unchanged and green.

`tests/server/sm90/*.py`: change **only how the profile is injected and read**:
`SimpleNamespace(precision_profile=resolve_precision_profile(a))` → `SimpleNamespace(profile=build_profile(a))`,
`platform.precision_profile = p` → `platform.profile = p`, `resolve_precision_profile(a, ckpt, expert_dtype=t)` →
`build_profile(a, checkpoint=ckpt, expert_dtype=t)`, `p.granularity` → `p.precision.granularity`,
`kernel_names()[r]` → `kernels[r]` (`moe` → `kernels.select("moe", mma=p.precision.mma, within_nvl=True)`),
`moe_kernel(m, within_nvl=x)` → `kernels.select("moe", mma=m, within_nvl=x)`,
`decode_index_kernel(pg, c)` → `kernels.select("decode_index", page_size=pg, candidates=c)`,
`index_cache_bytes` → `cache.index_cache_bytes`, `PrecisionProfile()` → `build_profile("sm100")`, and the source-string
assertion in `test_engram_host_view_default_guard_and_precision_log` → the new log literal.
**Every parametrize table, expected literal, number and kernel name stays byte-identical.**
The lead diffs `tests/server/sm90` at integration and rejects anything else.

Extend drift test 1 in `tests/server/kernels/test_table.py`. AST-scan `deepinfer/**/*.py` for
`….kernels["<role>"]`, `….kernels.select("<role>", …)` and `….platform.has("<cap>")`, plus the string constants
compared against them (`==`, `!=`, `.endswith(...)`). Every role must be a `deepseek_v4_1` role in
`deepinfer.platform.load_kernel_table()`. Every compared literal must be an option kernel of that role
(for `endswith`, a suffix of one). Every capability must be in `[capabilities]`. Also assert
`superinfer/models/ports/h200.py` contains no string constant equal to a table kernel name.

**Commit 2: delete.** Remove `PrecisionProfile`, `resolve_precision_profile`, the `precision_profile` attribute
and property, and `tests/server/ortho/test_parity.py`. Delete, do not deprecate: no alias.

## Owned paths

The 13 consumer files above, `deepinfer/platform.py`, `superinfer/models/ports/h200.py`, `tests/server/sm90/**`,
`tests/server/ortho/test_parity.py` (delete only), `tests/server/kernels/test_table.py` (extend only),
`docs/reports/group-ORT-C.md`.

## Must not touch

`deepinfer/kernels.toml`. If a row must change, write a line in `docs/CHANGE-REQUESTS.md` and stop on that item.
Also hands off: every other `deepinfer/` file, `csrc/`, `vendor/`, `docs/ortho.md`, `docs/kernels.md`, `superinfer/kernels/`,
`tests/server/ortho/test_axes.py`, and any frozen seam in `docs/internal-api.md`.

## Acceptance (must exit 0 on commit 2; commit 1 also passes the first three lines)

```sh
PYTHON=$PYTHON scripts/gate.sh \
 && $PYTHON -m pytest -q tests/server/sm90 tests/server/ortho tests/server/kernels tests/server/models \
 && /home/ckl/projects/superinfer-wt/SM90/.venv/bin/python -m pytest -q -p no:cacheprovider tests/server \
 && ! grep -rnE "precision_profile|PrecisionProfile|resolve_precision_profile|kernel_names\(|moe_kernel\(|decode_index_kernel\(|\.convert_weights|\.index_fp4|\.cuda_runtime\b|packed_gemm_scales|profile\.(fused_attention|mega_gate|mega_mhc|attention_kernel)\b" deepinfer superinfer tests --include='*.py' \
 && ! grep -nE "PLATFORM\.is_(gpu|npu)" deepinfer/model_executor/models/v4_modules/*.py deepinfer/model_executor/layers/linear.py deepinfer/model_executor/layers/attention_backend.py deepinfer/hugging_face/*.py deepinfer/worker/cache_engine.py deepinfer/model_executor/model_metadata_utils.py deepinfer/model_executor/models/deepseek.py
```

## Report

`docs/reports/group-ORT-C.md`, committed. Include: per-file line counts (`git diff --stat main`); test counts
before and after for both venvs; the acceptance command's real exit code and output tail; and every mapping row
where equivalence was not immediate, with your argument. If a clean axis turned out impossible somewhere, give the
file:line that forces it.
