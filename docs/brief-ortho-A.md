# Worker brief — ORT-A: the three value objects and their construction

Repo worktree: your current directory (branch `ort-a`). Work only here. Commit in small steps on
`ort-a`. Never push, never merge, never touch `~/projects/superinfer` (the main checkout).

Read, in order: `docs/ortho.md` (the frozen design, binding), `docs/brief-common.md` (rules,
except where this brief overrides), `deepinfer/platform.py`, `deepinfer/kernels.toml`,
`tests/server/sm90/test_profile.py`, `tests/server/sm90/fixtures/checkpoint.json`.

## Environment

- `$PYTHON` is set (shared venv, no torch). Use `$PYTHON -m pytest`, `PYTHON=$PYTHON scripts/gate.sh`.
- CPU torch lives in another venv: `TORCH_PY=/home/ckl/projects/superinfer-wt/SM90/.venv/bin/python`.
  Run it from this worktree root with `-p no:cacheprovider`; it imports this worktree's code. Do not install anything.
- Python 3.12, no new dependency, no GPU.

## Your job

1. In `deepinfer/platform.py`, implement every name in `docs/ortho.md` §4 exactly as frozen:
   `NATIVE_FAMILY`, `MissingCapability`, `PlatformFacts`, `Precision`, `KernelOption`, `KernelSet`,
   `CacheFormat`, `Profile`, `KernelTable` (internal), `load_kernel_table`, `platform_facts`,
   `resolve_precision`, `resolve_kernels`, `resolve_cache`, `build_profile`. Module level stays stdlib-only
   (`tomllib`, `functools`, `dataclasses`, `os`, `pathlib`, `collections.abc`, `types`).
   - The loader validates: `schema == 1`; every platform capability is in `[capabilities]`; every
     option has `kernel` and `platforms` ⊆ `[platforms]`; every `when` key is a `Precision` field or
     in that role's `facts`; unknown keys inside a role or option are a `ValueError` naming the path.
     It ignores the top-level `probe` and `docs` keys, which ORT-B adds in parallel.
   - Derivation rules are §1 of `docs/ortho.md`. The checkpoint validation and messages are the
     current `resolve_precision_profile` ones. `dequant_on_load` takes the place of `convert_weights`.
     Missing-capability refusals become `MissingCapability` with the prefix `"<platform> lacks capability 'fp4_mma': "`:
     the four layout refusals, plus `expert_dtype="fp4"` on a platform without `fp4_mma`.
     Other refusals stay plain `ValueError`.
   - `KernelSet.select` / `options` / `__getitem__` / `names` semantics are §3 of `docs/ortho.md`. A role with
     no option after static filtering raises `MissingCapability` at `resolve_kernels` time. An unknown role is `KeyError`.
     No match at `select` time raises `MissingCapability` naming the role and the facts.
     If `available` is given, only kernels in it count.
2. Add `Platform.profile` **beside** the existing `precision_profile`. Do not edit
   `PrecisionProfile`, `resolve_precision_profile`, `precision_profile`, `gemm_sf_type`, or any other
   existing line's behaviour; the parity test compares against them untouched.
   - base class: `functools.cached_property profile` → `build_profile("ascend" if self.is_npu else "sm100")`
   - `PlatformGPU.__init__`: after the existing line, `self.profile = build_profile(architecture,
     expert_dtype=os.environ.get("DEEPINFER_SM90_EXPERT_DTYPE") if not platform_facts(architecture).has("fp4_mma") else None)`
   - `resolve_checkpoint`: keep returning the `PrecisionProfile`. Also set `self.profile` to the
     `build_profile` of the same checkpoint and flag. ORT-C switches the return type later.
3. Tests, new directory `tests/server/ortho/` (`__init__.py` included). All must run **without torch**:
   - `test_parity.py`: old == new on every input. Cover `{sm100, sm90, sm90+bf16, ascend}` × {no checkpoint,
     the fixture, every block/scale variant from `test_sm90_accepts_scale_inventory`, `use_fp4_sparse_kv`
     True/False/absent}. Compare `granularity`, `packed_gemm_scales`, `convert_weights`↔`dequant_on_load`,
     `cuda_runtime`↔`has("cuda_runtime")`, `index_fp4`↔`index_dtype`, `expert_dtype`, `source_*`, and every
     `kernel_names()` entry ↔ `kernels[role]` (with `moe` ↔ `select("moe", mma=precision.mma, within_nvl=True)`).
     Also `moe_kernel` for 3 mma × 2 nvl, `decode_index_kernel` for pages {16,32,64,128} × candidates, and
     `index_cache_bytes(d)` for d in {64,128,256}. Finally the config rule
     `False if convert_weights else text.get("use_fp4_sparse_kv", True)` ↔ `cache.main_kv == "fp4"`.
     For every refusal case in `test_profile.py`, both raise `ValueError` and the old message is a substring of the new.
     Also cover each `absorb_einsum` equivalence listed in `docs/ortho.md` §1 (fp8 out ⟺ old `fused_attention and granularity == 32`;
     torch ⟺ old `convert_weights`).
   - `test_axes.py`: the §6 axis tests and construction-failure tests. Also: `PlatformFacts.has` on an unknown
     capability raises; a fact passed to a role that does not declare it, or one it needs left out,
     raises `TypeError`; `Profile` and its parts are hashable and equal by value.
     Plus one test per loader validation error, using small TOML files under `tmp_path`.
   - one torch-only test (`pytest.importorskip("torch")`): `PlatformGPU()` with
     capabilities (9,0), (10,0) and (10,3), using the same monkeypatching as
     `tests/server/sm90/test_selectors.py::test_gpu_detection_resolves_profile_without_explicit_override`.
     Its `profile.platform.name` equals `precision_profile.architecture`.

## Owned paths

`deepinfer/platform.py`, `tests/server/ortho/**`, `docs/reports/group-ORT-A.md`.

## Must not touch

Everything else. In particular `deepinfer/kernels.toml`: it is frozen and ORT-B appends to it in
parallel. If you think a row is wrong, write one line in `docs/CHANGE-REQUESTS.md` and say so in your report.
Also hands off: every other `deepinfer/` file, `superinfer/`, `tests/server/sm90/`, `docs/ortho.md`, `docs/kernels.md`.

## Acceptance (must exit 0)

```sh
PYTHON=$PYTHON scripts/gate.sh \
 && $PYTHON -m pytest -q tests/server/ortho tests/server/sm90 \
 && /home/ckl/projects/superinfer-wt/SM90/.venv/bin/python -m pytest -q -p no:cacheprovider tests/server/ortho tests/server/sm90 \
 && test -z "$(git diff --name-only main -- deepinfer | grep -v '^deepinfer/platform.py$')"
```

## Report

`docs/reports/group-ORT-A.md`, committed. Include: what you implemented, with line counts
(`git diff --stat main`); test counts before and after for both venvs; the acceptance command's real
exit code and output tail. Also list any spot where §4 was ambiguous and the reading you chose.
