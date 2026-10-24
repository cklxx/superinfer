# Worker brief — ORT-B: one kernel data source, probe, docs renderer, drift tests

Repo worktree: your current directory (branch `ort-b`). Work only here. Commit in small steps on
`ort-b`. Never push, never merge, never touch `~/projects/superinfer` (the main checkout).

Read, in order: `docs/ortho.md` (the frozen design, binding; §3 and §4 "Serving side" are your
spec), `docs/brief-common.md` (rules, except where this brief overrides), `deepinfer/kernels.toml`,
`docs/kernels.md`, `superinfer/kernels/probe.py`, `tests/server/kernels/test_probe.py`,
`superinfer/models/ports/h200.py`, `tests/server/models/test_h200_profiles.py`, `tests/server/test_engine_seam.py`.

## Environment

- `$PYTHON` is set (shared venv, no torch). Use `$PYTHON -m pytest`, `PYTHON=$PYTHON scripts/gate.sh`.
- Python 3.12, stdlib `tomllib`, no new dependency, no GPU.

## Your job

1. **Table rows.** Append to `deepinfer/kernels.toml`, below the "ORT-B appends below this line" marker. Do not change any byte above it.
   - `[[probe]]` rows, one per row of `docs/kernels.md`, in document order. Each row has `family`, `key`, `module`, `symbol`,
     and `architectures` (from today's `probe._KERNELS`), plus `source`, `computes`, `status` and `fallback`.
     Those four are the Markdown cells **verbatim**, backticks included, as TOML strings.
   - **Row 57 (new).** `deepinfer/model_executor/models/v4_modules/mhc_ops.py:6` imports
     `deep_gemm.tf32_hc_prenorm_gemm`, and it is in no row. Add it to the DeepSeek table right after
     `deep_gemm.mega_mhc`: module `deep_gemm`, symbol `tf32_hc_prenorm_gemm`, architectures `[90]`,
     source `` same; `deepinfer/model_executor/models/v4_modules/mhc_ops.py:6` ``,
     computes `TF32 mHC pre-norm GEMM with split-K partials, feeding `tile_kernels.mhc``,
     status `` `native` (`sm90_tf32_hc_prenorm_gemm.hpp` in the DeepGEMM SM90 file list, research-kimi-k3 §5) ``,
     fallback `none`.
   - `[docs.<family>]` for the four families: whatever the renderer needs to reproduce each table header exactly.
     The DeepSeek source column is titled `Source repo + path (call site)`; the others are `Source repo + path`.
   - `[families.glm_5_3]` and `[families.kimi_k3]` roles that reproduce `superinfer/models/ports/h200.py` exactly.
     Use one role per `KernelChoice`, named by its probe key, with options `[implementation, fallback]` in that order,
     every option `platforms = ["sm90"]`. GLM MoE becomes two consecutive roles in the current slot,
     `moe.triton_cutlass_fp8` with `when = { expert_parallel = [false] }` on both options and
     `moe.flashinfer_cutlass_fp8` with `expert_parallel = [true]`, each with `facts = ["expert_parallel"]`.
     `moe.ep_dispatch` gets `facts = ["expert_parallel"]`: its fallback `tp_no_dp_ep` carries `when = { expert_parallel = [false] }`.
     Every option gets `probe = <role key>` only for its first option (the implementation); fallbacks have no `probe`.
     No `utilities` for these families.
2. **Readers.** `superinfer/kernels/table.py` exactly as in `docs/ortho.md` §4: `TABLE_PATH` comes from
   `importlib.util.find_spec("deepinfer")` (submodule search location) and must not import deepinfer.
   Also `ProbeRow`, `probe_rows()` and `docs_sections()`.
   `superinfer/kernels/probe.py`: delete `_KERNELS` and `_Kernel`; `probe()` iterates `probe_rows()`.
   `KernelProbe` and `ProbeStatus` stay unchanged, and so does the JSON-lines output.
   Tests that monkeypatch `_KERNELS` should monkeypatch the row source instead.
3. **Renderer.** `superinfer/kernels/render.py`, run as `python -m superinfer.kernels.render [--check] [PATH]`
   (default `docs/kernels.md` at the repo root). It replaces each family's whole table, header included, between
   `<!-- kernels:<family> -->` and `<!-- /kernels:<family> -->` lines. Put those markers into `docs/kernels.md`
   with a blank line on each side. `--check` exits 1 and prints a unified diff when the file is stale.
   Prose outside the markers is not the renderer's business. Update the two prose spots that say "56 rows"
   to 57, and add one sentence near the top saying the tables are rendered from `deepinfer/kernels.toml`.
   `git diff main -- docs/kernels.md` must show only the marker lines, row 57 and those prose edits; quote that diff's stat in your report.
4. **Drift tests**, in the new `tests/server/kernels/test_table.py`:
   1. *code names*: an AST scan of every `deepinfer/**/*.py`. Every `deep_gemm.<x>` attribute,
      `from deep_gemm import <x>` and `from flash_mla import <x>` must be the `symbol` of a
      `deepseek_v4_1` probe row with that module, or be in `families.deepseek_v4_1.utilities`.
      Every option `probe` must name a probe key of the same family. Every family in `[[probe]]` must be in
      `{f.value for f in ModelFamily} | {"mpk"}`, and every `families.*` key must be a `ModelFamily` value.
      Name a helper `code_kernel_names()` so ORT-C can extend it.
   2. *row parity*: `probe()` rows == `probe_rows()` == the rows parsed from `docs/kernels.md`
      (family, key), in order, all 57, no duplicates. Move or extend `test_matrix_parity` accordingly.
   3. *docs*: `render(docs_text) == docs_text`; `--check` exits 0 on the repo and 1 on a mutated copy in `tmp_path`.
   - plus *h200 parity*: parse the TOML with `tomllib` in the test. For GLM (ep False/True) and Kimi, the
     `(role, first option, second option or None)` list in table order, after filtering by
     `expert_parallel`, equals `[(c.probe_key, c.implementation, c.fallback) for c in profile_for(...).kernels]`.
5. `setup.py`: `package_data={"deepinfer": ["kernels.toml"]}` (CR-ORT-1, already recorded).

## Owned paths

`deepinfer/kernels.toml` (below the marker only), `superinfer/kernels/**`, `docs/kernels.md`,
`tests/server/kernels/test_probe.py`, `tests/server/kernels/test_table.py`, `setup.py`, `docs/reports/group-ORT-B.md`.

## Must not touch

`deepinfer/` other than the table, `superinfer/models/**` (`h200.py` is rewired by ORT-C later),
`tests/server/sm90/`, `tests/server/ortho/`, `docs/ortho.md`, `docs/CHANGE-REQUESTS.md` (CR-ORT-1 is
already there; add a line only if you need a *new* exception).

## Acceptance (must exit 0)

```sh
PYTHON=$PYTHON scripts/gate.sh \
 && $PYTHON -m pytest -q tests/server/kernels tests/server/models \
 && $PYTHON -m superinfer.kernels.render --check \
 && test "$($PYTHON -m superinfer.kernels.probe | wc -l)" = 57 \
 && test -z "$(git diff --name-only main -- deepinfer | grep -v '^deepinfer/kernels.toml$')" \
 && git diff main -- deepinfer/kernels.toml | grep '^-' | grep -v '^---' | wc -l | grep -qx 0
```

## Report

`docs/reports/group-ORT-B.md`, committed. Include: files changed with line counts; the
`docs/kernels.md` diff stat; test counts before and after; the acceptance command's real exit code and output tail;
and each drift your tests found while you built them (row 57 is one; list any others with file:line).
