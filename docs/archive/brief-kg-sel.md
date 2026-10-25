# KG-SEL: K5 selection tests and the fact-producer drift test

Worker id `KG-SEL`, branch `kg-sel`. Gate row K5: "a test per `when:` condition, plus a drift test that fails when a condition key has no producer". `docs/kernels-selection.md` lists facts and their producers (`mlp.py:188`, `index_attn.py:492,541,629`, `superinfer/models/ports/h200.py`). No test enforces either half today.

Task, in a new file `tests/server/kernels/test_selection.py` (no torch, no GPU):
- For every `[[...options]]` row in `deepinfer/kernels.toml` that has a `when` table (every family), assert that resolution with facts satisfying it selects that option on each of its platforms. Also assert that flipping one `when` value selects a different option or none. Generate the cases from the toml so a new row is covered automatically, and give each case a readable id.
- Drift: for every fact a V4.1 role declares in `facts`, find a producer in code: an AST scan of `deepinfer/` and `superinfer/` for `.select("<role>", <fact>=...)`, or the `profile_for` path for port families. Fail with the fact and role when none exists. Also fail when a producer passes a keyword the role does not declare.
- Prove that each half fails: run a mutation (rename a fact in a temporary copy of the table via `load_kernel_table(path)`), paste the failure, and do not commit the mutation.

Your paths: `tests/server/kernels/test_selection.py`, `docs/reports/kg-sel.md`.

## Shared rules

Read `docs/brief-opt-tests-common.md` for the environment and test rules: the shared `.venv` (no torch); the CUDA venv at `/home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu` used read-only with `PYTHONPATH=$PWD`; one shared RTX 4070 Ti SUPER (SM89, 16 GB), so keep runs small; no network, no downloads, no venv, no `pip install`, no `vendor/` edits; numerics tests compare against a float32 torch reference with a tolerance and a one-line reason, and print the observed error. Its "Your rows" and map-status sections do not apply to you.

**You may create or edit only the files listed here. A test outside your paths is a defect you report, not a file you edit.**

Also: do not edit `docs/interface-surface.yaml`, `docs/interface-census.md`, `docs/kernel-test-map.md`, `bench/tox/model.py` (owner: TOX), `scripts/gate.sh` or `deepinfer/kernels.toml`. New helpers must be private (leading underscore): a new public symbol, or a changed public signature, makes `tests/server/test_interface_freeze.py` fail. If you truly need one, put the exact symbol and signature in your report and the lead declares it at merge. Test function names must be unique under `tests/`.

Done means: your tests pass, or skip with a reason, on both venvs. `scripts/gate.sh` is green, or the only failure is one the lead resolves at merge (interface declaration or map row), named in your report. Your report holds the commands you ran and their last lines, and what you could not verify and why. Commit on your branch; do not push or merge.
