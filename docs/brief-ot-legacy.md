# OT-LEGACY: make the legacy index numerics run every option they cover

Worker id `OT-LEGACY`, branch `ot-legacy`. `docs/kernel-test-map.md` maps `candidate_index/torch_candidate_mqa_logits`, `decode_index/torch_candidate_mqa_logits` and `decode_index/fp8_paged_mqa_logits+candidate_gather` to `tests/server/kernels/numerics/test_index.py::test_candidate_index` and `::test_decode_index`. Those tests only run the kernel the profile selects. On CUDA with Triton the profile selects the Triton kernels, so the torch fallbacks never run there (see the "not run" list in `docs/reports/opt-tests.md`). `test_absorb_einsum.py` tests `torch_bf16_einsum`, which is no longer a `kernels.toml` option, so it always skips.

Task:
- Parametrize `test_candidate_index` and `test_decode_index` over the options they are mapped to, so each named option runs explicitly. Keep the function names; parametrize ids are fine. Drop to a recorded `skip()` only for a missing package or arch (deep_gemm on SM89 stays a skip). Keep the existing tolerances in `_fixture.py`, read-only.
- `test_absorb_einsum.py`: decide whether `torch_bf16_einsum` still exists in engine code (grep `deepinfer/`). If it is dead, delete the file and say so. The lead removes its map row. If it is live, retarget the test and say why.
- Run on the CUDA venv and paste the per-case observed errors. Give fails-on-old-code evidence by mutating the torch fallback locally, then revert the mutation.

Your paths: `tests/server/kernels/numerics/test_index.py`, `tests/server/kernels/numerics/test_absorb_einsum.py`, `docs/reports/ot-legacy.md`.

## Shared rules

Read `docs/brief-opt-tests-common.md` for the environment and test rules: the shared `.venv` (no torch); the CUDA venv at `/home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu` used read-only with `PYTHONPATH=$PWD`; one shared RTX 4070 Ti SUPER (SM89, 16 GB), so keep runs small; no network, no downloads, no venv, no `pip install`, no `vendor/` edits; numerics tests compare against a float32 torch reference with a tolerance and a one-line reason, and print the observed error. Its "Your rows" and map-status sections do not apply to you.

**You may create or edit only the files listed here. A test outside your paths is a defect you report, not a file you edit.**

Also: do not edit `docs/interface-surface.yaml`, `docs/interface-census.md`, `docs/kernel-test-map.md`, `bench/tox/model.py` (owner: TOX), `scripts/gate.sh` or `deepinfer/kernels.toml`. New helpers must be private (leading underscore): a new public symbol, or a changed public signature, makes `tests/server/test_interface_freeze.py` fail. If you truly need one, put the exact symbol and signature in your report and the lead declares it at merge. Test function names must be unique under `tests/`.

Done means: your tests pass, or skip with a reason, on both venvs. `scripts/gate.sh` is green, or the only failure is one the lead resolves at merge (interface declaration or map row), named in your report. Your report holds the commands you ran and their last lines, and what you could not verify and why. Commit on your branch; do not push or merge.
