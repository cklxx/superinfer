# OT-CACHE: numerics for the TileLang paged KV store and load kernels

Worker id `OT-CACHE`, branch `ot-cache`. `docs/reports/opt-tests-E.md` found no `tests/` numerical test of the standalone TileLang `store_kv_cache` / `store_cache` (`deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py`) and `load_paged_kv_cache` (`.../load_paged_kv_cache.py`) kernels. Those files have inline tests, which are outside the gate. The CUDA venv has `tilelang` 0.1.15.

Task: a new file `tests/server/kernels/numerics/test_glue_cache.py` (numerics style: `pytestmark = pytest.mark.numerics`, the `env` fixture, `env.check(..., tolerance=...)` with module-level tolerances). It covers:
- store then load round trips over the V4.1 KV record formats the engine uses (`cache_common.py` formats), page sizes, slot mappings with holes and `-1` padding;
- byte-exact checks where storage is exact, and dequantized error against float32 where it is FP8.

These are not `kernels.toml` options, so they get no `kernel_role` marker. `scripts/check_test_uniqueness.py` will report your file as not in the map (rule d) until the lead lists it. List your exact test function names in your report; names must start with `test_glue_cache_`. Run on the CUDA venv, paste observed errors, and give mutation evidence. If TileLang does not compile for SM89, record a skip with the compiler error and say so.

Your paths: `tests/server/kernels/numerics/test_glue_cache.py`, `docs/reports/ot-cache.md`.

## Shared rules

Read `docs/brief-opt-tests-common.md` for the environment and test rules: the shared `.venv` (no torch); the CUDA venv at `/home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu` used read-only with `PYTHONPATH=$PWD`; one shared RTX 4070 Ti SUPER (SM89, 16 GB), so keep runs small; no network, no downloads, no venv, no `pip install`, no `vendor/` edits; numerics tests compare against a float32 torch reference with a tolerance and a one-line reason, and print the observed error. Its "Your rows" and map-status sections do not apply to you.

**You may create or edit only the files listed here. A test outside your paths is a defect you report, not a file you edit.**

Also: do not edit `docs/interface-surface.yaml`, `docs/interface-census.md`, `docs/kernel-test-map.md`, `bench/tox/model.py` (owner: TOX), `scripts/gate.sh` or `deepinfer/kernels.toml`. New helpers must be private (leading underscore): a new public symbol, or a changed public signature, makes `tests/server/test_interface_freeze.py` fail. If you truly need one, put the exact symbol and signature in your report and the lead declares it at merge. Test function names must be unique under `tests/`.

Done means: your tests pass, or skip with a reason, on both venvs. `scripts/gate.sh` is green, or the only failure is one the lead resolves at merge (interface declaration or map row), named in your report. Your report holds the commands you ran and their last lines, and what you could not verify and why. Commit on your branch; do not push or merge.
