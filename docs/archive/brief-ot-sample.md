# OT-SAMPLE: numerics for engram and sampling/argmax kernels

Worker id `OT-SAMPLE`, branch `ot-sample`. `docs/reports/opt-tests-E.md` found no GPU numerics under `tests/` for engram (`engram_hash`, `engram_gate_fwd`, `fused_weight`; see `tilelang_ops/gather_engram_tokens_zos.py` and the engram callers in `deepinfer/`) or for sampling (`tilelang_ops/random_sampling.py`, `tilelang_ops/fused_sample.py`, greedy argmax). The CUDA venv has `tilelang` 0.1.15.

Task: a new file `tests/server/kernels/numerics/test_glue_sample.py` (numerics style as in the common brief). Each test compares the engine kernel against a float32 torch reference:
- engram hash: exact;
- gate/weight: a stated tolerance;
- greedy and argmax: exact, including ties (document the tie rule);
- random sampling: either a fixed-seed exact match against a torch re-implementation of the same Gumbel or exponential trick, or a statistical test with a stated false-alarm rate (chi-square on a small vocab over enough draws, kept under 10 s);
- top-k/top-p masking: exact set equality.

These are not `kernels.toml` options, so they get no `kernel_role` marker. `scripts/check_test_uniqueness.py` will report your file as not in the map (rule d) until the lead lists it. List your exact test function names in your report; names must start with `test_glue_sample_`. Run on the CUDA venv, paste observed errors, and give mutation evidence. If a kernel cannot run on SM89, record a skip with the reason.

Your paths: `tests/server/kernels/numerics/test_glue_sample.py`, `docs/reports/ot-sample.md`.

## Shared rules

Read `docs/brief-opt-tests-common.md` for the environment and test rules: the shared `.venv` (no torch); the CUDA venv at `/home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu` used read-only with `PYTHONPATH=$PWD`; one shared RTX 4070 Ti SUPER (SM89, 16 GB), so keep runs small; no network, no downloads, no venv, no `pip install`, no `vendor/` edits; numerics tests compare against a float32 torch reference with a tolerance and a one-line reason, and print the observed error. Its "Your rows" and map-status sections do not apply to you.

**You may create or edit only the files listed here. A test outside your paths is a defect you report, not a file you edit.**

Also: do not edit `docs/interface-surface.yaml`, `docs/interface-census.md`, `docs/kernel-test-map.md`, `bench/tox/model.py` (owner: TOX), `scripts/gate.sh` or `deepinfer/kernels.toml`. New helpers must be private (leading underscore): a new public symbol, or a changed public signature, makes `tests/server/test_interface_freeze.py` fail. If you truly need one, put the exact symbol and signature in your report and the lead declares it at merge. Test function names must be unique under `tests/`.

Done means: your tests pass, or skip with a reason, on both venvs. `scripts/gate.sh` is green, or the only failure is one the lead resolves at merge (interface declaration or map row), named in your report. Your report holds the commands you ran and their last lines, and what you could not verify and why. Commit on your branch; do not push or merge.
