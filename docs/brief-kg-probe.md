# KG-PROBE: make the K1 acceptance command runnable

Worker id `KG-PROBE`, branch `kg-probe`. Gate row K1 (`docs/boot-gate-kernel.md`) says: `python -m superinfer.kernels.probe --platform sm90 --require-role-table` prints 0 roles with `torch_*`. K7 uses `python -m superinfer.kernels.probe --json`. Today `superinfer/kernels/probe.py:134` `main()` parses no arguments, so both flags are silently ignored. On this SM89 card `_platform()` (`probe.py:53`) returns None and no role rows print at all. The command cannot show K1 here.

Task:
- Add argparse to `main()`: `--platform {sm90,sm100,ascend}` resolves roles for that platform whatever the device. On a CUDA device it uses detected build capabilities (as `probe_roles(..., statuses)` already does after cx-cand); with no device, static resolution. Keep the current default behaviour when the flag is absent.
- `--require-role-table`: after the rows, print one summary line `roles: N resolved, K torch fallbacks: <family/role[facts]>...` and exit 1 when K > 0 for the native family `deepseek_v4_1`. Port families are reported, not gating.
- `--json`: the current JSON-lines output, made explicit; the default output stays the same.
- Tests in `tests/server/kernels/test_probe.py` for each flag, with monkeypatched capability and device; no GPU needed.
- Run the real command on the CUDA venv and paste its summary line. Expected today: `attention` is the only V4.1 torch fallback, because FlashInfer is not installed here.

Your paths: `superinfer/kernels/probe.py`, `tests/server/kernels/test_probe.py`, `docs/reports/kg-probe.md`.

## Shared rules

Read `docs/brief-opt-tests-common.md` for the environment and test rules: the shared `.venv` (no torch); the CUDA venv at `/home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu` used read-only with `PYTHONPATH=$PWD`; one shared RTX 4070 Ti SUPER (SM89, 16 GB), so keep runs small; no network, no downloads, no venv, no `pip install`, no `vendor/` edits; numerics tests compare against a float32 torch reference with a tolerance and a one-line reason, and print the observed error. Its "Your rows" and map-status sections do not apply to you.

**You may create or edit only the files listed here. A test outside your paths is a defect you report, not a file you edit.**

Also: do not edit `docs/interface-surface.yaml`, `docs/interface-census.md`, `docs/kernel-test-map.md`, `bench/tox/model.py` (owner: TOX), `scripts/gate.sh` or `deepinfer/kernels.toml`. New helpers must be private (leading underscore): a new public symbol, or a changed public signature, makes `tests/server/test_interface_freeze.py` fail. If you truly need one, put the exact symbol and signature in your report and the lead declares it at merge. Test function names must be unique under `tests/`.

Done means: your tests pass, or skip with a reason, on both venvs. `scripts/gate.sh` is green, or the only failure is one the lead resolves at merge (interface declaration or map row), named in your report. Your report holds the commands you ran and their last lines, and what you could not verify and why. Commit on your branch; do not push or merge.
