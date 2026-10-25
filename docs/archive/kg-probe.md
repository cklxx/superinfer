# KG-PROBE acceptance

Completed on branch `kg-probe`, starting at `9a90ae2`, on 2026-10-25.

The module command now accepts `--platform {sm90,sm100,ascend}`,
`--require-role-table`, and `--json`. Platform overrides affect role resolution;
package probe rows retain the actual device capability and architecture status.
CUDA role resolution includes detected build capabilities, while no-device
resolution stays static. Default output remains JSON lines, including the
existing absence of role rows on an unsupported device without an override.

The required-role summary counts every resolved `(family, role, facts)` row
(`kernel is not None`) and every torch fallback, including ports. Only
`deepseek_v4_1` torch fallbacks cause exit 1. Each fallback label includes sorted
call facts, with `[]` for no facts. Combining `--json` and
`--require-role-table` prints JSON rows followed by the requested text summary.

Argument parsing lives in private `_main(argv)` to preserve the frozen
`main() -> None` signature and existing direct Python callers, which run the
default probe without consuming their caller's command-line arguments. The
module entry point passes the real CLI arguments. No public interface or map
declaration is needed at merge.

## Validation

All commands ran from this worktree. The CUDA venv was used read-only with
`PYTHONPATH=$PWD`; no installation or downloads were performed.

| Command | Last line / result |
| --- | --- |
| `scripts/gate.sh` before edits | `1161 passed, 224 skipped, 1 warning in 42.66s`; exit 0 |
| `.venv/bin/python -m pytest -q tests/server/kernels/test_probe.py -p no:cacheprovider` | `44 passed, 1 warning in 0.30s`; exit 0 |
| `PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python -m pytest -q tests/server/kernels/test_probe.py -p no:cacheprovider` | `44 passed, 1 warning in 0.40s`; exit 0 |
| `.venv/bin/python scripts/check_test_uniqueness.py --worker KG-PROBE -v` | `kernel test map: 72 option rows, 28 covered, 0 pending, 44 gap; 28 numerics test functions; 0 errors`; exit 0 |
| `scripts/gate.sh` after code changes | `1190 passed, 224 skipped, 1 warning in 42.26s`; exit 0 |
| `git diff --check` | No output; exit 0 |

The warning in both environments is the existing Starlette/AnyIO
`BlockingPortal` deprecation. The final gate includes interface-freeze checks.
New test names are unique under `tests/`.

Tests simulate absent CUDA, SM89, SM90, and SM100 and control build capability
detection. They cover all explicit platforms, untouched actual device statuses,
static resolution, default/explicit JSON equivalence, native and port fallback
combinations, repeated roles with different facts, unmatched rows, and parser
errors/help before device probing. These are CLI/resolver tests and require no
GPU or numerical tolerance.

Regression evidence: temporarily restored only `superinfer/kernels/probe.py`
from `git show 9a90ae2:superinfer/kernels/probe.py`, then ran:

```sh
.venv/bin/python -m pytest -q tests/server/kernels/test_probe.py \
  -k test_probe_cli_module_entry_enforces_static_native_fallbacks -p no:cacheprovider
```

Result: `1 failed, 43 deselected, 1 warning in 0.10s`, exit 1. The original module
ignored the flags and returned 0 where the test requires 1. The updated source
was restored in `finally` before the final gate.

## Real CUDA command

```sh
PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python \
  -m superinfer.kernels.probe --platform sm90 --require-role-table
```

Last line, exit **1**:

```text
roles: 47 resolved, 1 torch fallbacks: deepseek_v4_1/attention[]
```

Probe rows report actual capability `[8, 9]`. The attention row selects
`torch_sparse_attention`, and the FlashInfer package probe reports
`ModuleNotFoundError: No module named 'flashinfer'`. The candidate indexer selects
`triton_candidate_mqa_logits`, confirming detection of the installed build.

K1 is now runnable and correctly remains red for the expected missing FlashInfer
capability. This command checks imports and resolution; it does not execute
kernels or establish SM90 correctness, performance, or K7 readiness on H200.
Several non-torch selections still report unavailable packages or unsupported
architectures in their rows. No H200 is available for device validation here.
No out-of-scope code/test defects or merge-time declaration changes were found.
