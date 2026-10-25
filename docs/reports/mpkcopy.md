# MPKCOPY — owned runtime and explicit configuration

The Mirage MPK source is maintained in `superinfer/mpk/runtime/`, with task headers
under `runtime/tasks/`. All 140 copied files carry the attribution required by the
[brief](../brief-mpkcopy.md); root `NOTICE` records their upstream paths, origin,
commit and license. The engine imports the package directly. Compiler include
paths and the V4.1 builders resolve packaged resources without a path environment
variable or a runtime download.

Serving choices now come from `ServerArgs`, engine configuration and one frozen
`LogSettings` value. CLI flags and programmatic construction share validation.
Worker spawn carries profile, attention, prefix-cache, startup deadline,
speculation and logging choices explicitly; MPK receives its configured batch
limit. Router deadlines and transfer leases are constructor arguments. Existing
refusals remain covered, including unsupported prefix caching, profiles, MPK
batch size and native transfer backends.

The only environment reads in the application are `CUDA_VISIBLE_DEVICES` and
`DEVICE_OFFSET`, supplied by the launcher. The adapter still writes the required
DeepInfer substrate switches before native imports; the copied multi-GPU helper
still sets NVSHMEM's library initialization values. These are outputs to external
runtimes, not configuration read from the user's environment. `deepinfer/` is
unchanged.

## Validation on 2026-10-25

- All three removal/count commands in the brief returned **0**.
- `.venv/bin/python -m pytest -q tests`: **60 passed**, with one upstream
  Starlette/AnyIO deprecation warning. No refusal case was deleted. The suite
  remains within the black-box policy's 60-case ceiling.
- `.venv/bin/python -m superinfer.mpk.builders.v41_moe --config
  tests/server/models/checkpoints/deepseek_v4_1/config.json --tokens 8 --print-plan`:
  exit **0**, valid JSON for **8 tokens, 40 layers and 480 operations**.
- Setuptools `build_py` resource check: all runtime sources and task headers,
  plus the MoE helper, copied successfully. Import and public MoE planning also
  succeeded from an isolated directory using that package build.
- The public Qwen plan CLI succeeded with **14,850 tasks** and relocated include
  paths. This is a CPU plan check.
- The prescribed `serve`, `short` and `speculation` synthetic smoke scenarios all
  reported `PASS`. They establish harness behavior, not device performance.
- Changed Python ranges were formatted. Ruff on changed noncopied files has no
  added diagnostics compared with base `4eb33f9` (154 baseline, 146 remaining); the new
  transfer-boundary test passes Ruff. Copied source retains upstream formatting.
  All 33 C/CUDA files under `csrc/` pass the repository formatting check, and
  `git diff --check` passes.

Native extension loading, native compilation and GPU execution remain unverified.
The native core binaries and compiler dependency headers were absent in the
original checkout and remain deployment prerequisites. No GPU correctness,
latency, throughput or physical HBM result is claimed here.
