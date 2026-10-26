# CX1: fresh-clone CPU node bootstrap

Verified code: `7da1c99`, based on merged repo `3e0279b`. No rental or GPU workload was used.

`bash scripts/node-bootstrap.sh` now supplies the node defaults, creates the repo Python 3.12 venv if needed,
installs runtime dependencies there, clones absent Mirage source, builds the pinned patched core and finishes at
the five bootstrap preflight rows. `PY` selects the same node interpreter in bootstrap, build ABI selection and
preflight. The build-only compiler venv is private and is never selected for node runtime checks.

## Fresh clone

```bash
export TMPDIR=/data/tmp
task_scratch=$(mktemp -d /data/tmp/cx1-boot-XXXXXX)
git clone --quiet --no-hardlinks /home/ckl/projects/superinfer-wt/CX1 "$task_scratch/repo"
cd "$task_scratch/repo"
export CUDA_VISIBLE_DEVICES=''
export CUDA_HOME=/home/ckl/.cache/superinfer/cuda-12.8
export MIRAGE_SRC="$task_scratch/mirage"
export BUILD_ROOT="$task_scratch/build"
export JOBS=4
unset PY
set -o pipefail
bash scripts/node-bootstrap.sh --cpu 2>&1 | tee "$task_scratch/bootstrap.log"
```

Actual scratch directory: `/data/tmp/cx1-boot-1ocZuR`. Before running, the clone had no `.venv`, native core,
installed native headers, external Mirage source or native build directory. The existing host CUDA toolkit and
compiler tools were reused; native artefacts were built from scratch. Mirage was cloned automatically and pinned
to `63af900000d8928a885f7af7889a3448621e18a9`; all seven repository patches applied, including `0004`. CUTLASS,
JSON and Z3 were fetched at `f3fde58`, `8c391e0` and `f9176fb` respectively.

Exit **0**, with these five rows:

```text
python / dependencies  OK (PY=/data/tmp/cx1-boot-1ocZuR/repo/.venv/bin/python; torch 2.8.0+cpu; z3 4.16.0; flashinfer SKIPPED: --cpu, GPU-only dependency)
native artefacts       OK (libabstract_subexpr.so=3124592 libformal_verifier.so=3394024 deps/=181439465 core.cpython-312-x86_64-linux-gnu.so=10774824)
native import          OK (PY=/data/tmp/cx1-boot-1ocZuR/repo/.venv/bin/python; persistent_kernel imported)
sm90 device            SKIPPED (--cpu: CPU rehearsal; no CUDA device queried or launched)
packed tasks           OK (native codegen emitted v41_linear_packed_hopper_impl v41_moe_packed_hopper_impl (meta tensors, target_cc=90))

NODE-PREFLIGHT: PASS (CPU rehearsal; SM90 readiness not checked)
```

`git status --porcelain=v1` in the scratch clone remained empty.

## Packed-task diagnosis and recovery

Patch `0004` reaches `TaskRegister` through the graph registrations and emits both
`kernel::v41_linear_packed_hopper_impl<...>` and `kernel::v41_moe_packed_hopper_impl<...>`. Both symbol names in the
old preflight are correct. The new check demonstrates actual native emission through FP8 linear and FP4 MoE
registrations with meta tensors, rather than inferring that from patch presence or binary strings alone.

The destroyed instance's core is unavailable, so its exact binary failure cannot be established retrospectively.
The reproducible gap in the old build was that "source unchanged" certified the patched source, while a cached
extension was accepted by timestamps without checking its codegen contents or patch provenance.

After the successful fresh run, I replaced `v41_moe_packed_hopper_impl` with an equal-length invalid string in
both the cached and installed core. I made the cached core newer than all dependencies and updated its provenance
digest to match, keeping the source and its patch stamp unchanged. This isolates the content check from both
timestamp and provenance checks.

Preflight exited **1**, with the expected negative-test diagnostic:

```text
packed tasks           FAIL (superinfer/mpk/adapters/mirage/runtime/_native/core.cpython-312-x86_64-linux-gnu.so missing codegen symbol(s): v41_moe_packed_hopper_impl) — bash scripts/build-mirage-native.sh (applies 0004 and rebuilds stale cores)
```

The same `bash scripts/node-bootstrap.sh --cpu` then exited **0**. Its output included:

```text
build-mirage-native: source: 63af900000d8928a885f7af7889a3448621e18a9 + 7 patch(es), unchanged
build-mirage-native: rebuilding core.cpython-312-x86_64-linux-gnu.so: missing codegen symbol(s): v41_moe_packed_hopper_impl
build-mirage-native: core.cpython-312-x86_64-linux-gnu.so: built
```

All five rows returned to OK/SKIPPED, including actual emission of both packed calls. A subsequent unchanged
bootstrap also exited **0**, reporting nothing rebuilt for both Rust libraries, the static archive and the core,
with all four installs unchanged. Logs remain alongside `bootstrap.log` as `stale-preflight.log`, `recovery.log`
and `unchanged.log`.

## Targeted checks

```text
.venv/bin/python -m pytest -q tests/mpk/test_node_bootstrap.py tests/mpk/test_run_preflight.py
9 passed in 6.33s
```

These cover exported defaults, caller-directory independence, propagated overrides, each missing packed symbol,
the interpreter name on a failed import, and existing serving preflight refusal behavior. Bash syntax checks and
`git diff --check` also passed. CPU validation does not establish SM90 execution or full checkpoint readiness;
passing a model directory retains the full eight model/W4A8 preflight checks.
