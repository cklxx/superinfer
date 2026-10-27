# Packed codegen gate: dispatch, artifact checks, and clean build

Fresh local clone/build **exit 0**; the complete packed fixture generated CUDA
and compiled to an **SM90a launcher, exit 0**. No node was rented and no GPU
code was loaded or launched. H200 determinism remains unmeasured.

1. **The `code.e` is reachable.** With the pinned Mirage commit plus patches
   0001–0007, `src/kernel/task_register.cc:6102` encloses the linear call:

   ```cpp
   int TaskRegister::register_v41_linear_packed_sm90_task(
       threadblock::Graph const &bgraph, std::vector<int> const &params) {
     // Validate/split operands and derive shape/stride/template parameters.
     // ...
     code.e("kernel::v41_linear_packed_hopper_impl<bfloat16, $, $, $, $, $, $, "
            "$>(",
            batch, rows, k, fmt, x_stride,
            v41_row_stride(output_ops[0]), res_stride);
     // Emit input/output pointer arguments.
     // ...
     return register_task_variant(TASK_V41_LINEAR_PACKED_SM90, code.to_string());
   }
   ```

   This is the actual emission at line 6135, with no preprocessor guard around
   the packed functions. MoE is in `register_v41_moe_packed_sm90_task` at line
   6152, emitting `v41_moe_packed_hopper_impl` at line 6195. These are dynamic
   task variants, not the neighboring static-megakernel trap registrations.

   The production path is `wire._linear_packed` / `wire._moe_packed` →
   `PersistentKernel.v41_linear_packed_layer` / `v41_moe_packed_layer` →
   `_v41_task` → native `Graph::register_task_for_op`. Its name dispatch at
   `src/kernel/graph.cc:878` and `:882` calls the two enclosing functions and
   assigns task types 176 and 177. Patch 0004 contains both dispatch and bodies;
   patch 0005 extends the MoE expert range.

   The new `check-mirage-packed.py --dry-run` drives all **196 fixture ops**
   through production registrars with header-derived packed weights on meta
   tensors. With `MIRAGE_BACKEND_USE_CUDA=1`, the fresh core emitted **13,696
   packed linear tasks and 1,824 packed MoE tasks**. The actual archive build
   also has `-DMIRAGE_BACKEND_USE_CUDA` in its CMake compile definitions; setting
   the environment variable alone is not what enables that C++ macro.

2. **The old helper scanned both artifacts.** `build-mirage-native.sh` passed
   `libmirage_runtime.a` for its stale-archive check, then the built extension
   before/after relinking. Preflight passed the installed extension. The helper
   used `grep -aFq`, not `nm`: the `_impl` names are codegen text, not host ELF
   function symbols.

   `task_register.cc` is compiled into the archive, which is linked into the
   extension. In this fresh build both complete strings are present in **both**
   artifacts. There is no inherent archive-versus-extension impossibility.
   Conversely, `nm` finding a registration function does not prove the contents
   of the CUDA it emits. The destroyed node's precise binary condition remains
   unreproduced; this run does not establish why its complete strings were absent.

3. **The replacement gate tests emitted code.** Optimized ELF storage of a
   source literal is not a stable interface. Both build and preflight now call
   `packed_codegen_check`, invoking the installed native core in a fresh Python
   process. It requires packed task types in the generated task graph, both
   `kernel::v41_*_packed_hopper_impl<...>` calls in the generated CUDA, and no
   build-only trap. Missing dispatch or emission fails the gate. No ELF-string
   precondition remains.

   There is no packed-kernel substitution: the production W4A8 registrars still
   pass uint8 E4M3/E2M1 codes, UE8M0 row scales and the existing shape/stride
   template arguments to the same task implementations. The full fixture's
   generated CUDA, with the production launcher body and compile flags, compiled
   successfully for `compute_90a/sm_90a`. This establishes compiler acceptance of
   the emitted kernel, not numerical correctness or device determinism.

The build also redirects unset or `/data` compiler scratch to `/tmp`, installs
**CMake 3.31.10** in its private build venv by default (and rejects a supplied
CMake outside 3.31), and uses that venv's **`libz3.so.4.16`**. The latter is also
bundled beside libcudart in `_native/lib`, matching the extension's measured
`DT_NEEDED=libz3.so.4.16` and `$ORIGIN/lib` runpath. Archive/core reuse is checked
against patch/build provenance and artifact digests; the archive digest is part
of extension provenance. An old archive without that provenance is rebuilt.

The fresh scratch directory is
`/home/ckl/.cache/superinfer/cx1-packed-clean-2zoyE5`. It started with a new repo
clone, empty native build directory, no installed native artifacts, and a new
build-only venv. Only the existing runtime interpreter, CUDA toolkit, compiler
and download caches were reused. All seven patches and pinned submodules were
applied/fetched by the build script.

The build command, after cloning this worktree and copying its four modified
scripts into the clone, was:

```bash
task_scratch=/home/ckl/.cache/superinfer/cx1-packed-clean-2zoyE5
CUDA_VISIBLE_DEVICES='' MIRAGE_BACKEND_USE_CUDA=1 TMPDIR=/data/tmp \
  CUDA_HOME=/home/ckl/.cache/superinfer/cuda-12.8 \
  PY=/home/ckl/projects/superinfer/.venv/bin/python \
  BUILD_ROOT="$task_scratch/build" JOBS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  bash "$task_scratch/repo/scripts/build-mirage-native.sh"
```

It exited **0** and printed `TMPDIR=/tmp`, CMake **3.31.10**, four native builds,
five library/core installs, and the successful full-fixture emission. The same
command again exited **0**, with every artifact unchanged. CPU bootstrap
preflight exited **0**, including actual packed emission.

The compile check used the freshly built and installed core in that clone:

```bash
cd "$task_scratch/repo"
TMPDIR=/tmp CUDA_VISIBLE_DEVICES='' MIRAGE_BACKEND_USE_CUDA=1 \
  CUDA_HOME=/home/ckl/.cache/superinfer/cuda-12.8 NVCC_CCBIN=/usr/bin/g++-14 \
  PATH="/home/ckl/.cache/superinfer/cuda-12.8/bin:$PATH" \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/ckl/projects/superinfer/.venv/bin/python - --compile-only \
    --output-dir "$task_scratch/compiled-fixture" < scripts/check-mirage-packed.py
```

Exit **0**, producing `compiled-fixture/test_rank0.cu`,
`task_graph_rank0.json`, and
`mpk_launcher_rank0.cpython-312-x86_64-linux-gnu.so` (**2,888,656 bytes**).
Build, repeat-build, preflight and compile logs are retained in the scratch root
as `build.log`, `unchanged.log`, `preflight.log` and `compile.log`. The build
also retains its emission evidence in `build/packed-codegen/`.

Targeted verification on the worktree:

```text
tests/mpk/test_node_bootstrap.py tests/mpk/test_run_preflight.py:
17 passed

tests/mpk/test_packed.py tests/mpk/test_wire.py tests/mpk/test_tma_native_plan.py:
42 passed
```

The node tests include native full-fixture emission and rejection of missing
linear/MoE calls, missing task dispatch, and trap emission, plus scratch defaults
and child-process failure propagation. Bash syntax, Python lint (`E9,F,I,B`)
and `git diff --check` passed.
