# Preflight failure modes (item 6)

The six failures of 2026-10-27 were each produced on purpose on the desktop with no device, using a fake env, temp dirs
or PATH/PYTHONPATH stubs. Each one ends in a `FAIL <reason>` row and a FAIL verdict (`PREFLIGHT-NODE <stage>: FAIL`,
`PREFLIGHT-DESKTOP <stage>: FAIL`, `LAUNCH-EVIDENCE <stage>: NOT GREEN`). Every row has a test in
`tests/mpk/test_launch.py` (`test_mode_*`). The FAIL lines below were captured from those tests' helpers. Temp paths
are shortened to `$T`.

| mode | command (stub) | FAIL line |
|---|---|---|
| 1 TMPDIR on a disk the node lacks | `TMPDIR=/nonexistent-data/tmp scripts/preflight-node.sh single` | `FAIL tmpdir: TMPDIR=/nonexistent-data/tmp is not writable (no /nonexistent-data?) — export TMPDIR=/workspace/tmp` |
| 1 a stage script pins TMPDIR=/data | `PREFLIGHT_SCRIPTS=$T/pins scripts/preflight-node.sh single` (one script with `export TMPDIR=/data/tmp`) | `FAIL tmpdir-pins: $T/pins/bench-eight-w4a8.sh:3:export TMPDIR=/data/tmp — use: if [ -d /data ]; then export TMPDIR=/data/tmp; else export TMPDIR=${TMPDIR:-/workspace/tmp}; fi` |
| 2 mpirun missing | `MPIRUN=/nonexistent/mpirun scripts/preflight-node.sh eight` | `FAIL mpi: mpirun 'missing', mpi4py 'missing' — apt-get install -y openmpi-bin libopenmpi-dev; uv pip install mpi4py` |
| 2 mpi4py missing | `PYTHONPATH=$T/shadow scripts/preflight-node.sh eight` (`mpi4py` raises ImportError; stub Open MPI mpirun) | `FAIL mpi: mpirun 'mpirun (Open MPI) 4.1.6', mpi4py 'missing' — apt-get install -y openmpi-bin libopenmpi-dev; uv pip install mpi4py` |
| 3 z3 4.15, before the build | `PYTHONPATH=$T/shadow scripts/preflight-node.sh single` (`z3.get_version_string() == '4.15.3.0'`) | `FAIL python-deps: torch 2.14.1+cpu cuda None; z3 4.15.3.0: need a CUDA 12 torch — …; the core links libz3.so.4.16 — uv pip install z3-solver==4.16.0.0` |
| 3 z3 4.15 against a core that links 4.16 | the same, plus `MIRAGE_RT=$T/runtime … single --built` (core.so names `libz3.so.4.16`) | `FAIL core: $T/runtime/_native/core.cpython-312-x86_64-linux-gnu.so links libz3.so.4.16, python imports z3 4.15.3.0 — uv pip install z3-solver==4.16.0.0` |
| 4 core.so absent from the package | `MIRAGE_RT=$T/runtime scripts/preflight-node.sh single --built` (empty `_native`) | `FAIL core: no $T/runtime/_native/core.cpython-*.so — bash scripts/build-mirage-native.sh, then check its install step ran` |
| 4 libz3 not shipped beside core.so | the same, with core.so but no `_native/lib/libz3.so.4.16` | `FAIL core: $T/runtime/_native/core.cpython-312-x86_64-linux-gnu.so links libz3.so.4.16, absent from $T/runtime/_native/lib — bash scripts/build-mirage-native.sh` |
| 5 rank cache inside the snapshot | `W4A8_LOCAL_DIR=/workspace/src RANK_CACHE=/workspace/src scripts/preflight-node.sh eight` | `FAIL snapshot: RANK_CACHE /workspace/src is inside W4A8_LOCAL_DIR /workspace/src — RANK_CACHE=/workspace/rank-cache, the bench's --model` |
| 6 stale `[layout …]` verdict, rehearsal | `PREFLIGHT_REHEARSAL="echo '…[layout (8, 8, 8)]; layouts (1, 1, 1), (8, 8, 8)'" scripts/preflight-desktop.sh single` | `FAIL rehearsal: exit 0; last line BENCH-W4A8: DRY-RUN PASS mpk/cpu ... ttft 9.1 ms [layout (8, 8, 8)]; layouts (1, 1, 1), (8, 8, 8); want /^BENCH-W4A8: DRY-RUN PASS .*\[layout \(1, 1, 1\)\]/` |
| 6 a PASS that is not the last line | `PREFLIGHT_REHEARSAL="echo '<PASS [layout (1, 1, 1)]>'; echo 'BENCH-W4A8: FAIL RuntimeError: boom'" …` | `FAIL rehearsal: exit 0; last line BENCH-W4A8: FAIL RuntimeError: boom; want /^BENCH-W4A8: DRY-RUN PASS .*\[layout \(1, 1, 1\)\]/` |
| 6 stale verdict as evidence | `python -m scripts.launch_guard evidence single $T/run` (console.txt ends `[layout (8, 8, 8)]`, another run's ttft) | `FAIL layout: no [layout (1, 1, 1)] in the BENCH-W4A8 line; the line's ttft 19300.0 ms is not report.jsonl's 19300.1 ms: console.txt is from another layout or run` |
| 7 NVSHMEM/MPI compile files missing | `scripts/preflight-node.sh eight` on the desktop as it is (no NVSHMEM, no mpicc) | `FAIL compile-paths: missing /usr/include/nvshmem_12/nvshmem.h, /usr/lib/x86_64-linux-gnu/libnvshmem_device.a, /usr/lib/x86_64-linux-gnu/libnvshmem_host.so, /usr/include/mpi.h, /usr/lib/libmpi.so, mpic++ (nvcc -ccbin) — bash scripts/node-bootstrap.sh --stage eight (NVSHMEM wheel), apt-get install -y libopenmpi-dev, or set MPK_NVSHMEM_INC/LIB, MPK_MPI_INC/LIB` |
| 8 a four-card stage on the wrong instance | `MODEL_DIR=/data/tmp scripts/preflight-node.sh four` on the desktop (1 x RTX 4070 Ti SUPER, sm 8.9) | `FAIL gpus: 1 visible (need 4), not sm90/140 GB: 0  — wrong instance, destroy it` and `FAIL fabric: nvidia-smi topo -m: '1 3' (rows, non-NVLink links) — wrong instance, destroy it` |
| 8 four cards without NVLink | the same with a stub `nvidia-smi` on PATH: 4 x `9.0, 143771`, every peer link `SYS` | `FAIL fabric: nvidia-smi topo -m: '4 12' (rows, non-NVLink links) — wrong instance, destroy it` (all `NV18`: `OK fabric: all 12 peer links NVLink`) |
| 8 four without MPI, NVSHMEM or the snapshot | `MODEL_DIR=/data/tmp scripts/preflight-node.sh four` | `FAIL mpi: mpirun 'missing', mpi4py 'missing' — …`, `FAIL compile-paths: missing … — bash scripts/node-bootstrap.sh --stage four (NVSHMEM wheel), …`, `FAIL snapshot: W4A8_LOCAL_DIR unset: …` |
| 9 four with too little host RAM for the Engram tables | `MODEL_DIR=/data/tmp scripts/preflight-node.sh four` on the desktop (31 GB) | `FAIL host-memory: Engram tables 202758032400 B + 10% = 223033835640 B pinned; MemAvailable <free> B — a node with >= 224 GB free RAM` (a `MEMINFO` stub with 1.9 TB: `OK host-memory`) |

## What changed so each mode is caught

- **1** `bench-eight-w4a8.sh`, `bench-dspark.sh` and `execute-dspark.sh` exported `TMPDIR=/data/tmp` unconditionally,
  so a node with a good TMPDIR still got /data/tmp. They now use the `bench-w4a8.sh` form. The `tmpdir-pins` row and
  `test_mode_tmpdir_pinned_by_a_stage_script` (OK on the tree, FAIL on a stub script) refuse it from now on.
  `scripts/bench_eight_w4a8.py:411` still prints a literal `TMPDIR=/data/tmp` log line. That file belongs to eight
  and was not edited here.
- **2** `MPIRUN` overrides the binary, so the test does not depend on what this host has installed.
- **3** `python-deps` used to stop at the first problem: a CPU torch hid the z3 one. It now lists every problem.
  `--built` reads the `libz3.so.X.Y` that core.so names and requires python's z3 to be that version.
- **4** `preflight-node.sh STAGE --built` adds the `core` row (core.so in `_native`, and its libz3 in `_native/lib`).
  `node-bootstrap.sh` runs it right after `build-mirage-native.sh`. Before this, nothing in preflight-node looked for
  core.so; it ran only in `node-preflight.sh`, which uses its own row format.
- **5** a new `snapshot` row for eight compares `RANK_CACHE` (the bench's `--model`, default `$MODEL_DIR/rank-cache`)
  with `W4A8_LOCAL_DIR`. An unset `W4A8_LOCAL_DIR` is also a FAIL, since the stage links the snapshot.
  `bench_eight_w4a8.refuse_cache_inside_snapshot` still refuses at run time. The preflight now refuses before the
  build as well.
- **6** desktop `check` grepped for a matching line anywhere in the output, though its comment said "last line". It
  now matches only the last line. The single rehearsal is now `bench-w4a8.sh --dry-run --layout single`, which is
  what the node prints, and it must carry `[layout (1, 1, 1)]`. Before, it ran `smoke-w4a8.sh`, whose line has no
  layout. `launch_guard evidence` has a `layout` row: a BENCH-W4A8 verdict must name the stage's layout, and its
  ttft must equal report.jsonl's as a number (`float`), so `19335.60` matches `19335.6` and
  `19335.6` does not match `19335.600000000002` (`test_the_layout_row_compares_ttft_as_a_number`).

Tests (black-box; each drives a preflight script or `launch_guard` and asserts on the line it prints):
`.venv/bin/python -m pytest -q -p no:cacheprovider tests/mpk/test_launch.py` → `32 passed in 33.74s`.
Gate: `bash /data/tmp/si-briefs/bb-gate.sh` → `BB-GATE: PASS at 86d2140` (this doc uncommitted at the time).
- **7** found offline on 2026-10-27 by compiling rank 0 of the (8, 8, 8) cut for sm_90a: a world > 1 build needs
  nvshmem.h, libnvshmem_device.a, libnvshmem_host.so, mpi.h, libmpi.so and mpic++, and 63af900 looks for them at fixed
  paths that nothing installed. `compile_paths.py` resolves them (MPK_* env, then the nvidia-nvshmem wheel and
  `mpicc --showme`, then the defaults), `node-bootstrap.sh --stage eight` installs the wheel, and the
  `compile-paths` row asks that same resolver. With the wheel and an Open MPI on PATH/PYTHONPATH the row is
  `OK compile-paths: nvshmem.h, libnvshmem_device.a, libnvshmem_host.so, mpi.h, libmpi.so, mpic++`. Captured from
  the CLI, not a test (the 12:20 black-box rule).
- **8** `four` (4×H200) is a stage of `preflight-node.sh` and `node-bootstrap.sh --stage`, with the rows `eight`
  has: mpi, compile-paths, snapshot, and the NVLink fabric for 4 cards (12 peer links). Its disk is 540 GB, like
  `eight`: the rank dirs link the 510.3 GB snapshot, and `--copy` would be 4 x 127.15 GB = 508.6 GB. The fabric row
  used to read eight fixed columns of `nvidia-smi topo -m`; with 4 GPUs those include the CPU/NUMA affinity
  columns, so it now reads `CARDS` columns. Stub check for eight: `OK fabric: all 56 peer links NVLink`, unchanged.
- **9** `four` runs Engram with its tables host-resident: one copy per node, mapped from the snapshot and
  page-locked (`engram_host`). The `host-memory` row takes the table bytes from `engram_host --config <release>
  --world 4` (202,758,032,400 B), adds 10%, and needs that much `MemAvailable`, printing the numbers either way.
  Not `ulimit -l`: on the desktop's 4070 Ti, 2.5 GiB was cudaHostRegister'ed and read by a kernel under
  `ulimit -l` 8192 (the driver pins, not mlock).
