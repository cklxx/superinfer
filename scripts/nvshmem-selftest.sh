#!/usr/bin/env bash
# NVSHMEM allreduce self-test, about a minute on the node, before the release load and compile:
#   scripts/nvshmem-selftest.sh                 # build, then mpirun -n ${WORLD:-4} under timeout ${SELFTEST_TIMEOUT:-120}
#   scripts/nvshmem-selftest.sh --compile-only  # build only (any host with nvcc, the NVSHMEM wheel and mpic++)
# scripts/nvshmem-selftest.cu runs the megakernel's own nvshmem_tile_allreduce (tasks/hopper/allreduce.cuh) on 40
# teams split as persistent_kernel.cuh does, 81 allreduces per team, and checks every sum. Built NVSHMEM_BUILD_P2P_ONLY
# as the megakernel is (persistent_kernel.py); it prints the job's NVSHMEM connectivity and fails one that is not P2P
# with atomics, which the megakernel's init_kernel would trap on. Two facts first, each its own line:
#   NVLS: yes|no                              NVLink multicast on the job's teams
#   P2P-atomics: all pairs|missing <a-b> ...  device atomics into every other PE's memory, exact both ways
# then the last line:
#   NVSHMEM-SELFTEST: PASS|FAIL <PEs>, ..., NVLS yes, ..., allreduce nvls, max |err| ...   (run, NVSwitch box)
#   NVSHMEM-SELFTEST: PASS <PEs>, NVLS no, P2P atomics all pairs ...: allreduce oneshot ... (run, NVL box: no NVLS,
#                     which the one-shot P2P allreduce, MPK_ALLREDUCE=oneshot, does not need)
#   NVSHMEM-SELFTEST: COMPILED <binary> (sm_90a, <bytes> B)                            (--compile-only)
# The NVSHMEM and MPI directories resolve as the megakernel's compile does (superinfer.mpk.adapters.mirage.compile_paths:
# MPK_NVSHMEM_INC/LIB, MPK_MPI_INC/LIB, else the nvidia-nvshmem wheel and mpicc --showme); nvcc is $CUDA_HOME/bin/nvcc.
set -uo pipefail
if [ -d /data ]; then export TMPDIR=/data/tmp; else export TMPDIR=${TMPDIR:-/workspace/tmp}; fi  # a node has no /data
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$ROOT/.venv/bin/python}
RT=$ROOT/superinfer/mpk/adapters/mirage/runtime
say() { echo "NVSHMEM-SELFTEST: $*"; }
compile_only=0
case "${1:-}" in
  --compile-only) compile_only=1 ;;
  "") ;;
  *) say "FAIL usage: $0 [--compile-only]"; exit 2 ;;
esac
NVCC=${CUDA_HOME:+$CUDA_HOME/bin/}nvcc
command -v "$NVCC" > /dev/null || { say "FAIL no nvcc ($NVCC; set CUDA_HOME)"; exit 1; }
paths=$("$PY" -c 'from superinfer.mpk.adapters.mirage import compile_paths as c; r = c.resolve(); print(" ".join(r[k] for k in ("nvshmem_inc_path", "nvshmem_lib_path", "mpi_inc_path", "mpi_lib_path")))') \
  || { say "FAIL compile_paths did not resolve"; exit 1; }
read -r NVSHMEM_INC NVSHMEM_LIB MPI_INC MPI_LIB <<< "$paths"
OUT=${SELFTEST_DIR:-$(mktemp -d "$TMPDIR/nvshmem-selftest.XXXXXX")}
mkdir -p "$OUT"
BIN=$OUT/nvshmem-selftest
log=$OUT/nvcc.log
if ! "$NVCC" "$ROOT/scripts/nvshmem-selftest.cu" -o "$BIN" -O3 -std=c++17 -rdc=true -ccbin=mpic++ \
    -gencode=arch=compute_90a,code=sm_90a -DUSE_NVSHMEM -DNVSHMEM_BUILD_P2P_ONLY -DMPK_TARGET_CC=90 \
    -DMIRAGE_BACKEND_USE_CUDA -DNDEBUG \
    --expt-relaxed-constexpr -I"$RT" -I"$RT/include" -I"$RT/include/mirage/persistent_kernel" \
    -I"$RT/deps/cutlass/include" -I"$RT/deps/cutlass/tools/util/include" -I"$NVSHMEM_INC" -I"$MPI_INC" \
    -L"$NVSHMEM_LIB" -L"$MPI_LIB" -lnvshmem_host -lnvshmem_device -lmpi -lcuda \
    -Xlinker --disable-new-dtags -Xlinker -rpath -Xlinker "$NVSHMEM_LIB" -Xlinker -rpath -Xlinker "$MPI_LIB" \
    > "$log" 2>&1; then
  tail -n 5 "$log"
  say "FAIL nvcc (log $log)"
  exit 1
fi
if [ "$compile_only" = 1 ]; then
  say "COMPILED $BIN (sm_90a, $(stat -c %s "$BIN") B)"
  exit 0
fi
command -v mpirun > /dev/null || { say "FAIL mpirun missing from PATH"; exit 1; }
WORLD=${WORLD:-4}
limit=${SELFTEST_TIMEOUT:-120}
run=$OUT/run.log
timeout --signal=TERM --kill-after=10 "$limit" mpirun -n "$WORLD" "$BIN" > "$run" 2>&1
rc=$?
grep -vE '^(NVSHMEM-SELFTEST|NVLS|P2P-atomics):' "$run" | tail -n 5
grep -E '^(NVLS|P2P-atomics): ' "$run"
line=$(grep '^NVSHMEM-SELFTEST:' "$run" | tail -n 1)
if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
  say "FAIL timed out after $limit s: $WORLD PEs, 40 teams, the allreduce or its setup hangs (log $run)"
  exit 1
fi
if [ -n "$line" ]; then
  echo "$line"
  [ "$rc" -eq 0 ] && [[ "$line" == "NVSHMEM-SELFTEST: PASS"* ]] && exit 0
  exit 1
fi
say "FAIL mpirun exited $rc with no verdict (log $run)"
exit 1
