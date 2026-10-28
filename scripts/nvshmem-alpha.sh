#!/usr/bin/env bash
# NVSHMEM allreduce latency (alpha) on the node, about a minute, for the bench's collective share of ITL:
#   scripts/nvshmem-alpha.sh                 # build, then mpirun -n ${WORLD:-4} under timeout ${ALPHA_TIMEOUT:-180}
#   scripts/nvshmem-alpha.sh --compile-only  # build only (any host with nvcc, the NVSHMEM wheel and mpic++)
#   scripts/nvshmem-alpha.sh --variant split [--compile-only]  # the oneshot's phases instead (below)
# scripts/nvshmem-alpha.cu times the megakernel's own collectives at WORLD PEs: the NVLS tile allreduce of the
# 1x5120 bf16 stream (40 tiles on 40 teams), the 1x32 argmax variant, and MPK_ALLREDUCE=allgather's put + reduction,
# then (after that verdict, so a hang there loses nothing) MPK_ALLREDUCE=oneshot's put + local sum (patch 0030),
# each as latency (chained: each allreduce's input from the previous output; the report's alpha_us) and pipelined
# (back to back, steady-state throughput).
# Without NVLS (an H200 NVL node: NVLink bridges, no NVSwitch) nvls and argmax are n/a and oneshot, the collective
# such a node runs, is timed in the main pass instead: the report's alpha_us is oneshot's ("collective": "oneshot").
# It writes the report the bench reads to ${ALPHA_JSON:-<out>/alpha-measured-<WORLD>xh200.json}; commit it as
# docs/reports/artifacts/alpha-measured-4xh200.json for bench-eight-w4a8.sh --world 4. Last line:
#   NVSHMEM-ALPHA-ONESHOT: PASS|FAIL <PEs> PEs, latency (pipelined) p50: oneshot ... <us> (<us>) vs nvls ...
#   NVSHMEM-ALPHA: PASS|FAIL <PEs> PEs, latency (pipelined) p50: nvls ... <us> (<us>; ...), argmax ..., allgather ...
#   NVSHMEM-ALPHA: COMPILED <binary> (sm_90a, <bytes> B)                                         (--compile-only)
# ALPHA_TILES="128 512 640" (default 128) also builds and runs the binary at each further tile width (columns per tile
# task: 10 tiles of 512, 8 of 640 against wire.py's 40 of 128), after the main run, each printed as
#   NVSHMEM-ALPHA-TILE <cols>: <its NVSHMEM-ALPHA-ONESHOT line> | <its NVSHMEM-ALPHA line>
# for the A/B of fewer, bigger tiles; they do not change the report or the exit status.
# --variant split times the oneshot's phases at tile 128 in one launch instead (nvshmem-alpha.cu, split): put, pack-put
# and full, one `NVSHMEM-ALPHA <variant>: <us> p50 (<us> pipelined)` line each, then the last line
#   NVSHMEM-ALPHA-SPLIT: PASS|FAIL <PEs> PEs, ... put <us>, pack-put <us>, full <us>: pack <us>, sum <us>; ...
# no report, no NVSHMEM-ALPHA / -ONESHOT / -JSON lines, no ALPHA_TILES; its log is <out>/run-split.log.
# The NVSHMEM and MPI directories resolve as the megakernel's compile does (superinfer.mpk.adapters.mirage.compile_paths).
set -uo pipefail
if [ -d /data ]; then export TMPDIR=/data/tmp; else export TMPDIR=${TMPDIR:-/workspace/tmp}; fi  # a node has no /data
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$ROOT/.venv/bin/python}
RT=$ROOT/superinfer/mpk/adapters/mirage/runtime
say() { echo "NVSHMEM-ALPHA: $*"; }
compile_only=0 variant=
while [ $# -gt 0 ]; do
  case "$1" in
    --compile-only) compile_only=1 ;;
    --variant) [ "${2:-}" = split ] || { say "FAIL usage: $0 [--variant split] [--compile-only]"; exit 2; }
               variant=split; shift ;;
    *) say "FAIL usage: $0 [--variant split] [--compile-only]"; exit 2 ;;
  esac
  shift
done
if [ "$variant" = split ]; then
  say() { echo "NVSHMEM-ALPHA-SPLIT: $*"; }
  ALPHA_TILES=128
fi
NVCC=${CUDA_HOME:+$CUDA_HOME/bin/}nvcc
command -v "$NVCC" > /dev/null || { say "FAIL no nvcc ($NVCC; set CUDA_HOME)"; exit 1; }
paths=$("$PY" -c 'from superinfer.mpk.adapters.mirage import compile_paths as c; r = c.resolve(); print(" ".join(r[k] for k in ("nvshmem_inc_path", "nvshmem_lib_path", "mpi_inc_path", "mpi_lib_path")))') \
  || { say "FAIL compile_paths did not resolve"; exit 1; }
read -r NVSHMEM_INC NVSHMEM_LIB MPI_INC MPI_LIB <<< "$paths"
OUT=${ALPHA_DIR:-$(mktemp -d "$TMPDIR/nvshmem-alpha.XXXXXX")}
mkdir -p "$OUT"
read -r -a TILES <<< "${ALPHA_TILES:-128}"
build() {  # build TILE -> $OUT/nvshmem-alpha-<TILE>
  local bin=$OUT/nvshmem-alpha-$1 log=$OUT/nvcc-$1.log
  if ! "$NVCC" "$ROOT/scripts/nvshmem-alpha.cu" -o "$bin" -DALPHA_TILE="$1" -O3 -std=c++17 -rdc=true -ccbin=mpic++ \
    -gencode=arch=compute_90a,code=sm_90a -DUSE_NVSHMEM -DNVSHMEM_BUILD_P2P_ONLY -DMPK_TARGET_CC=90 \
    -DMIRAGE_BACKEND_USE_CUDA -DNDEBUG \
    --expt-relaxed-constexpr --extended-lambda -I"$RT" -I"$RT/include" -I"$RT/include/mirage/persistent_kernel" \
    -I"$RT/deps/cutlass/include" -I"$RT/deps/cutlass/tools/util/include" -I"$NVSHMEM_INC" -I"$MPI_INC" \
    -L"$NVSHMEM_LIB" -L"$MPI_LIB" -lnvshmem_host -lnvshmem_device -lmpi -lcuda \
    -Xlinker --disable-new-dtags -Xlinker -rpath -Xlinker "$NVSHMEM_LIB" -Xlinker -rpath -Xlinker "$MPI_LIB" \
    > "$log" 2>&1; then
    tail -n 5 "$log"
    say "FAIL nvcc at tile $1 (log $log)"
    return 1
  fi
}
for t in "${TILES[@]}"; do
  build "$t" || exit 1
done
BIN=$OUT/nvshmem-alpha-${TILES[0]}
if [ "$compile_only" = 1 ]; then
  for t in "${TILES[@]}"; do
    say "COMPILED $OUT/nvshmem-alpha-$t (sm_90a, $(stat -c %s "$OUT/nvshmem-alpha-$t") B, tile $t)"
  done
  exit 0
fi
command -v mpirun > /dev/null || { say "FAIL mpirun missing from PATH"; exit 1; }
WORLD=${WORLD:-4}
limit=${ALPHA_TIMEOUT:-180}
if [ "$variant" = split ]; then
  run=$OUT/run-split.log
  timeout --signal=TERM --kill-after=10 "$limit" mpirun -n "$WORLD" "$BIN" split > "$run" 2>&1
  rc=$?
  grep -v '^NVSHMEM-ALPHA' "$run" | tail -n 5
  grep '^NVSHMEM-ALPHA [a-z-]*:' "$run"
  line=$(grep '^NVSHMEM-ALPHA-SPLIT:' "$run" | tail -n 1)
  [ -n "$line" ] || { say "FAIL mpirun exited $rc with no verdict (log $run)"; exit 1; }
  echo "$line"
  [[ "$line" == "NVSHMEM-ALPHA-SPLIT: PASS"* ]] && exit 0
  exit 1
fi
run=$OUT/run.log
timeout --signal=TERM --kill-after=10 "$limit" mpirun -n "$WORLD" "$BIN" > "$run" 2>&1
rc=$?
grep -v '^NVSHMEM-ALPHA' "$run" | tail -n 5
line=$(grep '^NVSHMEM-ALPHA:' "$run" | tail -n 1)
oneshot=$(grep '^NVSHMEM-ALPHA-ONESHOT:' "$run" | tail -n 1)
if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
  if [ -z "$line" ]; then
    say "FAIL timed out after $limit s at $WORLD PEs (log $run)"
    exit 1
  fi
  oneshot=${oneshot:-"NVSHMEM-ALPHA-ONESHOT: FAIL timed out after $limit s, after the nvls verdict (log $run)"}
fi
json=$(grep '^NVSHMEM-ALPHA-JSON ' "$run" | tail -n 1)
if [ -n "$json" ]; then
  dest=${ALPHA_JSON:-$OUT/alpha-measured-${WORLD}xh200.json}
  "$PY" -c 'import json, sys; json.dump(json.loads(sys.argv[1]), open(sys.argv[2], "w"), indent=2); open(sys.argv[2], "a").write("\n")' \
    "${json#NVSHMEM-ALPHA-JSON }" "$dest" || { say "FAIL the alpha JSON did not parse (log $run)"; exit 1; }
  echo "ALPHA-REPORT $dest"
fi
for t in "${TILES[@]:1}"; do  # the further tile widths: informational
  trun=$OUT/run-$t.log
  timeout --signal=TERM --kill-after=10 "$limit" mpirun -n "$WORLD" "$OUT/nvshmem-alpha-$t" > "$trun" 2>&1
  echo "NVSHMEM-ALPHA-TILE $t: $(grep '^NVSHMEM-ALPHA-ONESHOT:' "$trun" | tail -n 1) | $(grep '^NVSHMEM-ALPHA:' "$trun" | tail -n 1) (log $trun)"
done
if [ -n "$line" ]; then
  echo "${oneshot:-NVSHMEM-ALPHA-ONESHOT: FAIL no verdict (mpirun exited $rc; log $run)}"
  echo "$line"
  # the main verdict is printed after its own measurements and checks: a later oneshot failure does not undo it
  [[ "$line" == "NVSHMEM-ALPHA: PASS"* ]] && exit 0
  exit 1
fi
say "FAIL mpirun exited $rc with no verdict (log $run)"
exit 1
