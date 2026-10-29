#!/usr/bin/env bash
# Run only under the owned-step supervisor on a quiet H200. No downloads/model loads.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/node-env.sh
: "${RUN:?fresh run-7 evidence root}" "${CUDA_HOME:?verified CUDA 12.x root}" "${RUN7_PULL_COMMAND:?per-mode archival command}"
trap 'printf "PULL kernel-table interrupted/failed: %s/kernel-table (including incomplete output)\n" "$RUN"' ERR
runner=superinfer/mpk/adapters/mirage/h200_kernel_table.py
[[ -f "$runner" ]] || { printf 'RUN7-KERNEL-TABLE: FAIL runner not merged\n'; exit 1; }
out=$RUN/kernel-table
mkdir "$out"  # refuse reuse of manifests/raw evidence
for flag in "${!MPK_@}" "${!W4A8_@}"; do
  case "$flag" in
    MPK_NVSHMEM_INC|MPK_NVSHMEM_LIB|MPK_MPI_INC|MPK_MPI_LIB) ;;
    *) unset "$flag" ;;
  esac
done
export MPK_ALLREDUCE=oneshot MPK_MOE_LAYOUT=tp
stamp=superinfer/mpk/adapters/mirage/runtime/_native/.superinfer-patches
series=$("$PY" -I -c 'import glob,hashlib; h=hashlib.sha256(); [h.update(open(p,"rb").read()) for p in sorted(glob.glob("scripts/mirage-native-patches/*.patch"))]; print(h.hexdigest())')
native_stamp=""
[[ ! -f "$stamp" ]] || IFS= read -r native_stamp < "$stamp"
[[ "$native_stamp" == "series $series" ]] || { printf 'RUN7-KERNEL-TABLE: FAIL stale native core\n'; exit 1; }
# Each mode is distinct; never concatenate alternative tables or reuse prepare output.
for mode in grid draft-r4-grid whole unsplit; do
  export MPK_MOE_SPLIT_ACTIVE=1
  unset MPK_MOE_SPLIT_WIDTH
  case "$mode" in
    draft-r4-grid) export MPK_MOE_SPLIT_WIDTH=grid ;;
    whole) export MPK_MOE_SPLIT_WIDTH=whole ;;
    unsplit) export MPK_MOE_SPLIT_WIDTH=whole MPK_MOE_SPLIT_ACTIVE=0 ;;
  esac
  graphs=$out/graphs-$mode
  bash scripts/model/graphs.sh "$graphs"
  mkdir -p "$graphs/r5"
  "$PY" scripts/model/graph_only.py --register-only tests/server/models/checkpoints/deepseek_v4_1/config.json \
    --packed --drop-engram --world 4 --rank 0 --tokens 2047 --dspark-graph 4 --compile-to "$graphs/r5" > "$graphs/r5.log" 2>&1
  phase=$out/$mode
  "$PY" "$runner" --graphs "$graphs" --mode "$mode" --scenario overlap --samples 100 --warmup 10 \
    --arch 90a --nvcc "$CUDA_HOME/bin/nvcc" --prepare "$phase"
  JOBS=4 nice -n 10 "$PY" "$runner" --build "$phase"
  CUDA_VISIBLE_DEVICES=0 "$PY" "$runner" --run "$phase" --gpu-lock "$TMPDIR/h200-kernel.lock"
  "$PY" "$runner" --export "$phase"
  printf 'PULL kernel-table %s: %s %s (include binaries and all logs)\n' "$mode" "$phase" "$graphs"
  # Operator must pull each mode before proceeding: stop and resume by a NEW invocation/plan,
  # not automatic deletion or reuse, if a pull fails. This hook is mandatory on the node.
  [[ -n "${RUN7_PULL_COMMAND:-}" ]] || { printf 'RUN7-KERNEL-TABLE: FAIL set RUN7_PULL_COMMAND for per-mode archival\n'; exit 1; }
  RUN7_PULL_PHASE=$phase RUN7_PULL_GRAPHS=$graphs bash -c "$RUN7_PULL_COMMAND"
done
printf 'RUN7-KERNEL-TABLE: PASS four separately exported modes; synthetic overlap routes only\n'
