#!/usr/bin/env bash
# Sixteen fresh graph-only wire emissions; public CUDA/JSON contract, no nvcc or device.
# GATE_COMPILE_ENV supplies CUDA/NVSHMEM headers; PYTHON and RUNS match scripts/gate.sh.
set -uo pipefail
export TMPDIR=${TMPDIR:-/data/tmp}
cd "$(dirname "$0")/.."
PY=${PYTHON:-${PY:-$PWD/.venv/bin/python}}
export PY
ENV_FILE=${GATE_COMPILE_ENV:-/data/tmp/si-rank0/env.sh}
fail() { echo "MOE-EMISSION: FAIL $*"; exit 1; }
[ -f "$ENV_FILE" ] || fail "no compile env $ENV_FILE"
# Check before sourcing the environment or generating any artifacts.
STAMP=superinfer/mpk/adapters/mirage/runtime/_native/.superinfer-patches
series=$("$PY" -c 'import glob,hashlib; h=hashlib.sha256(); [h.update(open(p,"rb").read()) for p in sorted(glob.glob("scripts/mirage-native-patches/*.patch"))]; print(h.hexdigest())') || fail "cannot hash patch series"
[ -f "$STAMP" ] || fail "native core unstamped"
IFS= read -r stamp < "$STAMP"
[ "$stamp" = "series $series" ] || fail "native core stale: $stamp, expected series $series"
# shellcheck disable=SC1090
source "$ENV_FILE" > /dev/null 2>&1 || fail "cannot load compile env $ENV_FILE"
for flag in "${!MPK_@}" "${!W4A8_@}"; do
  case "$flag" in
    MPK_NVSHMEM_INC|MPK_NVSHMEM_LIB|MPK_MPI_INC|MPK_MPI_LIB) ;;
    *) unset "$flag" ;;
  esac
done
ROOT=${RUNS:-$TMPDIR}
mkdir -p "$ROOT" || fail "cannot create output root $ROOT"
OUT=$(mktemp -d "$ROOT/moe-emission.XXXXXX") || fail "cannot create fresh output directory"
echo "MOE-EMISSION source=$(git rev-parse HEAD) series=$series output=$OUT"
for width in whole grid; do
  # Whole exercises the unset/default switch, not only its explicit spelling.
  unset MPK_MOE_SPLIT_WIDTH
  [ "$width" = grid ] && export MPK_MOE_SPLIT_WIDTH=grid
  for layout in tp ep; do
    for split in 0 1; do
      dir=$OUT/$width-$layout-$split
      echo "MOE-EMISSION generate width=$width layout=$layout split=$split: scripts/model/graphs.sh $dir"
      MPK_MOE_LAYOUT=$layout MPK_MOE_SPLIT_ACTIVE=$split MPK_ALLREDUCE=oneshot \
        bash scripts/model/graphs.sh "$dir" || fail "generation width=$width layout=$layout split=$split (logs $dir)"
      for rows in 1 6; do
        "$PY" -m superinfer.mpk.adapters.mirage.moe_emission_check "$dir/r$rows" \
          --layout "$layout" --split "$split" --rows "$rows" --width "$width" || fail "width=$width layout=$layout split=$split R$rows"
      done
    done
  done
done
echo "MOE-EMISSION: PASS 16 fresh graphs, whole(default)/grid TP/EP split off/on R1/R6"
