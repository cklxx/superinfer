#!/usr/bin/env bash
# scripts/model/pic.sh GRAPHS [OUT]: the R1 vs R6 step MODEL (r6sim.py static, 128 workers) on GRAPHS/r1 and GRAPHS/r6
# (scripts/model/graphs.sh GRAPHS builds them), at F = 1..4, OUT/sim-<g>-f<F>.txt; prints the PATH / R6SIM lines.
# The prices are scripts/model/prices.sh's, each with its measurement (docs/core-standards.md C10). README.md lists the
# open factors and the last run's table. H200_TABLES=DIR adds paired direct-H200 runs and per-kind price comparisons.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
G=${1:?usage: pic.sh GRAPHS [OUT]}
O=${2:-$G}
PY=${PY:-$ROOT/.venv/bin/python}
source "$ROOT/scripts/model/prices.sh"
# F: a MoE speed-up (W13 and W2+combine per task / F), ASSUMED; F = 1 is today's kernels.
mkdir -p "$O"
sim() { local g=$1 F=$2 mode=$3; shift 3
  local suffix= extra=()
  if [[ "$mode" == h200 ]]; then suffix=-h200; extra=(--h200-tables "$H200_TABLES"); fi
  "$PY" "$ROOT/scripts/model/r6sim.py" "$G/$g/task_graph_rank0.json" "${SIM[@]}" "${extra[@]}" --path --top 60 \
    --dump "$O/sim-$g-f$F$suffix.json" "$@" > "$O/sim-$g-f$F$suffix.txt" 2>&1; }
modes=(legacy)
[[ -n "${H200_TABLES:-}" ]] && modes+=(h200)
for mode in "${modes[@]}"; do
  for F in 1 2 3 4; do
    w=$(python3 -c "print(round(1 / $F, 4))")
    sim r1 "$F" "$mode" --rows 1 --draft-rows 1 --fallback-set "${C[@]}" "${R1[@]}" \
      --set "experts_w#_expert_act=*$w" "moe_combine_x_partial=*$w" &
    p1=$!
    sim r6 "$F" "$mode" --rows 6 --draft-rows 5 --fallback-set "${C[@]}" "${MARKOV[@]}" "${R6[@]}" \
      --set "experts_w#_expert_act=*$w" "moe_combine_x_partial=*$w" &
    p6=$!
    rc=0
    wait "$p1" || rc=1
    wait "$p6" || rc=1
    ((rc == 0)) || { echo "PIC: FAIL $mode F$F (see $O/sim-*.txt)"; exit 1; }
  done
done
for g in r1 r6; do
  for F in 1 2 3 4; do
    for mode in "${modes[@]}"; do
      suffix=; [[ "$mode" == h200 ]] && suffix=-h200
      f="$O/sim-$g-f$F$suffix.txt"
      grep -q '^R6SIM .*work/' "$f" || { echo "PIC: FAIL $(basename "$f"): $(tail -n 1 "$f")"; exit 1; }
      echo "$(basename "$f" .txt): $(grep -a '^PATH' "$f" | cut -c1-40); $(grep -a '^R6SIM' "$f" | grep -o 'greedy.*')"
    done
  done
  if [[ -n "${H200_TABLES:-}" ]]; then
    "$PY" "$ROOT/scripts/model/price_compare.py" "$O/sim-$g-f1.json" "$O/sim-$g-f1-h200.json" || exit 1
  fi
done
