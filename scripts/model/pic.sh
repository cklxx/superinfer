#!/usr/bin/env bash
# scripts/model/pic.sh GRAPHS [OUT]: the R1 vs R6 step MODEL (r6sim.py static, 128 workers) on GRAPHS/r1 and GRAPHS/r6
# (scripts/model/graphs.sh GRAPHS builds them), at F = 1..4, OUT/sim-<g>-f<F>.txt; prints the PATH / R6SIM lines.
# The prices are scripts/model/prices.sh's, each with its measurement (docs/core-standards.md C10). README.md lists the
# open factors and the last run's table.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
G=${1:?usage: pic.sh GRAPHS [OUT]}
O=${2:-$G}
PY=${PY:-$ROOT/.venv/bin/python}
source "$ROOT/scripts/model/prices.sh"
# F: a MoE speed-up (W13 and W2+combine per task / F), ASSUMED; F = 1 is today's kernels.
mkdir -p "$O"
sim() { local g=$1 F=$2; shift 2
  "$PY" "$ROOT/scripts/model/r6sim.py" "$G/$g/task_graph_rank0.json" "${SIM[@]}" --path --top 60 "$@" \
    > "$O/sim-$g-f$F.txt" 2>&1; }
for F in 1 2 3 4; do
  w=$(python3 -c "print(round(1 / $F, 4))")
  sim r1 "$F" --rows 1 --draft-rows 1 --set "${C[@]}" "${R1[@]}" "experts_w#_expert_act=*$w" "moe_combine_x_partial=*$w" &
  sim r6 "$F" --rows 6 --draft-rows 5 --set "${C[@]}" "${MARKOV[@]}" "${R6[@]}" "experts_w#_expert_act=*$w" \
    "moe_combine_x_partial=*$w" &
  wait
done
for f in "$O"/sim-r1-f[1-4].txt "$O"/sim-r6-f[1-4].txt; do
  grep -q '^R6SIM .*work/' "$f" || { echo "PIC: FAIL $(basename "$f"): $(tail -n 1 "$f")"; exit 1; }
  echo "$(basename "$f" .txt): $(grep -a '^PATH' "$f" | cut -c1-40); $(grep -a '^R6SIM' "$f" | grep -o 'greedy.*')"
done
