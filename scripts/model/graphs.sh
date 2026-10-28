#!/usr/bin/env bash
# scripts/model/graphs.sh OUT: the model's two graphs, register-only (no nvcc), world 4 rank 0, oneshot, TP, the
# release config, real context (C9): OUT/r1 (--seq-len 2048) and OUT/r6 (the DSpark k=5 step graph, --tokens 2047:
# prompt 2048). Each OUT/<g>/task_graph_rank0.json, log OUT/<g>.log. Feature flags as in the environment.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${1:?usage: graphs.sh OUT}
PY=${PY:-$ROOT/.venv/bin/python}
export MPK_ALLREDUCE=${MPK_ALLREDUCE:-oneshot} MPK_MOE_LAYOUT=${MPK_MOE_LAYOUT:-tp}
CFG=$ROOT/tests/server/models/checkpoints/deepseek_v4_1/config.json
for g in r1 r6; do
  x=(--seq-len 2048); [ "$g" = r6 ] && x=(--tokens 2047 --dspark-graph 5)
  mkdir -p "$OUT/$g"
  "$PY" "$ROOT/scripts/model/graph_only.py" --register-only "$CFG" --packed --drop-engram --world 4 --rank 0 "${x[@]}" \
    --compile-to "$OUT/$g" > "$OUT/$g.log" 2>&1 \
    || { rc=$?; echo "GRAPHS: FAIL $g emitter rc=$rc (log $OUT/$g.log)"; exit "$rc"; }
  line=$(grep -a '^GRAPH-ONLY' "$OUT/$g.log" | tail -n 1)
  [[ "$line" == *task_graph_rank0.json\ [0-9]* ]] || { echo "GRAPHS: FAIL $g (log $OUT/$g.log)"; exit 1; }
  echo "$line"
done
