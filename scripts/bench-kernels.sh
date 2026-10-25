#!/bin/bash
# The V4.1 kernel matrix on the node: one lab/microbench.py run per role, each under a wall-clock cap.
# Run from the repo root on the SM90 node with a clean tree:  bash scripts/bench-kernels.sh [MODEL_DIR]
# Per role: the table and its WINNER line go to lab/runs/bench-kernels/<role>.txt (gitignored: the tree stays clean), the artifacts to lab/runs/.
# Copy each WINNER line (and its run directory) into docs/kernel-matrix-v41.md; nothing else fills that table.
# Exit 0 only when every role with an adapter measured every implementation on every shape.
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
MODEL="${1:-tests/server/models/checkpoints/deepseek_v4_1}"
LOGS=lab/runs/bench-kernels
mkdir -p "$LOGS"
FAIL=0

# role, inner cap (min, lab/microbench.py --max-minutes), outer kill (min, timeout), gating (1: a failure fails the script)
run() {
  local role=$1 cap=$2 kill=$3 gating=${4:-1}
  timeout --signal=INT --kill-after=60 "${kill}m" "$PY" lab/microbench.py --role "$role" --model "$MODEL" --max-minutes "$cap" \
    > "$LOGS/$role.txt" 2>&1
  local rc=$?
  printf '%-16s exit %-3s %s\n' "$role" "$rc" "$(grep -m1 '^WINNER' "$LOGS/$role.txt" || echo 'no WINNER line')"
  [ "$rc" -eq 0 ] || [ "$gating" -eq 0 ] || FAIL=1
}

run attention        20 25
run index            10 15
run candidate_index  15 20
run decode_index     15 20
run index_topk       10 15
run moe               1  2 0 # no adapter yet: prints the missing rows, exits 1
run gate              1  2 0 # no adapter yet
run mhc               1  2 0 # no adapter yet
run absorb_einsum     1  2 0 # no adapter yet
run rope_cast         1  2 0 # no shape grid in superinfer/bench/shapes.py yet
exit $FAIL
