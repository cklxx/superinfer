#!/usr/bin/env bash
# The in-kernel DSpark step graph at other block lengths, after node-dspark.sh's k=5: step(R) over R = k + 1.
#
#   DSPARK_BASELINE=<the k=5 run's base/result.json> bash scripts/node-dspark-k.sh
#
# One node-dspark.sh launch per k in DSPARK_KS [4 3], DSPARK_BASE=0: each its own load (warm in the page cache after
# the k=5 run) and compile (the graph's rows are fixed at k + 1), DSPARK_CAP_MIN [18] each. With DSPARK_BASELINE
# every k's ids are held to the k=5 run's non-speculative ids (node-dspark.sh passes it as --baseline). Lines:
#   DSPARK-K <k>: <that launch's DSPARK-STEP: line>
# and last `DSPARK-K: PASS|FAIL k=<k> tau=<tau> itl=<ms>ms, ...` (FAIL naming the k without a PASS).
# DSPARK_K_STEP replaces node-dspark.sh in the tests (it sees DSPARK_K).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2
rows=() fail=()
for k in ${DSPARK_KS:-4 3}; do
  line=$(DSPARK_K=$k DSPARK_BASE=0 DSPARK_CAP_MIN=${DSPARK_CAP_MIN:-18} bash -c "${DSPARK_K_STEP:-bash scripts/node-dspark.sh}" 2>&1 \
         | tee /dev/stderr | grep '^DSPARK-STEP: ' | tail -n 1)
  echo "DSPARK-K $k: ${line:-DSPARK-STEP: FAIL no verdict line}"
  if [[ "$line" =~ ^DSPARK-STEP:\ PASS\ tau=([0-9.]+)\ itl=([0-9.]+)ms ]]; then
    rows+=("k=$k tau=${BASH_REMATCH[1]} itl=${BASH_REMATCH[2]}ms")
  else
    fail+=("k=$k")
  fi
done
summary=$(IFS=,; echo "${rows[*]}" | sed 's/,/, /g')
if (( ${#fail[@]} )); then
  echo "DSPARK-K: FAIL ${fail[*]} with no passing DSPARK-STEP${summary:+; $summary}"
  exit 1
fi
echo "DSPARK-K: PASS $summary"
