#!/usr/bin/env bash
# scripts/model/calib.sh RUN [--dspark] [OUT]: the step MODEL beside a node's device profile of the same graph.
# RUN is a node-profile.sh run dir (node-profile-*/ or node-dspark-profile-*/ with raw-rank0.tar.zst or .tar.gz), or a
# dir that already holds task_graph_rank0.json and profile_rank0.bin. The model prices that graph with prices.sh: the
# R1 set (--rows 1), or with --dspark the DSpark set at CALIB_ROWS [6] / CALIB_DRAFT_ROWS [5]; CALIB_SET adds
# KIND=US|KIND=*F prices (a kind of the node's graph the price set lacks FAILs, as in r6sim). CALIB_ITERS [:] keeps a
# slice of the complete iterations (calib.py --iters). Writes OUT [RUN/calib]: model.txt (r6sim), model.json (its
# --dump), calib.txt; prints calib.txt, whose last line is `CALIB: PASS ...` or `CALIB: FAIL <why>`.
# H200_TABLES=DIR also writes model-h200.*, calib-h200.txt and prices.txt, comparing both models on the same profile.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
RUN=${1:?usage: calib.sh RUN [--dspark] [OUT]}
DSPARK=0
[[ "${2:-}" == --dspark ]] && { DSPARK=1; shift; }
OUT=${2:-$RUN/calib}
PY=${PY:-$ROOT/.venv/bin/python}
source "$ROOT/scripts/model/prices.sh"
mkdir -p "$OUT" || { echo "CALIB: FAIL cannot create $OUT"; exit 1; }
if [[ -f "$RUN/task_graph_rank0.json" && -f "$RUN/profile_rank0.bin" ]]; then
  RAW=$RUN
else
  tar=$(ls "$RUN"/raw-rank0.tar.zst "$RUN"/raw-rank0.tar.gz 2>/dev/null | head -n 1)
  [[ -n "$tar" ]] || { echo "CALIB: FAIL no raw-rank0.tar.zst / .tar.gz (node-profile.sh) in $RUN"; exit 1; }
  rm -rf "$OUT/raw-rank0"
  if [[ "$tar" == *.zst ]]; then tar -C "$OUT" -I zstd -xf "$tar"; else tar -C "$OUT" -xzf "$tar"; fi \
    || { echo "CALIB: FAIL cannot unpack $tar"; exit 1; }
  RAW=$OUT/raw-rank0
fi
if ((DSPARK)); then
  rows=(--rows "${CALIB_ROWS:-6}" --draft-rows "${CALIB_DRAFT_ROWS:-5}") set=("${C[@]}" "${MARKOV[@]}" "${R6[@]}")
else
  rows=(--rows 1 --draft-rows 1) set=("${C[@]}" "${R1[@]}")
fi
# shellcheck disable=SC2206  # CALIB_SET: whitespace-separated KIND=US words
extra=(${CALIB_SET:-})
"$PY" "$ROOT/scripts/model/r6sim.py" "$RAW/task_graph_rank0.json" "${SIM[@]}" "${rows[@]}" --path --top 60 \
  --absent-ok --dump "$OUT/model.json" --fallback-set "${set[@]}" --set "${extra[@]}" > "$OUT/model.txt" 2>&1
grep -q '^R6SIM .*work/' "$OUT/model.txt" || { echo "CALIB: FAIL model: $(tail -n 1 "$OUT/model.txt")"; exit 1; }
{ grep '^R6SIM: NOTE' "$OUT/model.txt"
  "$PY" "$ROOT/scripts/model/calib.py" "$OUT/model.json" "$RAW" --iters "${CALIB_ITERS:-:}"; } > "$OUT/calib.txt" 2>&1
cat "$OUT/calib.txt"
[[ "$(tail -n 1 "$OUT/calib.txt")" == "CALIB: PASS"* ]] || exit 1
if [[ -n "${H200_TABLES:-}" ]]; then
  "$PY" "$ROOT/scripts/model/r6sim.py" "$RAW/task_graph_rank0.json" "${SIM[@]}" "${rows[@]}" --path --top 60 \
    --h200-tables "$H200_TABLES" --absent-ok --dump "$OUT/model-h200.json" \
    --fallback-set "${set[@]}" --set "${extra[@]}" > "$OUT/model-h200.txt" 2>&1 \
    || { echo "CALIB: FAIL H200 model: $(tail -n 1 "$OUT/model-h200.txt")"; exit 1; }
  "$PY" "$ROOT/scripts/model/price_compare.py" "$OUT/model.json" "$OUT/model-h200.json" > "$OUT/prices.txt" 2>&1 \
    || { cat "$OUT/prices.txt"; exit 1; }
  cat "$OUT/prices.txt"
  { grep '^R6SIM: NOTE' "$OUT/model-h200.txt"
    "$PY" "$ROOT/scripts/model/calib.py" "$OUT/model-h200.json" "$RAW" --iters "${CALIB_ITERS:-:}"; } > "$OUT/calib-h200.txt" 2>&1
  cat "$OUT/calib-h200.txt"
  [[ "$(tail -n 1 "$OUT/calib-h200.txt")" == "CALIB: PASS"* ]] || exit 1
fi
