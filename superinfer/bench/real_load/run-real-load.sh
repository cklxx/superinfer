#!/usr/bin/env bash
export TMPDIR=${TMPDIR:-/tmp}
set -euo pipefail
if [[ ${REAL_LOAD_TIMED:-0} != 1 ]]; then
  export REAL_LOAD_TIMED=1
  cap=1440
  [[ ${3:-} == --smoke ]] && cap=160
  exec timeout --signal=TERM --kill-after=20s "$cap" bash "$0" "$@"
fi
KIT=$(cd -- "$(dirname -- "$0")" && pwd)
DATA=${REAL_LOAD_DATA_DIR:-$KIT/../../reports/data/real-load}
O=${1:?existing serving output directory}
URL=${2:-http://localhost:8000}
AX=${AX:-/workspace/ax}
[[ -d "$O" && -f "$O/serve.log" ]]
mode=()
client_cap=1320
if [[ ${3:-} == --smoke ]]; then
  parent=$(realpath "$O")
  O=$parent/real-smoke
  mkdir "$O"
  ln -s "$parent/serve.log" "$O/serve.log"
  mode=(--smoke)
  client_cap=120
fi
[[ ! -e "$O/real-inputs.json" ]]
unset PYTHONPATH PYTHONHOME
"$AX/bin/python" -I -c 'from importlib.metadata import version; assert version("agentx-harness") == "1.0.12"'
"$AX/bin/python" -I "$KIT/real_load.py" prepare "$O" "$URL" --data-dir "$DATA" "${mode[@]}"
"$AX/bin/python" -I -m agentx_cli config validate "$O/real-config.yaml"
set +e
# The request count stops normal work. Timeout is a failure-only safety cap.
timeout --signal=TERM --kill-after=20s "$client_cap" "$AX/bin/python" -I -m agentx_cli \
  profile --config "$O/real-config.yaml"
rc=$?
set -e
printf '%s\n' "$rc" > "$O/real-client-exit-code.txt"
if (( rc != 0 )); then
  curl -fsS --max-time 15 "$URL/metrics" > "$O/real-metrics-failed.txt" || true
  echo "REAL-LOAD FAIL: client rc=$rc; partial exports are not a benchmark result"
  exit "$rc"
fi
"$AX/bin/python" -I "$KIT/real_load.py" finish "$O" "$URL"
# Caller owns collect_aiperf.py and all top-level copied export/key filenames.
