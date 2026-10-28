#!/usr/bin/env bash
# The rental's first minute: are the cards all-to-all NVLink? preflight-node.sh's fabric row asks the same, but only at
# the end of setup (~25 min of snapshot and build). Run 5's Czechia node was NVLinked in pairs only; this finds such a
# host before setup, so it is destroyed at once.
#
#   WORLD=4 bash scripts/node-topo.sh
#
# Last line: `NODE-TOPO: PASS <n> GPUs, all <n(n-1)> peer links NVLink: <matrix>` or `NODE-TOPO: FAIL <why>: <matrix>
# — destroy the instance`, the matrix the GPU-to-GPU block of nvidia-smi topo -m on one line (GPU0 X NV18 ... | GPU1 ...).
set -uo pipefail
WORLD=${WORLD:-4}
topo=$(nvidia-smi topo -m 2>/dev/null)
cards=$(awk '/^GPU[0-9]+[ \t]/ {n++} END {print n + 0}' <<< "$topo")
# preflight-node.sh's fabric row: every peer entry NV<k>, the matrix on one line
bad=$(awk -v c="$cards" '/^GPU[0-9]+[ \t]/ {for (i = 2; i <= c + 1; i++) if ($i != "X" && $i !~ /^NV[0-9]+$/) bad++} END {print bad + 0}' <<< "$topo")
matrix=$(awk -v c="$cards" '/^GPU[0-9]+[ \t]/ {printf "%s%s", sep, $1; for (i = 2; i <= c + 1; i++) printf " %s", $i; sep = " | "}' <<< "$topo")
if (( cards < WORLD )); then
  echo "NODE-TOPO: FAIL $cards GPU rows in nvidia-smi topo -m, $WORLD needed: ${matrix:-no topo matrix} — destroy the instance"
  exit 1
elif (( bad > 0 )); then
  echo "NODE-TOPO: FAIL $bad of $(( cards * (cards - 1) )) peer links not NVLink: $matrix — destroy the instance"
  exit 1
fi
echo "NODE-TOPO: PASS $cards GPUs, all $(( cards * (cards - 1) )) peer links NVLink: $matrix"
