#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Usage: run_peer_physical.sh /absolute/fresh-output-dir [check|timing|lamport|mhc|mhcar]
# (inside pinned image). mhc uses one GPU, mhcar four; neither needs weights.
export TMPDIR=/data/tmp
set -euo pipefail
ROOT=$(dirname "$(dirname "$(dirname "$(realpath "$0")")")")
OUT=${1:?usage: run_peer_physical.sh /absolute/fresh-output-dir [check|timing|lamport|mhc|mhcar]}
BUILD=("$ROOT/superinfer/kernels/moe_layer/build_peer_check.py")
LIMIT=240s
case ${2:-check} in
  check) SCRIPT=moe_peer_physical_check.py RESULT=physical-peer.json ;;
  timing) SCRIPT=moe_peer_timing.py RESULT=peer-timing.json ;;
  lamport)
    SCRIPT=moe_lamport_tp.py RESULT=lamport-tp.json
    BUILD=("$ROOT/superinfer/bench/moe_lamport_check.py" --build-only --arch sm_90a)
    ;;
  mhc) SCRIPT=mhc_check.py RESULT=mhc.json ;;
  mhcar) SCRIPT=mhc_ar_check.py RESULT=mhc-ar.json BUILD=() LIMIT=540s ;;
  *) printf 'Mode must be check, timing, lamport, mhc or mhcar\n' >&2; exit 1 ;;
esac
[[ "$OUT" = /* && ! -e "$OUT" ]] || { printf 'Use a fresh absolute output directory\n' >&2; exit 1; }
mkdir -p "$OUT/tmp"
export TMPDIR="$OUT/tmp" PYTHONSAFEPATH=1
unset ALIGN_SKIP_PACKAGES
uv venv --system-site-packages --python /usr/bin/python3.12 "$OUT/.venv"
export PATH="$OUT/.venv/bin:$PATH"
bash "$ROOT/superinfer/align/node_check.sh" --overlay | tee "$OUT/node_check.log"
grep -q '^ALIGN-NODE PASS' "$OUT/node_check.log"
if [[ $SCRIPT = mhc_check.py ]]; then
  timeout --signal=TERM --kill-after=10s 480s "$OUT/.venv/bin/python" -I \
    "$ROOT/superinfer/bench/$SCRIPT" --output "$OUT/$RESULT" | tee "$OUT/run.log"
  printf 'PHYSICAL_JOB_DONE elapsed_seconds=%s output=%s\n' "$SECONDS" "$OUT"
  exit 0
fi
if (( ${#BUILD[@]} )); then
  "$OUT/.venv/bin/python" -I "${BUILD[@]}" --build-dir "$OUT/build" | tee "$OUT/build.log"
fi
timeout --signal=TERM --kill-after=10s "$LIMIT" \
  "$OUT/.venv/bin/python" -I -m torch.distributed.run --standalone --nproc-per-node=4 \
  "$ROOT/superinfer/bench/$SCRIPT" \
  --build-dir "$OUT/build" --output "$OUT/$RESULT" | tee "$OUT/run.log"
printf 'PHYSICAL_JOB_DONE elapsed_seconds=%s output=%s\n' "$SECONDS" "$OUT"
