#!/usr/bin/env bash
# Both base layouts, using the smoke's REPORT JSON and lab/runs/bench-w4a8-* logs:
#   one card: the G3 fixture (~63 GB in use), no collectives;
#   eight cards: the release (8,8,8) shard, 81 collectives/token.
# Collective ms is an estimate at the measured NCCL alpha, not a Mirage measurement.
#
#   scripts/bench-w4a8.sh --dry-run
# Before transferring source: scripts/package-source.sh /tmp/superinfer-source.tar.gz
# Extract that archive on the node; SOURCE_REVISION identifies it without a .git checkout.
#   scripts/bench-w4a8.sh --fixture DIR --model RELEASE_DIR
#   ... [--layout single|eight|all] [--prompt N --out N --warmup N --reps N]
# PY, RUNS and W4A8_CAP_MIN are the smoke wrapper's existing controls. The eight-card
# device run needs mpirun and mpi4py; the CPU dry-run needs neither and uses tiny models.
# /data/tmp is the desktop's; a node has no /data and nvcc cannot write there (docs/reports/launch-readiness.md).
if [ -d /data ]; then export TMPDIR=/data/tmp; else export TMPDIR=${TMPDIR:-/workspace/tmp}; fi
mkdir -p "$TMPDIR"
# The single-card run uses device 0; the eight MPI workers need all eight visible.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
W4A8_KIND=bench exec "$(dirname "$0")/smoke-w4a8.sh" --layout all "$@"
