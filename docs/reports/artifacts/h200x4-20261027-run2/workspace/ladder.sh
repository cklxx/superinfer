#!/usr/bin/env bash
# node: isolate the illegal memory access of run f (0d03775, full release, 2 min after launch, all 4 ranks).
# Rungs on a7956337 (H4 switches #165, watchdog #166), each capped at 15 min, continuing whatever a rung prints.
cd /workspace/superinfer || exit 1
source scripts/node-env.sh
export TMPDIR=/workspace/tmp CUDA_HOME=/usr/local/cuda MIRAGE_SRC=/workspace/mirage MODEL_DIR=/workspace
export W4A8_LOCAL_DIR=/workspace/DeepSeek-V4.1-Flash-1017 RANK_CACHE=/workspace/rank-cache
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 PYTHONUNBUFFERED=1
export W4A8_DROP_ENGRAM=1 BENCH_WARMUP=2 BENCH_REPS=1 LAUNCH_CAP_MIN=14 MPK_WATCHDOG_S=15
L=/workspace/superinfer/lab/runs/ladder-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $L
rung() {
  local name=$1; shift
  mkdir -p $L/$name
  echo "RUNG $name start $(date +%T): $*"
  env "$@" RUNS=$L/$name timeout --signal=TERM --kill-after=30 900 bash scripts/bench-eight-w4a8.sh --world 4 --model "$RANK_CACHE" > $L/$name/out.txt 2>&1
  echo "RUNG $name rc $? end $(date +%T): $(grep -aE '^BENCH-eight-W4A8|^BENCH-W4A8' $L/$name/out.txt | tail -n 1 | cut -c1-300)"
  grep -ahE 'WATCHDOG|warmup [0-9]+/|illegal|failed on PE|DIAG' $L/$name/*/rank-*.stdout $L/$name/out.txt 2>/dev/null | sort | uniq -c | sort -rn | head -12 | cut -c1-250
  nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd' '
}
rung c-l2-hc   W4A8_DIAG_LAYERS=2
rung b-l2-nohc W4A8_DIAG_LAYERS=2 W4A8_DIAG_HC=0
rung a-l2-local W4A8_DIAG_LAYERS=2 W4A8_DIAG_HC=0 W4A8_DIAG_LOCAL_ALLREDUCE=1
rung d-full-wd
echo "LADDER done $(date +%T) $L"
