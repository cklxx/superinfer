#!/usr/bin/env bash
cd /workspace/superinfer-b || exit 1
grep -q BENCH_WARMUP scripts/bench_eight_w4a8.py || git apply --whitespace=nowarn /workspace/c-to-d.patch || exit 1
cp -a lab/runs/. /workspace/runs-attempt1-c52787e/ 2>/dev/null; rm -rf lab/runs/bench-eight-w4a8-*
source /workspace/node-env-four.sh
export W4A8_DROP_ENGRAM=1 LAUNCH_CAP_MIN=60 BENCH_WARMUP=2 BENCH_REPS=3
exec bash scripts/bench-eight-w4a8.sh --world 4 --model /workspace/rank-cache
