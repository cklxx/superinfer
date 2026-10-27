#!/usr/bin/env bash
# wait until the bench on the node prints its verdict or stops; log progress lines
LOG=${1:-/workspace/bench-c.log}
for i in $(seq 1 100); do
  out=$(timeout 40 ./ssh.sh -n "pgrep -f 'bench_eight_w4a8|bench-eight-w4a8.sh' >/dev/null && echo RUNNING || echo STOPPED; grep -c . $LOG; tail -n 1 $LOG | cut -c1-200; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' '" 2>/dev/null | grep -vE 'Welcome|Have fun')
  echo "$(date +%T) $(echo "$out" | tr '\n' ' ')" >> wait-bench.log
  if echo "$out" | grep -qE 'BENCH-eight-W4A8: (PASS|FAIL)' || echo "$out" | head -1 | grep -q STOPPED; then break; fi
  sleep 60
done
timeout 60 ./ssh.sh -n "cut -c1-260 $LOG | tail -n 45" 2>/dev/null | grep -vE 'Welcome|Have fun'
