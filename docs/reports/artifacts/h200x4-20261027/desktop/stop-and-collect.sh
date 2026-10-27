#!/usr/bin/env bash
# node: stop the bench (own PIDs only, matched on the python module), then collect everything
for p in $(pgrep -f 'python -m scripts[.]bench_eight_w4a8'); do kill -TERM "$p"; done; sleep 8
for p in $(pgrep -f 'python -m scripts[.]bench_eight_w4a8|mpirun -n 4'); do kill -KILL "$p"; done; sleep 2
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' '; echo

bash /workspace/collect.sh final
