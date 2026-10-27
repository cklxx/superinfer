#!/usr/bin/env bash
# wait until node-bootstrap on the node is no longer running, then print the log's key lines
for i in $(seq 1 90); do
  out=$(timeout 40 ./ssh.sh -n 'pgrep -f "node-bootstrap.sh|build-mirage-native.sh|node-preflight.sh" >/dev/null && echo RUNNING || echo DONE; tail -n 1 /workspace/bootstrap.log | cut -c1-200' 2>/dev/null | grep -vE 'Welcome|Have fun')
  echo "$(date +%T) $(echo "$out" | tr '\n' ' ')" >> wait-bootstrap.log
  case "$out" in DONE*) break ;; esac
  sleep 60
done
timeout 60 ./ssh.sh -n 'grep -E "^(OK|FAIL) |PREFLIGHT-NODE|NODE-PREFLIGHT|error|Error|FAIL" /workspace/bootstrap.log | tail -40 | cut -c1-220; echo; tail -n 15 /workspace/bootstrap.log | cut -c1-220' 2>/dev/null | grep -vE 'Welcome|Have fun'
