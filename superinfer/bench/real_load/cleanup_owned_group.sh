#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Stop only this runner's setsid process group; zombies hold no executing work.
export TMPDIR=${TMPDIR:-/tmp}
set -euo pipefail
pid=${1:?owned process group ID}
log=${2:?fresh cleanup process log}
[[ "$pid" =~ ^[0-9]+$ && "$pid" -gt 1 ]] || exit 2
[[ ! -e "$log" ]] || { echo 'CLEANUP FAIL: log already exists'; exit 2; }
: > "$log"
probe() {
  local all members
  all=$(ps -eo pid=,ppid=,pgid=,sid=,stat=) || return 2
  members=$(awk -v group="$pid" '$3 == group {print}' <<< "$all")
  printf '%s\n%s\n' "$(date -Iseconds)" "$members" >> "$log"
  # A failed process listing is not evidence of exit. Z/X are no longer running.
  awk 'NF && $5 !~ /^[ZX]/ {live=1} END {exit !live}' <<< "$members"
}
for phase in TERM KILL; do
  # Recheck before each signal; do not signal a group with only dead members.
  rc=0; probe || rc=$?
  if (( rc == 1 )); then echo 'CLEANUP PASS: no live owned group members'; exit 0; fi
  if (( rc != 0 )); then echo 'CLEANUP FAIL: cannot inspect process group'; exit 2; fi
  kill -"$phase" -- "-$pid" 2>/dev/null || true
  rounds=30
  [[ "$phase" == KILL ]] && rounds=20
  for (( i=0; i<rounds; i++ )); do
    sleep 0.5
    rc=0; probe || rc=$?
    if (( rc == 1 )); then echo 'CLEANUP PASS: no live owned group members'; exit 0; fi
    if (( rc != 0 )); then echo 'CLEANUP FAIL: cannot inspect process group'; exit 2; fi
  done
done
echo 'CLEANUP FAIL: live owned group members remain after TERM/KILL grace'
exit 1
