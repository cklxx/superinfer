#!/bin/bash
# Codex worker with a bounded attempt and retry on the token-refresh 403 loop.
#   launch-codex-retry.sh <NAME> <worktree> <brief> [attempts] [model]
set -u
NAME="$1"; WT="$2"; BRIEF="$3"; ATTEMPTS="${4:-6}"; MODEL="${5:-gpt-6-astra}"
export PATH="$HOME/.local/bin:$HOME/.bun/bin:/usr/bin:/bin"
# auth.openai.com blocks the CN exit with 403 unsupported_country_region_territory.
# 127.0.0.1:8118 on this box is a reverse tunnel to the Mac's MonoProxy (JP exit).
export HTTPS_PROXY="${CODEX_PROXY:-http://127.0.0.1:8118}"
export HTTP_PROXY="$HTTPS_PROXY"
export NO_PROXY="127.0.0.1,localhost,::1"
mkdir -p "$WT/logs"
LOG="$WT/logs/$NAME.log"
cd "$WT" || exit 1
for i in $(seq 1 "$ATTEMPTS"); do
  before=$(git rev-list --count main..HEAD 2>/dev/null || echo 0)
  echo "=== attempt $i start $(date -u +%FT%TZ) commits=$before" >> "$LOG"
  # an attempt that loops on 403 never exits; cap it
  timeout 420 codex exec --sandbox danger-full-access \
    -c model="$MODEL" -c model_reasoning_effort="ultra" \
    "Read $BRIEF at the repo root of this worktree and execute it to completion. Work autonomously, commit on your branch, do not push, do not merge." \
    >> "$LOG" 2>&1 </dev/null
  rc=$?
  after=$(git rev-list --count main..HEAD 2>/dev/null || echo 0)
  echo "=== attempt $i end rc=$rc commits=$after" >> "$LOG"
  [ "$after" -gt "$before" ] && { echo "=== progress, continue on next attempt" >> "$LOG"; }
  sleep $((20 * i))
done
echo "=== giving up after $ATTEMPTS attempts, commits=$(git rev-list --count main..HEAD)" >> "$LOG"
