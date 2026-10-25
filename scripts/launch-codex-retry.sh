#!/bin/bash
# Codex worker with a watchdog. A run that stops producing log lines (the "Reconnecting… 1/5" loop)
# gets killed and retried, instead of burning the whole attempt window doing nothing.
#   launch-codex-retry.sh <NAME> <worktree> <brief> [attempts] [model]
set -u
NAME="$1"; WT="$2"; BRIEF="$3"; ATTEMPTS="${4:-6}"; MODEL="${5:-gpt-6-astra}"
export PATH="$HOME/.local/bin:$HOME/.bun/bin:/usr/bin:/bin"
# auth.openai.com rejects the CN exit with 403 unsupported_country_region_territory;
# 127.0.0.1:8118 on this box is a reverse tunnel to the Mac's MonoProxy (JP exit).
export HTTPS_PROXY="${CODEX_PROXY:-http://127.0.0.1:8118}"
export HTTP_PROXY="$HTTPS_PROXY"
# The codex provider is our own gateway on a bare IP. Sending that request through the JP proxy
# costs 5.7s instead of 0.8s and makes the stream time out ("Reconnecting… 1/5"). Keep it direct.
export NO_PROXY="127.0.0.1,localhost,::1,45.32.231.245"
export no_proxy="$NO_PROXY"
mkdir -p "$WT/logs"
LOG="$WT/logs/$NAME.log"
cd "$WT" || exit 1

watchdog() {  # <pid> <log> <stall-seconds>
  local pid="$1" log="$2" stall="$3" last=-1 same=0 size
  while kill -0 "$pid" 2>/dev/null; do
    size=$(wc -c < "$log" 2>/dev/null || echo 0)
    if [ "$size" = "$last" ]; then same=$((same + 10)); else same=0; fi
    last=$size
    if [ "$same" -ge "$stall" ]; then
      echo "=== watchdog: no log growth for ${stall}s, restarting" >> "$log"
      kill -TERM "$pid" 2>/dev/null; sleep 3; kill -KILL "$pid" 2>/dev/null
      return
    fi
    sleep 10
  done
}

for i in $(seq 1 "$ATTEMPTS"); do
  before=$(git rev-list --count main..HEAD 2>/dev/null || echo 0)
  echo "=== attempt $i start $(date -u +%FT%TZ) commits=$before" >> "$LOG"
  timeout 2400 codex exec --sandbox danger-full-access \
    -c model="$MODEL" -c model_reasoning_effort="ultra" \
    "Read $BRIEF at the repo root of this worktree and execute it to completion. Work autonomously, commit on your branch, do not push, do not merge." \
    >> "$LOG" 2>&1 </dev/null &
  CPID=$!
  watchdog "$CPID" "$LOG" 240 &
  WPID=$!
  wait "$CPID"; rc=$?
  kill "$WPID" 2>/dev/null
  # 429 quota_exhausted is not a network fault: retrying cannot help, and it costs 8 minutes per attempt.
  if grep -qE "quota_exhausted|"code":"rate_limit" "$LOG" 2>/dev/null; then
    echo "=== quota exhausted upstream, stopping instead of retrying" >> "$LOG"
    printf '{"worker":"%s","commits":%s,"status":"quota","finished":"%s"}\n' \
      "$NAME" "$(git rev-list --count main..HEAD)" "$(date -u +%FT%TZ)" > "$WT/logs/$NAME.done"
    exit 2
  fi
  after=$(git rev-list --count main..HEAD 2>/dev/null || echo 0)
  echo "=== attempt $i end rc=$rc commits=$after" >> "$LOG"
  sleep $((15 * i))
done
echo "=== giving up after $ATTEMPTS attempts, commits=$(git rev-list --count main..HEAD)" >> "$LOG"

# completion marker so a supervisor can pick the work up without polling the log
{
  printf '{"worker":"%s","head":"%s","commits":%s,"branch":"%s","finished":"%s"}\n' \
    "$NAME" "$(git rev-parse --short HEAD)" "$(git rev-list --count main..HEAD)" \
    "$(git rev-parse --abbrev-ref HEAD)" "$(date -u +%FT%TZ)"
} > "$WT/logs/$NAME.done"
