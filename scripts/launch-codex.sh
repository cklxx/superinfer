#!/bin/bash
# Launch a Codex worker in a worktree.
#   launch-codex.sh <GROUP> <worktree> <brief-relative-to-repo> [model] [effort]
set -u
NAME="$1"; WT="$2"; BRIEF="$3"
MODEL="${4:-gpt-6-astra}"
EFFORT="${5:-ultra}"
REPO=/home/ckl/projects/superinfer
export PATH="$HOME/.local/bin:$HOME/.bun/bin:/usr/bin:/bin"
mkdir -p "$WT/logs"; LOG="$WT/logs/$NAME.log"
echo "START $(date -u +%FT%TZ) $BRIEF model=$MODEL effort=$EFFORT" > "$LOG"
cd "$WT" || exit 1
codex exec --sandbox danger-full-access \
  -c model="$MODEL" -c model_reasoning_effort="$EFFORT" \
  "Read $BRIEF at the repo root of this worktree and execute it to completion. Work autonomously, commit on your branch, do not push, do not merge." \
  >> "$LOG" 2>&1 </dev/null
echo "EXIT=$?" >> "$LOG"
