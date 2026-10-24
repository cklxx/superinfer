#!/bin/bash
# Usage: launch-group.sh <GROUP> <WORKTREE> <BRIEF-RELATIVE-TO-REPO>
set -u
NAME="$1"; WT="$2"; BRIEF="$3"
REPO=/home/ckl/projects/superinfer
export PATH="$HOME/.local/bin:$HOME/.bun/bin:/usr/bin:/bin"
mkdir -p "$WT/logs"; LOG="$WT/logs/$NAME.log"
echo "START $(date -u +%FT%TZ) $BRIEF" > "$LOG"
cd "$WT" || exit 1
codex exec --sandbox danger-full-access -c model=gpt-6.1-sol -c model_reasoning_effort=high \
  "$(cat "$REPO/$BRIEF")" >> "$LOG" 2>&1
echo "EXIT=$?" >> "$LOG"
