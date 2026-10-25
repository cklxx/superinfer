#!/bin/bash
# Standard worker launcher: Claude Code, one worktree, one brief, commit-or-stop.
#   launch-claude-worker.sh <NAME> <worktree> <brief> <branch>
set -u
NAME="$1"; WT="$2"; BRIEF="$3"; BRANCH="${4:-$(git -C "$WT" rev-parse --abbrev-ref HEAD)}"
REPO=/home/ckl/projects/superinfer
mkdir -p "$WT/logs"
PROMPT="/tmp/p-$NAME.txt"
printf 'Read %s at this worktree root and execute it to completion. Work autonomously on branch %s. Commit small and often, name what each commit decides, do not push, do not merge, do not edit files outside the brief. If a step needs a device, mark it and record the command instead of guessing. When you stop, write the summary the brief asks for and commit it.\n' "$BRIEF" "$BRANCH" > "$PROMPT"
tmux kill-session -t "cc-$NAME" 2>/dev/null
tmux new-session -d -s "cc-$NAME" -n work -c "$WT" -x 200 -y 50
tmux send-keys -t "cc-$NAME:work" "claude \"\$(cat $PROMPT)\"" Enter
echo "launched cc-$NAME in $WT on $BRANCH"
