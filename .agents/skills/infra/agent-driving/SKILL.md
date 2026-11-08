---
name: agent-driving
description: "Use when steering another coding-agent session through tmux: sending work, reading its answer, nudging it. Decides what to send, where, and what counts as delivered."
version: 1.0.0
---

# Look at `#{pane_current_command}` before sending: a bare fish shell answers the English sentence as a command — `fish: 未知的命令：You` ← MEASURED

Check first: `tmux display-message -p -t <target> '#{pane_current_command}'` must match `codex*`/`claude*`.
Send: `tmux send-keys -t <target> '<text>'` then `tmux send-keys -t <target> Enter`.
Read: `tmux capture-pane -p -t <target>`.
`-t <session>:<n>` → a window INDEX, not the n-th pane; map it with `tmux list-windows -t <session> -F '#{window_index} #{pane_current_command} #{pane_current_path}'`.
A parked menu swallows the text → send `Escape`, sleep 1, send the text, sleep 1, send `Enter`.

## Length decides the channel

Past a few hundred characters `send-keys` delivers a fragment → the session answers "I can't find the task list" ← MEASURED.
Specification ? write it to a file in the repo and send `Read si-plan.md in this repo root: that is the task list.` : `send-keys` for nudges and status corrections only.
A multipart question goes in ONE send as numbered items (`1) … 2) … 3) …`) → say how many you asked, so a partial answer is visibly partial.

## Reading the answer back

A capture has two ends → 「往上的内容呢」 asks for the other one; the truncation is your choice.
`3% until auto-compact` → its own line in the report; a session near its window drops the thread mid-plan.
The session ends turns with a question to the owner → a summary that drops the ask costs a turn.

## Trap

`send-keys` prints no error when it truncates → the session answers "I can't find the task list" and the failure looks like the agent's confusion ← MEASURED.
`Press up to edit queued messages` in the capture → queued, not read; not answered; do not report progress resumed.
The buffer is finite → a table that filled the screen can be gone; read with a ladder (`-S -120`, then `-S -360`, then `-S -900`) and grep for structural markers, never reconstruct a table you could not see.

## Boundary

A number that cannot produce the run id, the node, the tree commit and the exact log line in one send → not quotable to the owner; ask for all four.
MEASURED-vs-MODEL is the same boundary: "upstream's PR head measured X on our rented node" and "our main is expected to reach X" are different claims.

## Route

pane idle, or working ? infra/agent-liveness : stay
session must talk to a non-vendor model endpoint ? infra/ccd-provider-wrapper : stay
work must land as commits on two remotes ? infra/git-dual-remote : stay

## Depth

fleet hygiene — worktree and branch accumulation, cron inventory, gate isolation: `references/fleet-hygiene.md`
