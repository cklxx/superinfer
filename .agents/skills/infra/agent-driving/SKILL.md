---
name: agent-driving
description: "Use when steering another coding-agent session through tmux: sending work, reading its answer, nudging it. Decides what to send, where, and what counts as delivered."
version: 1.0.0
---

# A pane is not an agent until you have read what it is running

send: `tmux send-keys -t <target> '<text>'` then `tmux send-keys -t <target> Enter`
read: `tmux capture-pane -p -t <target>`
check first: `tmux display-message -p -t <target> '#{pane_current_command}'` must match `codex*`/`claude*`
a bare fish shell receives the English sentence as a command → `fish: 未知的命令：You` ← MEASURED
`-t <session>:<n>` → a window INDEX, not the n-th pane; map it with `tmux list-windows -t <session> -F '#{window_index} #{pane_current_command} #{pane_current_path}'`
`Press up to edit queued messages` in the capture → queued, not read; not answered
a parked menu swallows the text → send `Escape`, sleep 1, send the text, sleep 1, send `Enter`

## Length decides the channel

past a few hundred characters `send-keys` delivers a fragment → the session answers "I can't find the task list" ← MEASURED
the same text pasted as one short sentence → does nothing either
specification ? write it to a file in the repo and send `Read si-plan.md in this repo root: that is the task list.` : `send-keys`
`send-keys` is for nudges and status corrections only

## Reading an answer back

a multipart question goes in ONE send as numbered items (`1) … 2) … 3) …`) → say how many you asked, so a partial answer is visibly partial
read with a ladder: `-S -120`, then `-S -360`, then `-S -900`, and grep the filtered buffer for structural markers (`1. `, `Δ`, table headers, `MEASURED`) rather than eyeballing line counts
the buffer is finite → a table that filled the screen can be gone; the recovery is to ask for it back, which costs one turn and returns real text
never reconstruct a table you could not see
a capture has two ends → 「往上的内容呢」 asks for the other one; `capture-pane` returns both and the truncation is your choice
context warning (`3% until auto-compact`) → its own line in the report; a session near its window drops the thread mid-plan
the session ends turns with a question to the owner → a summary that drops the ask costs a turn

## When two of its statements contradict each other

stop summarising ? ask for the run id, the node, the tree commit and the exact log line in one send : nothing is quotable
a number that cannot produce those four facts → not quotable to the owner
MEASURED-vs-MODEL is the same question: "upstream's PR head measured X on our rented node" and "our main is expected to reach X" are different claims

## Route

pane idle, or working ? infra/agent-liveness : stay
session must talk to a non-vendor model endpoint ? infra/ccd-provider-wrapper : stay
work must land as commits on two remotes ? infra/git-dual-remote : stay

## Depth

fleet hygiene — worktree and branch accumulation, cron inventory, gate isolation: `references/fleet-hygiene.md`
