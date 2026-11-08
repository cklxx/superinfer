---
name: agent-liveness
description: "Use when deciding whether an agent session is working, waiting, or stalled. Decides which reads settle it and when to nudge."
version: 1.0.0
---

# Look at files touched and pane tokens: five `claude --resume` processes advanced their timers while no file in any worktree changed for half an hour ← MEASURED

Three reads decide it, never one:
- newest commit: `git log --all --format='%ad %h %s' --date=format:'%H:%M' -8`
- files touched: `find /data/tmp/wt-* -newermt '-15 minutes' -type f -not -path '*/.git/*'`
- the pane: `tmux capture-pane -p -t <target> -S -40`

Pane ends on a selection menu (`Enter to select · ↑/↓ to navigate`) or an empty composer → idle.
Pane shows a spinner with a climbing `↓ <n> tokens` → live turn.
Three reads agree stalled ? nudge : it is waiting.
Sample liveness twice ~20 s apart: `ps -eo pid,etime,args | grep -E '[c]laude|[c]odex'`.

## Trap

`tmux ls`, climbing `etime` and `ps` cannot discriminate → every worker idle is indistinguishable from work: five processes advanced timers with zero file changes in half an hour ← MEASURED.
A frozen CPU counter proves only that the process is not computing → a turn blocked on the API looks identical; never call a session dead from `ps`.
`codex exec` is one-shot → the process exits, the pane falls back to a shell, and the session looks alive while no worker exists.

## Boundary

Three reads agree stalled → nudge with one plain English sentence and nothing else; recovery is a new spinner, not a printed acknowledgement.
`Press up to edit queued messages` → queued, not answered; check again before reporting progress resumed.
Report the pair ("5 live, 2 files touched"), not a headcount; five workers idle for half an hour is a finding to report, not silence.

## Depth

the nudge form the owner asked for, and how to report a delta: `references/nudging-and-reporting-progress.md`
why `tmux ls`, `etime` and `ps` cannot settle it: `references/signals-that-do-not-discriminate.md`
