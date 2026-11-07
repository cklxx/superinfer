---
name: agent-liveness
description: "Use when deciding whether an agent session is working, waiting, or stalled. Decides which reads settle it and when to nudge."
version: 1.0.0
---

# Three reads decide it, never one

newest commit: `git log --all --format='%ad %h %s' --date=format:'%H:%M' -8`
files touched: `find /data/tmp/wt-* -newermt '-15 minutes' -type f -not -path '*/.git/*'`
the pane: `tmux capture-pane -p -t <target> -S -40`

pane ends on a selection menu (`Enter to select · ↑/↓ to navigate`) or an empty composer → idle
pane shows a spinner with a climbing `↓ <n> tokens` → live turn
three reads agree stalled ? nudge : it is waiting

## Depth

the nudge form the owner asked for, and how to report a delta: `references/nudging-and-reporting-progress.md`
why `tmux ls`, `etime` and `ps` cannot settle it: `references/signals-that-do-not-discriminate.md`
