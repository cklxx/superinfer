# The liveness signals that cannot tell idle from working

## What does not discriminate

`tmux ls` → a session exists; says nothing about a worker
climbing `etime` → MEASURED: five `claude --resume` processes advanced their timers while no file in any worktree changed for half an hour — every worker idle, indistinguishable from work
frozen CPU counter in `ps -o time` → proves only that the process is not computing; a turn blocked on the API looks identical, so never call a session dead from `ps` alone
`codex exec` → one-shot: the process exits, the pane falls back to a shell, and the session looks alive while no worker exists

the discriminator that does not lie → edits plus pane tokens
report the pair ("5 live, 2 files touched") rather than a headcount
sample liveness twice ~20 s apart: `ps -eo pid,etime,args | grep -E '[c]laude|[c]odex'`

