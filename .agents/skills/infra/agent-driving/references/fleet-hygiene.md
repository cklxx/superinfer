# Keeping a fleet of agent sessions from accumulating cost and state

## Worktrees and branches

MEASURED: `git worktree list | wc -l` reached **30** entries with **11** branches ahead of main. Check both
before claiming a clean tree.

The owner's standing order is 「工作树用完就删除」 — delete a worktree as soon as its work is merged or
consumed. Keep only trees with commits still ahead of main; delete merged branches with `git branch -D`
(ahead=0 is safe, ahead>0 is not).

## The scheduler is inventoried before you take over

Every cron job that can rent a GPU, or drive one, must be listed and paused until re-armed by hand.
MEASURED: a leftover hourly supervisor rented an H200 unattended and nobody could say who ordered it.

When asked to stop a noisy loop:

1. list jobs, inspect the latest errors, identify the matching job before pausing it; preserve experiment
   runners and unrelated jobs. Check separately for an already-running invocation — pausing future ticks does
   not stop one in flight.
2. Read back the exact scheduler target and require `enabled=false` before reporting it stopped. Say
   "paused", not "deleted", when the definition remains. Do not recreate the loop under another name.
3. If the stopped job performed automatic deletion, state that this protection is now disabled, and keep the
   exact resource identity, deadline, export requirement and teardown owner.
4. A failed status read means UNKNOWN; it does not authorize another launch.

A completion poll is not a hard-budget watchdog. Direct supervision is best effort, not an unattended cost
guarantee. Do not create recurring screenshot, retry or watchdog jobs merely to demonstrate supervision.

## Gates run in their own worktree

A suite that runs while another session edits the main checkout mixes two states, and the dirty files are as
likely to be your own uncommitted edits as theirs — read `git status --porcelain` and `git log --oneline -1`
before accusing the other session. Commit your edits on a branch, add a worktree from that commit, run the
gate there.

A merge is not a pass: run the gate and read the tail line. Fast gate per merge, full suite once per batch in
the background — MEASURED: serialising four full-suite runs costs two hours.

## Another human's session in the same tmux server

The owner drives his own session in the `web` tmux session (window 1 `claude`, window 2 a `fish` shell in a
worktree). It owns every `si-*` branch and every `/data/tmp/wt-si-*` worktree, and it moves fast — MEASURED:
300+ commits on main in an afternoon.

Read those branches and worktrees freely. Never commit into them, never kill its `pytest`/`bench_w4a8`
children (recognisable by `/home/ckl/.claude/shell-snapshots/` in the parent `zsh -c` line), and send it a
note only when asked.

When he says 「你只读」 the whole turn is read-only: probe with `git`, `ps`, `find -newermt` and
`tmux capture-pane`, and take no commit, push, `send-keys`, kill or worktree change. A later 「发给他」 is the
signal that writing is allowed again.

## A status table is a claim about git, not a fact

MEASURED: a row still said `world=4 not started` while `--world {4,8}` was already in main and the branch was
at ahead=0. Before quoting or forwarding a table, confirm each row against the artifact, and when a row
contradicts git, say which row and give the commit. A stale table's own paths are the tell — a failing
`ls docs/reports/*.md` means you are reading a path from an old session.
