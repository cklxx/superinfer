# Task: retire pipeline sharding for the device path (design task 10)

Work in this worktree on branch `cx-ranks`. CPU only, no GPU rental. Read
`docs/reports/8card-design.md` (task 10 and the note that pipeline sharding loses: at batch 1 a token
reads the same bytes as one card and each cut moves 40,960 B of residual), and `docs/launch-n-summary.md`.

## What to do

1. Find where the engine maps a launch request to pipeline stages today: `superinfer/engine/mpk.py`,
   `superinfer/server/launch.py`, and the `launch-n` code the design names. Write down the path with file
   and line.
2. Make the device path map rank layouts to the TP/EP shard from the design — `(8, 8, 8)` — and not to
   pipeline stages. Pipeline remains available as a CPU-side tool only, behind its own flag, and must
   refuse for the device path with a message that names it.
3. A black-box test: for `--mpk-ranks 8`, the built plan has one pipeline stage and the shard's rank
   layout is `(8, 8, 8)`; for the pipeline flag, the device path raises with the message you wrote.
   Derive the expectations from the plan, not from a literal stage count.
4. Keep the CLI unchanged where you can. If a flag has to change, say why in the commit message and update
   the one doc that names it.

## Rules

- One commit per idea, message states the root cause.
- `pytest tests -q` green before you commit; quote the tail of the run.
- Do not touch `superinfer/mpk/adapters/mirage/runtime/` (upstream) or the vendored tree.
