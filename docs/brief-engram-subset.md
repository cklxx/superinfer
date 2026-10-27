# Task: a supported Engram-free run, refused by default, named in the run record

Base: `git fetch && git checkout -b cx-runpreflight lead3`. Work in this worktree. CPU only, no GPU rental, never
download the 510 GB checkpoint. `export TMPDIR=/data/tmp` in every command.

## Why

`wire.require_engram_support` refuses every plan that omits Engram, and the V4.1 release carries Engram on layers 1 and
14 of its text stack. So `scripts/run-v41-mpk.sh <model>` fails at bind on a rented node after the checkpoint has been
loaded. Two outcomes are needed, and both are code:

1. **Refuse in one line, before loading.** Step `preflight` must run the Engram check on the plan and print, then stop
   with `exit 3` (a refusal, not a FAIL) unless the operator asked for the subset. The line carries the measured facts:
   layers 1 and 14, tables 366.22 GiB, 45.78 GiB per rank over 8, 82.10 GiB of the 111.62 GiB budget, 29.52 GiB of
   headroom per rank.
2. **A supported subset, off by default.** `--drop-engram-layers` (long form, no short flag) removes those layers'
   lookups from the plan explicitly. When it is on: the session log, `summary.json` and `comparison.txt` each carry one
   line, `ENGRAM-FREE SUBSET: layers 1,14 lookups not run`, and the run's record says which layers the numbers exclude.
   Without the flag, behaviour is exactly today's refusal.

## Rules

- The default path must keep refusing. A test must prove the refusal without the flag and the named subset with it.
- Do not make the plan lie: the plan must record the dropped layers in the same structure that carries `unmodeled`
  today, so any other reader sees the gap.
- One commit per idea. Green before each commit: `pytest tests/mpk -q`, `pytest -q -m portable`. Quote the tails.
- `bash scripts/run-v41-mpk.sh --dry-run` must print `STEP preflight exit=... PASS` and the Engram line on this box (no
  GPU) after your change; paste the lines.
- Do not touch `third_party/` or the vendored Mirage tree.
