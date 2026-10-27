# Brief — logs, comparison, and the single command (worker MPKLOGCMP)

The point of this round: one rented session must produce everything needed to keep optimising offline.

Deliver:

1. `docs/log-schema.md` plus `superinfer/logs/run_log.py`: a JSONL writer with one record per event and a fixed schema —
   `run` (model, commit, engine, load, device, start time), `step` (request id, step index, token id, latency µs, hbm
   bytes), `kernel` (role, kernel name, launches, total µs), `summary` (TTFT, p50/p95 ITL, tokens/s, peak HBM). Rotating
   file per run under `lab/runs/<engine>-<stamp>/`. No timestamp-free records.
2. `lab/compare.py` gains a three-row mode: `--rows deepinfer,mpk,ref` reading those run directories; it prints the five
   numbers side by side, the first-32-token diff, and refuses to compare runs whose model, load or commit differ, naming
   the field that differs.
3. `scripts/run-v41-mpk.sh <model-dir>`: the one command. Starts `--engine mpk`, waits for /health, runs
   `scripts/blackbox.py`, runs `lab/run.py lab/configs/s3_mpk.yaml`, collects the logs, and prints the comparison table.
   On failure it stops at the first step, keeps the logs, and says which step failed.
4. `docs/mpk-v41-run.md`: rewrite as the operator sheet — one command, expected first-token time, abort conditions, log
   locations, and the comparison command. It must be usable by someone who has not read any conversation.

Acceptance here, no GPU: `bash scripts/run-v41-mpk.sh --dry-run` prints the table with `pending device` in every numeric
field, creates the run directory, and exits 0. Tests: at most three, black box, on the writer and the comparison refusal.

Rules: no fabricated numbers — a missing measurement is `pending device`. Do not edit `deepinfer/`. Branch `mpk-logcmp`.
Commit small. Do not push, do not merge.
