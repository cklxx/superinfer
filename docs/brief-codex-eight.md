# Automate the eight-card stage of the W4A8 MPK loop

You are Codex working in this worktree on branch `codex-eight`. Read the repository first: `docs/reports/8card-design.md`,
`docs/reports/alpha-measured-8xh200.md`, `docs/reports/h200-w4a8-first-device-run.md`, `scripts/smoke-w4a8.sh`,
`scripts/bench-w4a8.sh`, `superinfer/mpk/adapters/mirage/single_card.py`.

## The gap you are closing

One H200 today produced real device numbers for the single-card path (decode 113.59 tok/s, ITL p50 8.804 ms, TTFT
17,978 ms, peak HBM 62.8 GB, weights w4a8) but failed determinism, and the eight-card path has **no automated way to run at
all**: the release shard is never fetched onto the node, so `bench --layout eight --model DIR` cannot be exercised. A
supervisor loop boots one node every 30 minutes; when the single-card determinism passes it will move to stage `eight`,
which today only logs "no automated path yet".

## Deliverable

One script, `scripts/bench-eight-w4a8.sh`, that a rented 8×H200 node can run end to end:

1. **Fetch the shard it needs.** The release is 8 shards; rank 0 needs its own slice (64,776,101,896 B stored per card,
   `docs/reports/artifacts/v41-ownership-w8.tsv`). Download only the files this rank needs, resumable, with a byte
   count printed before and after. Do not download the full 475 GB. If the HF endpoint needs a proxy, take
   `HF_ENDPOINT` / `HTTPS_PROXY` from the environment and say which one was used.
2. **Check the machine before it measures.** Eight cards, all sm90, ≥140 GB each, NVLink or NV18 all-to-all visible,
   `mpirun` present, and the W4A8 plan building for world 8 with 81 collectives per token. Print each row as
   `OK`/`FAIL <reason>`.
3. **Run the bench** with `--layout eight`, the G6 protocol (batch 1, prompt 2048, out 256, greedy, 100 warmup, 3 reps),
   collectives folded at the measured alpha (34.68 µs, read from the report JSON, never hard-coded).
4. **Emit one verdict line**: `BENCH-eight-W4A8: PASS|FAIL <reason>` and, on pass, the same field set the single-card
   bench reports plus per-rank ITL spread and the collective share of ITL.
5. **Keep logs that can explain a failure**: per-rank stdout, the report JSONL, `nvidia-smi` topology, the resolved plan
   (ops, weights, task count), and the collectives count — under `lab/runs/bench-eight-w4a8-<utc>-<sha>/`.

## Constraints

- `export TMPDIR=/workspace/tmp` on the node (a rented node has no `/data`; nvcc dies if TMPDIR points there).
- No GPU rental from your side. Build and test what can be tested on CPU: `--dry-run` path, argument parsing, the shard
  byte plan, the preflight rows, the log layout, and the verdict formatting.
- Black-box tests only, in `tests/mpk/test_bench_eight.py`: drive the script as a subprocess, parse its lines. No
  monkeypatching internals, no asserting log record names.
- Do not change `single_card.py`'s public CLI, the REPORT schema, or any existing verdict line.
- `python -m pytest tests -q` must stay green (currently 385 passed / 103 skipped on main).

## Report back

The script name, its `--dry-run` output in full, the test file's pass count, and the three numbers a real run will produce
that a dry run cannot (name them, do not fabricate them).
