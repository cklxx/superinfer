# Worker brief — HARNESS: the automated experiment runner

Repo `~/projects/superinfer`, worktree cut from `main`. Implement `lab/` exactly as
`docs/brief-kernel-lab.md` deliverable 1 describes, and nothing else.

Key requirements, restated because they are the acceptance:

- `lab/run.py <config.yaml>` → one JSONL record per measurement + `summary.json`. Each record carries
  the resolved kernel name per role read from the profile, TTFT, p50/p95 inter-token latency, accepted
  tokens/s, peak HBM, fallback-hit count, and the git SHA.
- `lab/compare.py <runA> <runB>` → a table with a verdict per decision rule, never raw numbers alone.
- `lab/report.py <run>` → Markdown block for `docs/`.
- `lab/estimate.py <config>` → GPU-minutes, computed from the config, not typed.
- A fake device backend so `lab/run.py --dry-run` completes on this machine with synthetic but
  deterministic numbers, and `lab/configs/` ships at least the M1, M2, M3, M7 configs seeded from
  `docs/reviews/sm90-gaps.md` §3 with the same decision rules.
- Refuses to run on a dirty tree unless `--allow-dirty`.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/lab && .venv/bin/python lab/run.py --dry-run lab/configs/m1_gemm.yaml
```

The dry run must print the summary table and write the artifacts; paste the output in the report.

## Report

`docs/reports/kernel-lab-harness.md`: files, LOC, test count, one real dry-run artifact path, and the
exact command a person runs on the rented node to produce real data.
