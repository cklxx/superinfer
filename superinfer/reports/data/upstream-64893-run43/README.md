# Run 43 (2026-11-03, Texas 4× H200 SXM): vllm#64893 PR head (B) vs our stack, gemm phase INVALID

Pack `ab64893-standalone-v2.tgz` (sha256 `9c7c03fc920e3d0f40826d4467fc384d97b63be2972a08e9d19272a34f031acd`). The grading is in [CLAIMS.md](../../../bench/upstream_ab/CLAIMS.md), record 1, 2026-11-03 addendum "runs 43 and 44".

These are small artifacts copied from the node pull. Each copied file matches its line in `PULL_SHA256SUMS`, which is the node's own list. Some files in that list were not copied: serve logs, metrics, aiperf timeslice and server-metrics exports.

| Path | What |
| --- | --- |
| `gemm/summary.txt`, `gemm/analyze.log`, `gemm/result.json` | the phase verdict (INVALID: A2 not live) and per-arm numbers |
| `gemm/phase.log`, `batch.log` | timeline; skips for time |
| `gemm/b-preflight.log`, `gemm/b-fixcheck.log`, `gemm/b-install.log` | B preflight 19 passed, fixtures, B-OVERLAY PASS |
| `gemm/a-node-check.log`, `gemm/a-prepare.log` | root cause: `mktemp` failed (no /data/tmp on the node), nothing was overlaid |
| `gemm/{b,a}-syn/{flags,live}.txt` | B executor line; A2 paths-live counts, all 0 |
| `gemm/b-syn/b1/`, `gemm/a-syn/a2/` | aiperf `profile_export_aiperf.json`, `profile_export.jsonl` and request keys. b1 = B; a2 = the stock image, not A |
