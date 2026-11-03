# Run 44 (2026-11-03, Italy 8× H200 SXM, GPUs 0-3): vllm#64893 PR head (B) accuracy, bench and critical path

Pack v3r5 `ab64893-v3r5.tgz` (sha256 `fc1f189e57a238f14bc7cc698f1dc70eb0ac90dd63de7fc165c38b57b7ea01a2`). The grading is in [CLAIMS.md](../../../bench/upstream_ab/CLAIMS.md), record 1, 2026-11-03 addendum "runs 43 and 44". B is the PR head 382b4f475, not si/b-base.

Files under `gemm/` and `batch.log` are copied from the node pull. Each one matches its line in `PULL_SHA256SUMS`. The trace is not included: no `.nsys-rep`, sqlite or `k/kernels.csv.gz` (12 MB). The gsm8k data copies (`train.jsonl`, `test.jsonl`) are left out too.

| Path | What |
| --- | --- |
| `gemm/summary.txt`, `gemm/analyze.log`, `gemm/phase.log`, `batch.log` | phase verdict NO DATA (no a-nsys); timeline and skips |
| `gemm/b-preflight.log`, `gemm/b-fixcheck.log`, `gemm/idxselect2.log` | 19 passed; si-attn's IdxSelect2 probe v2: HAZARD CONFIRMED |
| `gemm/b-nsys/gates/`, `gemm/a2-acc/gates/` | gsm8k c8 / c9 / T0.6 and longctx JSONs + logs for B; gsm8k c8 for A′ |
| `gemm/b-nsys/bo/` | their `vllm bench serve` result (real160, c1, T 0.7) |
| `gemm/b-nsys/capture/`, `gemm/b-nsys/k/inventory.txt`, `step-dev0.txt`, `kern_cuda_gpu_kern_sum.csv` | the capture request, per-replay kernel inventory, step summary, kernel totals |
| `cpath/` | si-gemm's analysis of the pulled sqlite: `README.md` (grade and critical path), `b44-*.md/.csv`, `r27.*` (validation), `cpath_ts.py`, `flips.py`, `gates.txt` (hand-graded q1 gates), `seams.*`; `cpath/SHA256SUMS` |

`cpath/README.md` cites local paths (`/data/tmp/run44/...`, `/data/tmp/run27/...`) where the full pull and traces were kept.
