# Worker brief — OPTFUSE: fuse the worst small kernels

Repo `~/projects/superinfer`, worktree cut from `main`. Read `docs/brief-common.md`.
Inputs: `docs/reports/toxicity.md` and `docs/reports/microbench-small.md` once they exist; until then
start from the source-level candidates (norm+quant, rope+cast, topk+remap, residual+norm).

## Your job

Implement at most three fusions, each behind the existing kernel-table role so nothing else changes:

1. Pick from this list, in this order, and stop at three: (a) RMSNorm + FP8 per-token quant,
   (b) Q-norm + RoPE + cast (the unfused chain the SM90 path runs today), (c) indexer top-k + remap.
2. Each fusion: a Triton implementation under `superinfer/kernels/fused/`, a torch reference test with
   a stated tolerance, registration as an ordered option in `deepinfer/kernels.toml` behind a
   capability (e.g. `triton_fused_small`), and a microbench in `bench/small/` showing before/after.
3. Do not change a frozen seam. Do not touch `vendor/`.
4. Report the measured saving per fusion on SM89, and the number you expect on H200 with the reason
   (bytes saved, launches removed).

## Acceptance

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/kernels && .venv/bin/python bench/small/run_all.py --device cuda
```

## Report

`docs/reports/opt-fuse.md`: the three fusions, tolerance and observed error, before/after µs per shape,
launches removed per decode step, and the one fusion you rejected and why.
