# Worker brief — TOX: find the small toxic kernels in a decode step

Repo `~/projects/superinfer`, worktree cut from `main`. Read `docs/brief-common.md`.

Owner's words: 「识别好小的有毒 kernel 重点优化」. In this engine a decode step issues many small
kernels whose cost is launch overhead and memory traffic, not arithmetic. Nobody has measured which
ones they are, so nobody knows what to fuse.

## Your job

1. **Build `bench/toxicity.py`** — a profiler that, given a model family and a decode shape, reports one
   row per kernel: name, call count per step, total ms per step, share of step time, launch overhead
   estimate (count × 3.4 µs), and whether it breaks CUDA graph capture.
   - On this box (RTX 4070 Ti SUPER, SM89) it must run end to end on a small synthetic graph or on a
     truncated fixture: shape-level truth is what you need, not model accuracy.
   - It must print a Markdown table and write `artifacts/toxicity/<family>-<shape>.json`.
   - It must accept `--device-only` for a real run later on H200 and record the device in the artifact.
2. **Enumerate the candidates from the source, not from a guess.** Read
   `deepinfer/model_executor/models/v4_modules/` and `deepinfer/model_executor/layers/tilelang_ops/`
   and list every op that runs per decode token: norms, rope, casts, quantization, top-k, indexer
   remap, KV insert, `situ_and_mul`, `causal_conv1d`, `kpool_compress`, residual adds. For each, record
   file:line and whether a fused equivalent already exists in the tree.
3. **Rank by cost with a number.** Even before a GPU run, estimate bytes moved and launch counts per
   step, and rank. Mark which estimates are bounds and which are measured.
4. **Write the optimization target list**: the top 5 small kernels worth fusing or eliminating, each
   with the fusion you propose, the saving you expect (ms and %), and the risk.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/python bench/toxicity.py --family deepseek_v4_1 --shape decode-b1
```

copy the table into the report.

## Report

`docs/reports/toxicity.md`: the per-kernel table, the ranked target list with expected savings, what
you measured versus bounded, and the H200 command that reproduces it at full size.
