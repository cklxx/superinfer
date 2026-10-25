# Worker brief — MBSMALL: microbenches for every small op

Repo `~/projects/superinfer`, worktree cut from `main`. Read `docs/brief-common.md`.

The lab harness covers the big roles. The small ops that dominate decode have no microbench at all.
Build them.

## Your job

`bench/small/` with one script per op, each printing a table over a shape sweep and writing JSON:

| op | shapes to cover | metric |
|---|---|---|
| RMSNorm (fused + gated variant) | hidden {5120, 4096}, tokens {1,8,32} | µs, GB/s |
| RoPE apply + cast-to-fp8 | head_dim {64,128,192}, tokens {1,32} | µs, GB/s |
| FP8 per-token-group quant | tokens {1,8,32}, group {128} | µs, GB/s |
| top-k (indexer) | candidates {512,2048,8192}, k {128,512} | µs, items/s |
| KV insert (latent + unrotated rope) | pages {1,8}, tokens {1,32} | µs |
| `situ_and_mul` | hidden {2304,2048}, tokens {1,32} | µs |
| `causal_conv1d` (W=4) | hidden {4096}, tokens {1,32} | µs |
| `kpool_compress` | tokens {1,32} | µs |

Rules:
- Every script compares against a torch reference on the same device and prints the max error; a
  microbench without a correctness check is not allowed.
- Device is the local RTX 4070 Ti SUPER (SM89). Record the device and driver in the JSON.
- Use the domestic mirrors in `docs/conventions-downloads.md` if you need a CUDA torch.
- The scripts must share one runner module (`bench/small/_runner.py`) so a new op is ten lines.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/python bench/small/run_all.py --device cuda
```

with the full table pasted in the report.

## Report

`docs/reports/microbench-small.md`: the table, which ops are launch-bound versus bandwidth-bound, and
the three ops whose time would vanish if fused into a neighbour.
