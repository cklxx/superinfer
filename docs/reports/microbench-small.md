# Microbench: the small decode ops (MBSMALL)

Branch `mb-small`. Suite: `bench/small/` — one script per op on the shared runner `bench/small/_runner.py`,
plus `bench/small/run_all.py`. Each script runs on its own (`.venv/bin/python bench/small/topk.py --device cuda`)
and writes `artifacts/microbench-small/<op>.json`; `run_all.py` also writes `all.json`. The artifacts from the
run below are committed under `artifacts/microbench-small/`.

## What is measured

Each op has two impls:

- **`torch`**: the unfused eager composition, which is what the engine runs when no fused kernel is selected
  for the role. For RMSNorm-add it is `norm_ref` from `tilelang_ops/norm.py`.
- **`triton`**: one fused kernel written for this suite, the single-kernel floor. kpool_compress is vLLM's
  `_kpool_softmax_rotate_write_cache_kernel` (Apache-2.0), reduced to the fp32-scale cache write.

Before any shape is timed, both impls run on fresh clones of the same inputs and are compared with an fp32
torch reference on the same device. The metric is the scaled max error `max|impl − ref| / max|ref|`, the same
one `tests/server/kernels/numerics` uses. Each op's tolerance gives its reason in the source (bf16 output
rounding 2⁻⁷; e4m3 half-ulp 2⁻⁴ plus bf16 slack; 0 for top-k ids and KV copies). If any row goes over its
tolerance, the script and `run_all.py` exit 1.

Columns:

- `kernels`: CUDA kernels per call, counted with torch.profiler.
- `eager µs`: back-to-back calls with no CUDA graph, so host dispatch is included.
- `graph µs`: the same calls captured in one CUDA graph and replayed, so it is device time.
- `GB/s` and `items/s`: computed from graph µs.
- `bound`: compares each row against two floors measured in the same process. The launch floor is a 1-kernel
  no-op at 0.74 µs graph and 4.46 µs eager. The copy peak is a 256 MiB D2D copy at 615 GB/s.
  - `bw`: the row reaches at least 50 % of the copy peak.
  - `launch`: graph µs ≤ 2 × kernels × the launch floor.
  - `latency`: neither of the above.

Medians over 7 rounds of 200 calls.

Shape choices the brief left open: RoPE uses 32 heads, with neox rotate-half on the trailing 64 dims. Gated
RMSNorm normalizes 128-wide heads and uses a sigmoid gate (KDA output norm). group_quant also covers hidden
4096 next to 7168. top-k covers rows 1 and 32. causal_conv1d `tokens` is the decode batch, one token per
sequence, with state carry. kpool_compress writes ⌈tokens/4⌉ pools.

## Acceptance

```sh
PYTHON=$HOME/projects/superinfer/.venv/bin/python scripts/gate.sh && .venv/bin/python bench/small/run_all.py --device cuda
```

Exit code **0**. Gate tail: `1054 passed, 126 skipped`. Run tail: `96 rows over 8 ops, 0 failed`.

**Why the gate runs with `PYTHON=`.** The brief's literal command (`scripts/gate.sh` on the worktree `.venv`)
exits 1 here. This is not caused by this branch. The run needs a CUDA torch in `.venv`. Once CUDA torch can
see the SM89 card, 42 existing tests fail: 41 in `tests/server/sm90/` and
`tests/server/bench/test_kernels.py::test_cpu_step_end_to_end[m1]`. All 42 have one root cause:
`deepinfer.platform.PlatformGPU()` maps the visible device to `sm89`, and `platform_facts` rejects it with
`Unsupported platform 'sm89'`. `deepinfer/` may not be edited (D-2). `tests/server/kernels/numerics/_fixture.py`
already works around this by building the platform with `PlatformGPU.__new__` and pinning the profile; those
42 tests do not. Measured on the same tree:

| interpreter | gate |
|---|---|
| main checkout `.venv`, no torch, which is the box the gate is written for | exit 0, 1054 passed |
| worktree `.venv` with torch 2.10.0+cu128 | exit 1, the same 42 failures, before and after this branch |

The fix is to give those tests the numerics fixture's pinned-profile construction. That work belongs to the
owner of `tests/server/sm90`.

**Environment.** Commands that actually ran, from the mirrors in `docs/conventions-downloads.md`:

```sh
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-server.txt                    # pypi.tuna.tsinghua.edu.cn
uv pip install --python .venv/bin/python --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/ torch==2.10.0+cu128
```

Triton 3.6.0 came in with torch.

Device from the JSON: NVIDIA GeForce RTX 4070 Ti SUPER, sm89, driver 615.71.09, CUDA runtime 12.8,
torch 2.10.0+cu128, triton 3.6.0.

Tests: `tests/server/bench/test_small.py` (+1). It runs `run_all.py --device cpu` in a subprocess, so the torch
impls get checked against the reference on every shape, and it checks the JSON. It runs in a subprocess so
that `tests/server/adapter/test_conversions.py` keeps passing, because that test asserts torch is not
imported. It is skipped when torch is absent. Server tests: 1054 → 1054 passed, 125 → 126 skipped on the
gate interpreter.

## The table

```
device: NVIDIA GeForce RTX 4070 Ti SUPER sm89 driver 615.71.09 torch 2.10.0+cu128 triton 3.6.0
floors: launch 4.46 µs eager / 0.74 µs graph, copy peak 615 GB/s
| op | shape | impl | kernels | eager µs | graph µs | GB/s | items/s | max err | tol | ok | bound |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|---|---|
| causal_conv1d | hidden=4096 tokens=1 | torch | 6 | 55.85 | 6.43 | 16.6 | - | 4.43e-03 | 1.6e-02 | yes | launch |
| causal_conv1d | hidden=4096 tokens=1 | triton | 1 | 20.00 | 1.43 | 74.7 | - | 2.52e-03 | 1.6e-02 | yes | launch |
| causal_conv1d | hidden=4096 tokens=32 | torch | 6 | 72.94 | 17.82 | 120.0 | - | 5.50e-03 | 1.6e-02 | yes | latency |
| causal_conv1d | hidden=4096 tokens=32 | triton | 1 | 20.17 | 3.77 | 566.4 | - | 2.16e-03 | 1.6e-02 | yes | bw |
| group_quant | hidden=7168 group=128 tokens=1 | torch | 8 | 108.13 | 8.88 | 2.5 | - | 3.17e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=7168 group=128 tokens=1 | triton | 1 | 25.02 | 0.94 | 23.1 | - | 3.17e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=7168 group=128 tokens=8 | torch | 8 | 101.45 | 9.57 | 18.2 | - | 3.34e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=7168 group=128 tokens=8 | triton | 1 | 25.79 | 1.02 | 169.6 | - | 3.34e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=7168 group=128 tokens=32 | torch | 8 | 100.96 | 12.97 | 53.6 | - | 2.79e-02 | 7.0e-02 | yes | latency |
| group_quant | hidden=7168 group=128 tokens=32 | triton | 1 | 24.35 | 1.39 | 501.2 | - | 2.79e-02 | 7.0e-02 | yes | bw |
| group_quant | hidden=4096 group=128 tokens=1 | torch | 8 | 101.59 | 9.58 | 1.3 | - | 3.50e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=4096 group=128 tokens=1 | triton | 1 | 24.31 | 1.01 | 12.3 | - | 3.50e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=4096 group=128 tokens=8 | torch | 8 | 101.37 | 9.99 | 9.9 | - | 3.17e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=4096 group=128 tokens=8 | triton | 1 | 24.90 | 1.09 | 91.4 | - | 3.17e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=4096 group=128 tokens=32 | torch | 8 | 102.39 | 11.07 | 35.9 | - | 2.79e-02 | 7.0e-02 | yes | launch |
| group_quant | hidden=4096 group=128 tokens=32 | triton | 1 | 24.62 | 1.25 | 318.8 | - | 2.79e-02 | 7.0e-02 | yes | bw |
| kpool_compress | tokens=1 | torch | 25 | 336.05 | 31.24 | 0.1 | - | 3.60e-02 | 7.8e-02 | yes | launch |
| kpool_compress | tokens=1 | triton | 1 | 17.26 | 1.38 | 3.1 | - | 3.60e-02 | 7.8e-02 | yes | launch |
| kpool_compress | tokens=32 | torch | 25 | 339.89 | 35.72 | 0.6 | - | 3.39e-02 | 7.8e-02 | yes | launch |
| kpool_compress | tokens=32 | triton | 1 | 17.30 | 1.38 | 14.1 | - | 3.39e-02 | 7.8e-02 | yes | launch |
| kv_insert | pages=1 tokens=1 | torch | 2 | 25.27 | 3.13 | 0.7 | - | 0.00e+00 | 0.0e+00 | yes | latency |
| kv_insert | pages=1 tokens=1 | triton | 1 | 12.28 | 1.03 | 2.2 | - | 0.00e+00 | 0.0e+00 | yes | launch |
| kv_insert | pages=1 tokens=32 | torch | 2 | 25.90 | 3.32 | 22.3 | - | 0.00e+00 | 0.0e+00 | yes | latency |
| kv_insert | pages=1 tokens=32 | triton | 1 | 12.28 | 1.05 | 70.1 | - | 0.00e+00 | 0.0e+00 | yes | launch |
| kv_insert | pages=8 tokens=1 | torch | 2 | 25.45 | 3.16 | 0.7 | - | 0.00e+00 | 0.0e+00 | yes | latency |
| kv_insert | pages=8 tokens=1 | triton | 1 | 12.39 | 1.01 | 2.3 | - | 0.00e+00 | 0.0e+00 | yes | launch |
| kv_insert | pages=8 tokens=32 | torch | 2 | 24.80 | 3.32 | 22.3 | - | 0.00e+00 | 0.0e+00 | yes | latency |
| kv_insert | pages=8 tokens=32 | triton | 1 | 12.44 | 1.05 | 70.4 | - | 0.00e+00 | 0.0e+00 | yes | launch |
| rmsnorm | gated=0 hidden=5120 tokens=1 | torch | 9 | 102.26 | 10.42 | 3.9 | - | 5.68e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=0 hidden=5120 tokens=1 | triton | 1 | 24.17 | 1.75 | 23.4 | - | 5.68e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=5120 tokens=8 | torch | 9 | 103.46 | 13.97 | 23.5 | - | 6.21e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=5120 tokens=8 | triton | 1 | 24.57 | 1.76 | 185.8 | - | 6.21e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=5120 tokens=32 | torch | 9 | 103.44 | 17.94 | 73.0 | - | 5.55e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=5120 tokens=32 | triton | 1 | 24.24 | 1.87 | 701.8 | - | 5.55e-03 | 7.8e-03 | yes | bw |
| rmsnorm | gated=0 hidden=4096 tokens=1 | torch | 9 | 103.42 | 10.34 | 3.2 | - | 5.24e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=0 hidden=4096 tokens=1 | triton | 1 | 25.09 | 1.52 | 21.5 | - | 5.24e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=4096 tokens=8 | torch | 9 | 103.91 | 13.30 | 19.7 | - | 6.79e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=4096 tokens=8 | triton | 1 | 25.06 | 1.54 | 170.3 | - | 6.79e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=4096 tokens=32 | torch | 9 | 104.83 | 16.46 | 63.7 | - | 6.29e-03 | 7.8e-03 | yes | latency |
| rmsnorm | gated=0 hidden=4096 tokens=32 | triton | 1 | 25.08 | 1.65 | 636.3 | - | 6.29e-03 | 7.8e-03 | yes | bw |
| rmsnorm | gated=1 hidden=5120 tokens=1 | torch | 12 | 144.51 | 14.45 | 2.1 | - | 2.94e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=1 hidden=5120 tokens=1 | triton | 1 | 20.41 | 1.37 | 22.5 | - | 2.94e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=1 hidden=5120 tokens=8 | torch | 12 | 149.08 | 15.30 | 16.1 | - | 3.10e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=1 hidden=5120 tokens=8 | triton | 1 | 20.29 | 1.40 | 175.2 | - | 3.10e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=1 hidden=5120 tokens=32 | torch | 12 | 139.14 | 17.46 | 56.3 | - | 3.10e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=1 hidden=5120 tokens=32 | triton | 1 | 20.43 | 1.64 | 600.6 | - | 3.10e-03 | 7.8e-03 | yes | bw |
| rmsnorm | gated=1 hidden=4096 tokens=1 | torch | 12 | 143.95 | 14.43 | 1.7 | - | 2.87e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=1 hidden=4096 tokens=1 | triton | 1 | 20.32 | 1.37 | 18.0 | - | 2.87e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=1 hidden=4096 tokens=8 | torch | 12 | 145.20 | 15.12 | 13.0 | - | 3.10e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=1 hidden=4096 tokens=8 | triton | 1 | 20.45 | 1.38 | 142.4 | - | 3.10e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=1 hidden=4096 tokens=32 | torch | 12 | 145.04 | 16.88 | 46.6 | - | 3.10e-03 | 7.8e-03 | yes | launch |
| rmsnorm | gated=1 hidden=4096 tokens=32 | triton | 1 | 20.43 | 1.55 | 508.0 | - | 3.10e-03 | 7.8e-03 | yes | bw |
| rope_fp8 | head_dim=64 tokens=1 | torch | 20 | 318.11 | 25.08 | 0.3 | - | 2.85e-02 | 7.0e-02 | yes | launch |
| rope_fp8 | head_dim=64 tokens=1 | triton | 1 | 27.51 | 1.17 | 5.6 | - | 2.85e-02 | 7.0e-02 | yes | launch |
| rope_fp8 | head_dim=64 tokens=32 | torch | 20 | 336.79 | 27.17 | 7.7 | - | 2.81e-02 | 7.0e-02 | yes | launch |
| rope_fp8 | head_dim=64 tokens=32 | triton | 1 | 27.59 | 1.81 | 115.3 | - | 2.81e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=128 tokens=1 | torch | 20 | 317.77 | 26.68 | 0.5 | - | 2.85e-02 | 7.0e-02 | yes | launch |
| rope_fp8 | head_dim=128 tokens=1 | triton | 1 | 26.63 | 1.20 | 10.5 | - | 2.85e-02 | 7.0e-02 | yes | launch |
| rope_fp8 | head_dim=128 tokens=32 | torch | 20 | 319.72 | 29.88 | 13.6 | - | 2.79e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=128 tokens=32 | triton | 1 | 26.69 | 1.80 | 224.9 | - | 2.79e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=192 tokens=1 | torch | 20 | 316.48 | 26.91 | 0.7 | - | 3.32e-02 | 7.0e-02 | yes | launch |
| rope_fp8 | head_dim=192 tokens=1 | triton | 1 | 26.26 | 1.26 | 14.9 | - | 3.34e-02 | 7.0e-02 | yes | launch |
| rope_fp8 | head_dim=192 tokens=32 | torch | 20 | 332.35 | 31.30 | 19.2 | - | 3.29e-02 | 7.0e-02 | yes | latency |
| rope_fp8 | head_dim=192 tokens=32 | triton | 1 | 26.53 | 2.02 | 297.4 | - | 3.29e-02 | 7.0e-02 | yes | latency |
| situ_and_mul | hidden=2304 tokens=1 | torch | 9 | 89.75 | 9.12 | 1.5 | - | 5.28e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2304 tokens=1 | triton | 1 | 19.37 | 1.14 | 12.2 | - | 3.00e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2304 tokens=32 | torch | 9 | 92.53 | 11.09 | 39.9 | - | 7.29e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2304 tokens=32 | triton | 1 | 18.85 | 1.36 | 325.5 | - | 2.28e-03 | 3.1e-02 | yes | bw |
| situ_and_mul | hidden=2048 tokens=1 | torch | 9 | 90.04 | 8.54 | 1.4 | - | 9.74e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2048 tokens=1 | triton | 1 | 18.39 | 1.14 | 10.8 | - | 2.06e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2048 tokens=32 | torch | 9 | 91.35 | 10.94 | 35.9 | - | 7.67e-03 | 3.1e-02 | yes | launch |
| situ_and_mul | hidden=2048 tokens=32 | triton | 1 | 19.03 | 1.24 | 318.5 | - | 2.39e-03 | 3.1e-02 | yes | bw |
| topk | candidates=512 k=128 rows=1 | torch | 3 | 28.38 | 9.85 | 0.3 | 5.2e+07 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=128 rows=1 | triton | 1 | 16.96 | 2.40 | 1.1 | 2.13e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=128 rows=32 | torch | 3 | 28.75 | 11.69 | 7.0 | 1.4e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=128 rows=32 | triton | 1 | 17.12 | 2.43 | 33.7 | 6.74e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=512 rows=1 | torch | 3 | 28.86 | 17.19 | 0.2 | 2.98e+07 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=512 rows=1 | triton | 1 | 17.32 | 2.54 | 1.6 | 2.02e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=512 rows=32 | torch | 3 | 28.75 | 16.83 | 7.8 | 9.73e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=512 k=512 rows=32 | triton | 1 | 17.25 | 2.56 | 51.2 | 6.4e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=128 rows=1 | torch | 3 | 29.56 | 14.29 | 0.6 | 1.43e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=128 rows=1 | triton | 1 | 17.36 | 9.34 | 0.9 | 2.19e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=128 rows=32 | torch | 3 | 28.97 | 16.44 | 16.9 | 3.99e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=128 rows=32 | triton | 1 | 17.11 | 9.36 | 29.8 | 7e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=512 rows=1 | torch | 3 | 28.93 | 22.28 | 0.5 | 9.19e+07 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=512 rows=1 | triton | 1 | 17.44 | 14.06 | 0.7 | 1.46e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=512 rows=32 | torch | 3 | 28.72 | 22.89 | 14.3 | 2.86e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=2048 k=512 rows=32 | triton | 1 | 17.01 | 14.07 | 23.3 | 4.66e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=128 rows=1 | torch | 3 | 31.49 | 29.53 | 1.1 | 2.77e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=128 rows=1 | triton | 1 | 36.59 | 35.98 | 0.9 | 2.28e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=128 rows=32 | torch | 3 | 39.72 | 37.81 | 28.2 | 6.93e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=128 rows=32 | triton | 1 | 37.09 | 36.80 | 28.9 | 7.12e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=512 rows=1 | torch | 3 | 42.00 | 40.00 | 0.9 | 2.05e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=512 rows=1 | triton | 1 | 70.99 | 70.17 | 0.5 | 1.17e+08 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=512 rows=32 | torch | 3 | 47.12 | 45.28 | 24.6 | 5.79e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
| topk | candidates=8192 k=512 rows=32 | triton | 1 | 71.48 | 70.83 | 15.7 | 3.7e+09 | 0.00e+00 | 0.0e+00 | yes | latency |
96 rows over 8 ops, 0 failed; wrote /home/ckl/projects/superinfer-wt/MBSMALL/artifacts/microbench-small/
```

## Launch-bound versus bandwidth-bound

**Every unfused torch chain is launch-bound.**

- With a CUDA graph, each kernel in the chain costs 1.0–1.6 µs whatever its size. The rule shows it: graph µs
  ≈ kernels × 1.2 µs (group_quant 8 kernels → 9–13 µs; rope_fp8 20 → 25–31 µs; kpool_compress 25 → 31–36 µs).
- Without a graph, each kernel costs 10–16 µs of host dispatch on this host, so the same chains take
  90–340 µs per call.
- The bytes are negligible. At the 615 GB/s copy peak, the ideal byte time for every op at 1–8 tokens is under
  0.6 µs, and most rows are under 0.1 µs.

**The fused single kernels at 1–8 tokens are also launch-bound.** They take 0.9–1.8 µs, which is one launch
floor plus a short body. At 1 token they stream 2–25 GB/s, which is 0.3–4 % of peak.

**At 32 tokens the fused kernels become bandwidth-bound.** These rows reach 500–700 GB/s:

- RMSNorm (add and gated)
- group_quant
- situ_and_mul
- causal_conv1d at 566 GB/s, 3.8 µs, the largest working set (2.1 MB)

Readings above the 615 GB/s DRAM copy peak (RMSNorm-add 5120×32: 702 GB/s) mean the data is coming from L2.
The working sets are 0.1–2 MB and the L2 is 48 MB, so replays find them resident. A real decode step looks
similar, because each op reads what the previous kernel just wrote.

**Two ops are latency-bound at every size.**

- **top-k.** It is neither launch- nor bandwidth-bound. One CTA owns a row, so time is the same for 1 and
  32 rows: 1 row leaves 65 of 66 SMs idle. Cost grows with candidates and with k.
  - Register bitonic (`triton`) wins below 8192 candidates: 2.4 µs vs 9.8–17 µs.
  - torch's radix select wins at 8192: 30–45 µs vs 36–71 µs.
  - The SM90 indexer selects 2048 out of up to 1M candidates (GLM-5.3), so the real fix is a multi-CTA select,
    not a fusion. This is the one op where fusing removes almost nothing (3 kernels → 1) and the body itself
    is the cost.
- **rope_fp8 at 32 tokens.** The fused kernel takes 1.8–2.0 µs at 115–300 GB/s. Its one-warp-per-(token, head)
  grid with 64–192 lanes leaves bandwidth on the table. A wider tile would help, but the absolute time is
  already about one launch.

**kv_insert** is two kernels (`cat` + `index_put`), about 3.2 µs in a graph and 1.0 µs fused. It is a pure
copy of 1.2–37 KB, so it is launch-bound by definition.

**The Triton host launch path costs more than a torch op.** An uncaptured Triton kernel costs 12–28 µs eager,
against 10–16 µs per torch op. Without CUDA graphs, fusion saves (kernels − 2) × ~12 µs, not
(kernels − 1) × ~12 µs. With graphs, the saving is (kernels − 1) × ~1.2 µs. Any fusion has to run under
graph capture to pay off fully.

## Three ops whose time would vanish if fused into a neighbour

In each case the neighbour already holds the same row in registers and is the only producer of the op's
input. Fusing adds no global traffic and removes the whole call. Savings are per call on this box, graph µs
(eager µs in parentheses):

1. **FP8 per-token-group quant into the preceding RMSNorm (or SiTU) epilogue.**
   - The norm has just computed the row in fp32. Per-128-group amax plus a scale is a register reduction.
     The tilelang `norm()` already has fp8 out forms (`_FP8_SF_LAYOUTS` in `tilelang_ops/norm.py`), so this
     path is the unfused one only on the torch/SM90 route.
   - Removes 8.9–13.0 µs (100–108 µs) per call against torch, or the whole 0.9–1.4 µs of a standalone fused
     kernel. It also drops one bf16 write and re-read of the activations.
   - This is OPTFUSE item (a).
2. **RoPE + FP8 cast into the Q/K-norm kernel before it.**
   - The chain costs 20 kernels: 25–31 µs (316–337 µs) per call.
   - The rotation needs only the row and a cos/sin row. The cast needs only the row's amax.
     `fused_norm_rope_hadamard_cast_store_kvcache` in `tilelang_ops/fused_transform.py` is the tilelang
     version of this fusion.
   - Added to the norm, the whole op disappears: the norm already pays the launch and the row load.
   - This is OPTFUSE item (b).
3. **KV insert (latent ‖ unrotated rope) into the kernel that produces the latent**, either the kv_a norm or
   the projection epilogue.
   - The insert is a pure copy. Fused, it is the producer storing to `cache[slot]` instead of to a scratch
     tensor, which is literally zero extra work.
   - Removes 3.1–3.3 µs (25 µs) per call per layer, with no bytes added.

Runners-up:

- **situ_and_mul into the gate‖up GEMM epilogue.** Removes 8.5–11 µs (90 µs) against torch. Not ranked
  because on SM90 the expert GEMM is a third-party Marlin/DeepGEMM kernel whose epilogue we do not own.
  vLLM's `situ_mul_fp8_quant` fuses the activation with the *next* op's quant instead.
- **kpool_compress.** The most expensive torch chain (25 kernels, 31–36 µs). Fusion is already its own
  kernel (1.4 µs), and its neighbour, the indexer K projection, is a GEMM.

## Files

| file | lines |
|---|---|
| `bench/small/_runner.py` | 310 |
| `bench/small/run_all.py` | 51 |
| `bench/small/rmsnorm.py` | 116 |
| `bench/small/rope_fp8.py` | 103 |
| `bench/small/group_quant.py` | 67 |
| `bench/small/topk.py` | 63 |
| `bench/small/kv_insert.py` | 68 |
| `bench/small/situ_and_mul.py` | 70 |
| `bench/small/causal_conv1d.py` | 86 |
| `bench/small/kpool_compress.py` | 139 |
| `tests/server/bench/test_small.py` | 35 |
| `artifacts/microbench-small/*.json` | the run above |

To add an op, write `bench/small/<op>.py` that builds an `Op(name, shapes, make, reference, impls, tol, bytes)`
and ends with `sys.exit(main(OP))`. `run_all.py` discovers it. The `_runner.py` docstring has the
ten-line skeleton.

## Waiting on

- An H200 run of the same suite: `.venv/bin/python bench/small/run_all.py --device cuda` on the SM90 box. On
  SM90 the per-kernel graph cost and the Triton host launch path will differ.
- The 42 SM89-host test failures described under Acceptance. Their owner is `tests/server/sm90`; D-2 keeps
  `deepinfer/platform.py` closed.
