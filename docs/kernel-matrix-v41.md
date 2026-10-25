# V4.1 kernel matrix

One row per V4.1 role: the implemented candidates, the source commit of each, the measured winner (or
`pending device` with the command that fills it), and the decision. Rows are added by the KX workers; the
harness that fills the H200 column is `lab/microbench.py` (branch `kx-microbench`).

| Role | Candidates (source) | Measured winner | Decision |
|---|---|---|---|
| `rope_cast` | `vllm`: `fused_inv_rope_fp8_quant`, vllm-project/vllm@`6f51433838b858a9cd0478b2ffee4d2c610a1712`, `vllm/models/deepseek_v4/common/ops/fused_inv_rope_fp8_quant.py`, Apache-2.0, copied to `superinfer/kernels/upstream/vllm/`; `triton`: the in-tree `norm_rope_cast_triton` (reference only); `tilelang`: tile-kernels `apply_rotary` + `per_token_cast` (the `rotary+per_token_cast` fallback) | H200: `pending device`. SM89 (RTX 4070 Ti SUPER, not the target): `vllm` 1.91 / 2.02 / 3.37 / 8.67 / 37.25 µs graph at 1 / 8 / 32 / 128 / 512 tokens, against `triton` 1.84 / 2.43 / 3.77 / 9.99 / 43.22 µs (`artifacts/microbench-small/rope_cast.json`) | `triton_rope_cast` runs `vllm`. FlashInfer `rope_quantize_fp8` takes a static per-tensor scale and SGLang's DSV4 inverse-RoPE path writes bf16 or SM100 UE8M0, so neither computes the role's per-128 FP32 scales |

## rope_cast

Shapes (V4.1, 64 heads x 512, RoPE on the last 64 columns, interleaved, quant group 128), for the harness:

```sh
python bench/small/rope_cast.py --shapes
```

`{"tokens": t, "heads": 64, "head_dim": 512, "rotary_dim": 64, "group": 128}` for t in 1, 8, 32, 128, 512.

Commands on the H200 node, from the repo root:

```sh
python bench/small/rope_cast.py                                     # torch / tilelang / triton / vllm, writes artifacts/microbench-small/rope_cast.json
python lab/microbench.py --role rope_cast --impl vllm,triton,current  # once kx-microbench is merged
SUPERINFER_RUN_GPU=1 python -m pytest -q tests/server/kernels/test_rope_cast.py   # the two device tests
```

Numerics, measured on SM89 against the numpy reference `inv_rope_fp8_quant_np`
(`superinfer/kernels/fused/reference.py`, float64 rotation), 64 heads x 512, unit-normal input:

- FP32 scales: bit-identical at 1, 32 and 1024 tokens (relative error 0).
- bf16 before the cast: bit-identical except single-ulp rounding flips, 53 of 33.5M elements at 1024 tokens
  (1 of 1M at 32 tokens). A flip on a value in [2, 4) is 1.56e-2, so the brief's 1e-3 absolute bound holds only
  below 0.25 in magnitude (input std 0.1: max 9.77e-4); the test bounds each element by max(1e-3, one bf16 ulp).
- FP8 codes: 7 of 33.5M differ by one e4m3 step at 1024 tokens, all downstream of those flips.
