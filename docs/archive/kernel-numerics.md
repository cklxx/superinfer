# Kernel numerics: one acceptance test per role (KTEST)

Brief: `docs/brief-ktest.md`. Branch `ktest`.

This adds a numerical test for each role of the `deepseek_v4_1` family in `deepinfer/kernels.toml`. Each test
asks the profile which kernel the role resolves to on the device, then calls that kernel through the engine's own
adapter (`attention_backend`, `mlp._grouped_gemm` / `process_moe_weight`, `linear.bf16_gemm_nt`,
`mhc_ops` / `mhc_modeling`, `index_attn`, `V4AttentionBase._init_wv_o_proj` / `_wv_and_o_proj`). It compares the
result with a float32 torch reference on small, seeded tensors and prints the observed error. No kernel was
modified, and none disagreed with its reference. 9 rows ran on the RTX 4070 Ti SUPER (SM89) and all passed.
The other 6 rows are DeepGEMM kernels, which need SM90+. They are written, and they skip here with that reason.

## Files

| file | lines | what |
|---|---|---|
| `tests/server/kernels/numerics/_fixture.py` | 263 | tolerances with reasons, device profile, error metric, JSON record, adapter loader |
| `tests/server/kernels/numerics/conftest.py` | 19 | `env` fixture; records skips raised before a row is named |
| `tests/server/kernels/numerics/test_attention.py` | 94 | `attention.prefill`, `attention.decode` (FP8/UE8M0-32 KV records) |
| `tests/server/kernels/numerics/test_moe.py` | 71 | `moe[bf16xbf16]`, `moe[fp8xfp8]` |
| `tests/server/kernels/numerics/test_gate.py` | 64 | `gate.gemm`, `gate.topk` |
| `tests/server/kernels/numerics/test_mhc.py` | 121 | `mhc.prenorm_gemm`, `mhc.pre`, `mhc.post` |
| `tests/server/kernels/numerics/test_index.py` | 164 | `index`, `candidate_index`, `decode_index` × 3 fact sets |
| `tests/server/kernels/numerics/test_absorb_einsum.py` | 55 | `absorb_einsum` |
| `scripts/kernel-numerics-report.sh` | 43 | runs the marker and prints the table below |
| `pyproject.toml` | +1 | registers the `numerics` marker |
| `tests/server/kernels/__init__.py`, `numerics/__init__.py` | 0 | make the directory a package, so the tests can import `_fixture` relatively (as `tests/server/sm90` already does) |

## Role table (`scripts/kernel-numerics-report.sh`, this machine)

| role | kernel | tolerance | observed max error | obs/tol | result | device |
|---|---|---|---|---|---|---|
| absorb_einsum | `torch_bf16_einsum` | 7.8e-03 | 2.90e-03 | 0.37 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| attention.prefill | `torch_sparse_attention` | 7.8e-03 | 1.78e-03 | 0.23 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| attention.decode | `torch_sparse_attention` | 7.8e-03 | 2.17e-03 | 0.28 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| gate.gemm | `bf16_gemm_nt` | - | - | - | skip: deep_gemm kernels need SM90+; device is NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| gate.topk | `moe_topk_gate` | 1.0e-05 | 0.00e+00 | 0.00 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| index | `fp8_fp4_mqa_logits(non-MX)` | - | - | - | skip: deep_gemm kernels need SM90+; device is NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| candidate_index | `torch_candidate_mqa_logits` | 1.0e-05 | 3.36e-07 | 0.03 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| decode_index[page64] | `fp8_fp4_paged_mqa_logits` | - | - | - | skip: deep_gemm kernels need SM90+; device is NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| decode_index[page64-candidates] | `torch_candidate_mqa_logits` | 1.0e-05 | 2.90e-07 | 0.03 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| decode_index[page32] | `torch_candidate_mqa_logits` | 1.0e-05 | 2.06e-07 | 0.02 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| mhc.prenorm_gemm | `tf32_hc_prenorm_gemm` | - | - | - | skip: deep_gemm kernels need SM90+; device is NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| mhc.pre | `tile_kernels.mhc` | 7.8e-03 | 2.54e-03 | 0.32 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| mhc.post | `tile_kernels.mhc` | 7.8e-03 | 2.20e-03 | 0.28 | pass | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| moe[bf16xbf16] | `m_grouped_bf16_gemm_nt_contiguous` | - | - | - | skip: deep_gemm kernels need SM90+; device is NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |
| moe[fp8xfp8] | `m_grouped_fp8_fp4_gemm_nt_contiguous` | - | - | - | skip: deep_gemm kernels need SM90+; device is NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) | NVIDIA GeForce RTX 4070 Ti SUPER sm89 (sm90 profile) |

`pytest` tail: `9 passed, 6 skipped`; script exit 0. `obs/tol` is the observed error divided by the tolerance.

How to read the table:

- **Device and profile.** The test resolves the profile from the device. SM90 maps to `sm90`, SM100+ to
  `sm100`, and anything older (this SM89 card) also maps to `sm90`. The H200 profile is pinned the same way
  `superinfer/bench/kernels.py` pins it, and the real arch is printed in the label. So the kernels selected here
  are exactly the ones H200 selects, and the same tests run unchanged on the H200.
- **`mhc.pre` on this machine** uses the real `tile_kernels` epilogue, but the split-K partials feeding it come
  from an fp32 torch double of `deep_gemm.tf32_hc_prenorm_gemm` with the same signature, because DeepGEMM is
  absent. The pytest output says so in the case string: `fp32 torch prenorm partials (no deep_gemm)`. When
  `deep_gemm` is importable, the test uses the real GEMM, and the row becomes the full SM90 composition.
  `mhc.prenorm_gemm` tests the GEMM on its own.
- **`gate`** resolves to the composition `bf16_gemm_nt+moe_topk_gate`, so it gets one row per stage. `gate.topk`
  also asserts that the selected expert set matches exactly, and that a masked token routes to `-1` with weight 0.
- **Index rows** also assert that every invalid column is `-inf`, and compare only the valid columns.

Acceptance:

```text
$ scripts/gate.sh && .venv/bin/pytest -q -m numerics tests/server/kernels/numerics
...
834 passed, 105 skipped, 1 warning in 34.54s          # gate.sh; before this branch: 834 passed, 90 skipped
15 skipped, 1 warning in 0.03s                        # .venv has no torch: every numerics test skips, saying why
```

The skip reason in `.venv`: `numerics need torch with CUDA; torch is not importable here (No module named 'torch')`.
With CUDA torch but no device, the reason is `numerics need a CUDA device; torch <v> reports torch.cuda.is_available() == False`.

The tests can fail. In a throwaway check (not committed), I scaled every candidate by 1.02 inside `Env.check`. All
9 runnable rows failed.

## Tolerances and their reasons

Every row uses one metric: **max |candidate − reference| / max |reference|**. The reference is float32 torch, and
it reads the same quantized operands the kernel reads. So FP8 storage error is never part of a tolerance unless
the reason says so, and the bound measures the kernel, not the format. The only exception is `absorb_einsum`,
where the role itself converts the format (its weights are dequantized once to bf16). The table lives in
`TOLERANCES` in `_fixture.py`, keyed by (row, kernel). A kernel with no entry gets no silent default; the row skips
as "no numerics runner".

| row | kernel | bound | reason |
|---|---|---|---|
| attention.prefill | torch_sparse_attention | 2^-7 | bf16 output rounding (unit roundoff 2^-8) plus fp32 reduction order; same bf16 Q/KV |
| attention.decode | torch_sparse_attention | 2^-7 | same; the reference decodes the same FP8/UE8M0-32 KV records, so FP8 storage error is excluded |
| moe | m_grouped_bf16_gemm_nt_contiguous | 2^-7 | bf16 output rounding plus fp32 accumulation order; bf16 products are exact in fp32 |
| moe | m_grouped_fp8_fp4_gemm_nt_contiguous | 1e-2 | same dequantized FP8 operands; Hopper FP8 WGMMA accumulates each 128-wide K block at reduced (~14-bit) precision before FP32 promotion; bf16 output |
| gate.gemm | bf16_gemm_nt | 1e-4 | fp32 output of bf16 operands: products exact, only the K=1024 reduction order differs |
| gate.topk | moe_topk_gate | 1e-5 | fp32 sqrt(softplus) and normalisation; fast-math exp/log/sqrt are a few ulps; expert set must match exactly |
| mhc.prenorm_gemm | tf32_hc_prenorm_gemm | 1e-3 | TF32 rounds the fp32 fn matrix to a 10-bit mantissa (2^-11 relative); bf16 residual is exact in TF32 |
| mhc.pre | tile_kernels.mhc | 2^-7 | bf16 layer input; post/comb mixes are fp32 through sigmoid and Sinkhorn, fed by the TF32 GEMM on SM90 |
| mhc.post | tile_kernels.mhc | 2^-7 | bf16 rounding of x·post + combᵀ·residual computed in fp32 |
| index | fp8_fp4_mqa_logits(non-MX) | 1e-2 | fp32 logits of shared FP8 operands; FP8 WGMMA accumulation; DeepGEMM's own SM90 bound is calc_diff < 5e-6, about 3e-3 relative rms (DeepGEMM `1fc9c66` `tests/test_attention.py:74`) |
| candidate_index | torch_candidate_mqa_logits | 1e-5 | fp32 einsum over dequantized keys and fp32-folded query scales; reduction order only |
| decode_index | torch_candidate_mqa_logits | 1e-5 | fp32 einsum over the dequantized paged index cache; reduction order only |
| decode_index | fp8_fp4_paged_mqa_logits | 1e-2 | as `index` |
| absorb_einsum | torch_bf16_einsum | 2^-7 | dequant error: FP8 × fp32 block-scale weights are rounded once to bf16 (2^-8 each, random sign over 512 terms), plus bf16 output rounding |

On the bf16-output bound: bf16 keeps 8 significant bits, so rounding one output element can move it by 2^-8 of
itself. The bound is twice that, 2^-7 = 7.8e-3. One roundoff covers the final cast, and the second covers fp32
reduction order. My first draft wrote half an ulp as 2^-9. That is wrong at the bottom of each binade, and it would
have put the bound exactly at the rounding floor. I fixed it before the first commit.

## Roles with no kernel to test yet

- **On this machine: all six DeepGEMM rows** (`gate.gemm`, `index`, `decode_index[page64]`, `mhc.prenorm_gemm`,
  `moe[bf16xbf16]`, `moe[fp8xfp8]`). They are written and skip with a reason. DeepGEMM is SM90+ only, and it is not
  installed in any venv here; `vendor/DeepGEMM` is an uninitialised submodule. I wrote their calls from DeepGEMM
  pin `1fc9c66`, specifically `tests/test_bf16.py`, `tests/generators.py`, `tests/test_attention.py` and
  `tests/test_hyperconnection.py` in the EINSUM worker's checkout at `/tmp/einsum-src/dg`. Their first real
  execution will be on the H200. If a call signature is wrong, it shows up there as an error, not as a tolerance
  failure.
- **The SM100 profile has no runners.** These kernels are selected only on SM100 or Ascend: `fused_norm_rope_attn_rope_cast`,
  `flash_mla`, `bf16_mega_moe`, `fp8_fp4_mega_moe`, `bf16_mega_gate`, `mega_mhc`, the MX-FP4 `fp8_fp4_*_mqa_logits`
  variants, `fp8_fp4_sparse_mqa_logits`, `fp8_fp4_paged_sparse_mqa_logits`, `fp8_einsum_fp8_out` and
  `fp8_einsum_bf16_out`. On an SM100 device, these rows skip with
  `no numerics runner for '<kernel>', the kernel profile sm100 selects`.
- **Unreachable on SM90:** the FP4 options of `candidate_index` and `decode_index` (`index_dtype = fp4`). The
  SM90 precision filter drops them.
- **Out of scope:** the `glm_5_3` and `kimi_k3` families. Their roles are probe rows for the vLLM/H200 ports and
  have no adapter inside `deepinfer/` to call.

## Rows close to their tolerance

None reached half its bound here. The highest are `absorb_einsum` (0.37), `mhc.pre` (0.32) and
`attention.decode` / `mhc.post` (0.28). Each of these is a bf16-output row, and its observed error (1.8–2.9e-3) is
the bf16 rounding floor of 2^-8 = 3.9e-3 times the ratio of the rounded element to the maximum. That is expected,
and it should not grow with shape. The rows to watch are the ones **never observed**: every DeepGEMM bound (`moe`
FP8 1e-2, `index` / `decode_index[page64]` 1e-2, `mhc.prenorm_gemm` 1e-3, `gate.gemm` 1e-4, `moe` bf16 2^-7).
These were set from the arithmetic above, not from a measurement. If one fails on the H200, record the observed
value as a finding first. Change a bound only if its stated reason turns out to be wrong, never to make the
row pass.

## CUDA venv (`.venv-gpu`) and how it was built

`.venv` is a symlink to the shared `/home/ckl/projects/superinfer/.venv` (gitignored), which has no torch. For
device runs I built `.venv-gpu` in this worktree with the recipe from `docs/verify/V5.md`:

```sh
uv venv .venv-gpu --python 3.12
printf 'tokenizers==0.22.2\ntransformers==4.57.6\n' > /tmp/ktest/overrides.txt   # server pins win over nested base pins
uv pip install --python .venv-gpu/bin/python -r requirements-server.txt -r requirements-nvidia.txt --overrides /tmp/ktest/overrides.txt
```

Result: torch `2.13.0+cu132` (CUDA 13.2), `tile-kernels 2.1.0`, `tilelang 0.1.15`, driver 615.71.09. TileLang
JIT-compiles `moe_topk_gate` and the `mhc` kernels for SM89 without complaint. `scripts/kernel-numerics-report.sh`
prefers `.venv-gpu` when it exists; `PYTHON=` overrides it.

## Observed outside scope (not changed)

Under `.venv-gpu`, `pytest tests/server` without the numerics tests has 37 failures, all from before this branch.
Thirty-six are in `tests/server/sm90/*` and one is in `tests/server/bench/test_kernels.py`. They fail with
`ValueError: Unsupported platform 'sm89'`: they call `PlatformGPU()`, which rejects any visible CUDA device that
is not SM90 or SM100. Separately, `tests/server/http/test_openapi_served.py` needs `jsonschema`, which
`requirements-server.txt` does not install. Neither problem shows up in the gate, because `.venv` has no CUDA torch.
