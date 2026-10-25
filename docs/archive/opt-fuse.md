# OPTFUSE: fuse the worst small kernels of the V4.1 decode step

Branch `opt-fuse`, cut from `main` at `1d2c16b`. Device for every number here: the LAN box's
NVIDIA GeForce RTX 4070 Ti SUPER (SM89, 66 SMs), driver 615.71.09, torch 2.14.1+cu130, Triton 3.8.0,
TileLang 0.1.15, tile-kernels 2.1.0. No H200 was available. The H200 numbers below are projections,
and each one says what it is built from.

`docs/reports/toxicity.md` and `docs/reports/microbench-small.md` do not exist yet: the TOX and
MBSMALL worktrees were still at the brief commit when this work started. I worked from the
source-level candidates the brief names.

## Outcome

| # | fusion (role) | where it runs | launches removed per decode step | measured saving on SM89 (CUDA graph, vs the TileLang chain DeepInfer runs today) | expected on H200 |
|---|---|---|---:|---|---|
| (b) | inverse RoPE + FP8 per-token cast (`rope_cast`, `triton_rope_cast`) | `V4AttentionBase._wv_and_o_proj`, 1 per layer | 40 | 1.37 / 1.07 / 0.67 µs per call at 1 / 8 / 32 tokens, so 55 / 43 / 27 µs per step | 0.3–1.4 µs per call, 12–56 µs per step |
| (c) | indexer top-k + block-table remap (`index_topk`, `triton_topk_remap`) | `MQA._topk_decode`, index-source layers without candidates (4 of 8) | 4 | 0.47–1.29 µs per call over k ∈ {128, 512}, width 2 K–128 K, 1–32 rows, so 2–5 µs per step | 0.3–1.3 µs per call, 1–5 µs per step, if the Triton top-k core keeps pace with `deep_select` (unmeasured) |
| (a) | residual + RMSNorm + FP8 cast (`rmsnorm_fp8_quant`) | **rejected, not registered** (see below) | 0 | −0.19 to +0.40 µs per call, the same launch count | none expected |

Total: **44 launches removed per V4.1 decode step** (40 decoder layers; MTP draft layers add one
`rope_cast` each when speculation runs). The measured SM89 saving is ≈ 57–60 µs per step at batch 1
and ≈ 30 µs at batch 32. Both registered fusions beat the TileLang chain on every measured shape, and
they beat the torch-op chain (24–44 launches) by 38–117 µs per call.

**Rejected: (a), residual + RMSNorm + FP8 per-token quant.** DeepInfer's TileLang `norm`
(`tilelang_ops/norm.py`, reached through `RMSNorm.forward` from `_hc_pre` at `hc.py:361` and from
`q_a_norm` at `attn.py:492`) already fuses residual add, RMSNorm and the FP8 cast at any group size
into one launch. `fp8_attn` is hard-set (`hugging_face/config.py:254,296`). On SM90 there is no
two-launch norm→cast pair left to fuse. The only one in the tree is `hc.py:315`, on the SM100
`mega_mhc` path. The Triton kernel I built is bitwise against the norm-then-cast chain (TileLang's is
not, see Findings). On the production calls it measured +0.36 to +0.40 µs per call at `q_a_norm`,
+0.39 µs at `_hc_pre` with 1–8 tokens, −0.17 µs at 32 tokens and −0.16 to −0.19 µs with a residual.
That is no launch saved, and a speed edge of the same size as what TileLang's PDL buys it on SM90,
which SM89 cannot measure. I removed its role and its dispatch. `bench/small` keeps it as the
evidence and the H200 re-check. The fourth source candidate, residual + norm, is the same finding:
it is inside TileLang's `norm` and inside (a).

**Also not registered: the Q side of (b).** `_q_b_norm_rope`'s q-norm + RoPE is already one TileLang
launch (`fused_norm_rope_hadamard_cast_store_kvcache`). The Triton kernel loses at decode sizes:
−0.22 µs at 1 token, −0.08 µs at 8, +0.59 µs at 32. The role covers only the output side, where
the chain is two launches (tile-kernels `apply_rotary`, then `per_token_cast`).

## What was built

| piece | path |
|---|---|
| Triton kernels (import without torch/Triton; symbols exist only when Triton imports) | `superinfer/kernels/fused/{rope_cast,topk,norm_quant,_fp8}.py` |
| float32 torch references, written as the unfused chains | `superinfer/kernels/fused/reference.py` |
| tests (3 table cases run anywhere; 42 device cases skip without CUDA torch) | `tests/server/kernels/test_fused_small.py` |
| microbenches: torch / tilelang / unfused / fused per shape, CUDA-graph and eager timing, profiler-counted launches, error vs reference | `bench/small/{_runner,run_all,fused_norm_quant,fused_rope_cast,fused_topk_remap}.py` |
| JSON per op (device, driver, versions, every row) | `docs/reports/artifacts/opt-fuse/*.json` |
| table rows: roles `rope_cast` and `index_topk`, Triton option first behind `triton_fused_small`, unfused chain last | `deepinfer/kernels.toml` |
| build capability `triton_fused_small` (detected when `superinfer.kernels.fused` exports `norm_rope_cast` and `topk_remap` on a CUDA runtime) | `deepinfer/platform.py` |
| call-site dispatch on the role | `deepinfer/model_executor/models/v4_modules/attn.py` (`_wv_and_o_proj`), `index_attn.py` (`_topk_decode`) |

Selection: on SM90 with Triton importable, `rope_cast → triton_rope_cast` (requires
`packed_scales = false`: the kernel writes FP32 scales) and `index_topk → triton_topk_remap` (requires
`index_dtype = fp8`, which makes the logits fp32, and `candidates = false`). SM100 and Ascend never
select them. `candidates = true` keeps `topk+convert_kv_index`, because
`restore_candidate_indices_inplace` sits between the two.

### The kernels

- **`norm_rope_cast`** (`rope_cast.py`). One program owns one (token, head) row. It applies the
  optional per-head RMSNorm, then RoPE on `[offset, offset + rotary_dim)` against the partner column
  (re-read from L1), and rounds to bf16 where the unfused chain stores bf16. It then either stores
  bf16 or quantizes in the same registers. A 128-group never crosses a 512-wide head, so the per-head
  scales are exactly `per_token_cast`'s scales over the flattened `[heads × head_dim]` row, in the same
  TMA-aligned column-major FP32 layout. One warp per row once rows ≥ 256: 8 warps cost 2× at 32 tokens.
- **`topk_remap`** (`topk.py`). Exact radix select: 4 passes of 8-bit histograms over the
  order-preserving uint32 key, with an early exit once the threshold bucket must be taken whole. One
  selection pass then compacts in column order (`sorted_index=True`) and maps every id through
  `block_tables` in registers. Slots `[min(k, end), k)` are −1, as `convert_kv_index` leaves them.
  Rows wider than two segments are split over programs. Each program selects its segment's top k into
  a scratch list. The program that draws the last ticket from a per-row counter merges, then resets
  the counter. That is still one launch, and it stays CUDA-graph safe (tested over 3 replays). The
  segment is the power of two in [2048, 8192] that spreads the rows over the SMs and keeps the merge
  list ≤ 8192. At 131 072 columns × 1 row this cut 241 µs to 40 µs (Triton 3.6). Ties at the
  threshold take the lowest columns.
- **`rmsnorm_fp8_quant`** (`norm_quant.py`, not registered). It computes residual add → fp32 mean
  square → bf16 normalized value (as `norm_ref` rounds it) → FP8 cast in registers. It returns
  `norm`'s nested `((fp8, sf), bf16)` / `(…, residual)` shapes. Rows wider than 2048 that are not a
  power of two are split into unpadded 1024-column slices while rows × slices fit the SMs. Each slice
  re-reads the row's mean square from L2: 5120 × 1 with a residual went from 2.82 to 2.33 µs.

## Tolerances and observed error

The metric is the numerics suite's: max |kernel − reference| / max |reference|, plus the fraction of
FP8 bytes that differ.

| kernel | output | bound | why this bound | observed |
|---|---|---|---|---|
| `norm_rope_cast` | bf16 (Q side, norm alone) | 2 × 2⁻⁸ | one bf16 rounding plus fp32 order and FMA contraction in the rotation (`BF16_OUT`) | ≤ 2.8 × 10⁻³ (1 bf16 ulp on ≤ 15 of 2 M elements) |
| `norm_rope_cast` | FP8 + FP32 sf (output side) | ≤ 10⁻⁴ of bytes differ, dequant error ≤ 2⁻³ | a 1-ulp bf16 difference can flip one e4m3 step, which is ≤ 2⁻³ of the group amax | 0 to 1 byte in 2 M differ; scales bitwise |
| `topk_remap` | int32 slots | exact | distinct scores make the set unique; order is ascending | exact on all 7 shapes (incl. `end = 0`, `end < k`, 40 000 and 131 072 columns, k = 2048), the tie case and graph replay |
| `rmsnorm_fp8_quant` | FP8 + FP32 sf | as the FP8 row above; residual bitwise | same | bitwise: 0 bytes differ, scales and residual equal, on 4 widths × 3 token counts × both `round_sf` |

## Before / after per shape

`graph µs/call` is CUDA-graph replay of 20 back-to-back calls divided by 20. A decode step runs under
a graph, so this is the number that changes in production. `eager` is one call between CUDA events,
CPU launch included. A Triton launch from Python costs ~60–80 µs there, so eager numbers favour
whichever variant has fewer Python-level calls, and they are not the production number. `launches`
is counted by torch.profiler. Variants:

- `torch`: the chain as torch ops;
- `tilelang`: what DeepInfer runs today. Its ops are loaded under a pinned SM90 profile with
  `T.pdl_sync`/`T.pdl_trigger` no-op'd, because SM89 has no PDL. For `index_topk` the top-k half is
  the Triton top-k standing in for `deep_select.topk`, whose vendor submodule is empty;
- `unfused`: one Triton launch per op;
- `fused`: the kernel.

Reproduce: `.venv/bin/python bench/small/run_all.py --device cuda`. It re-executes under
`.venv-gpu` when the shared venv has no torch.


### norm_quant: residual + RMSNorm + FP8 per-token-group quant (group 128)

| case | variant | launches | graph µs/call | eager p50 µs | eager p95 µs | error | fused vs tilelang | fused vs unfused |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| q_a_norm h1280 t1 | torch | 21 | 29.13 | 222.21 | 236.54 | 0.00e+00 |  |  |
| q_a_norm h1280 t1 | tilelang | 1 | 2.33 | 71.42 | 77.02 | 3.57e-02 |  |  |
| q_a_norm h1280 t1 | unfused | 2 | 3.08 | 128.26 | 136.48 | 0.00e+00 |  |  |
| q_a_norm h1280 t1 | fused | 1 | 1.98 | 79.68 | 88.06 | 0.00e+00 | +0.36 µs (+15%), 0 fewer launches | +1.11 µs (+36%), 1 fewer launches |
| q_a_norm h1280 t8 | torch | 21 | 30.71 | 314.94 | 323.94 | 0.00e+00 |  |  |
| q_a_norm h1280 t8 | tilelang | 1 | 2.34 | 70.21 | 75.81 | 6.25e-02 |  |  |
| q_a_norm h1280 t8 | unfused | 2 | 3.06 | 126.98 | 134.05 | 0.00e+00 |  |  |
| q_a_norm h1280 t8 | fused | 1 | 1.94 | 78.85 | 85.06 | 0.00e+00 | +0.40 µs (+17%), 0 fewer launches | +1.12 µs (+37%), 1 fewer launches |
| q_a_norm h1280 t32 | torch | 21 | 32.25 | 297.73 | 304.99 | 0.00e+00 |  |  |
| q_a_norm h1280 t32 | tilelang | 1 | 2.38 | 70.78 | 78.11 | 5.56e-02 |  |  |
| q_a_norm h1280 t32 | unfused | 2 | 3.17 | 127.17 | 134.43 | 0.00e+00 |  |  |
| q_a_norm h1280 t32 | fused | 1 | 2.00 | 79.46 | 86.02 | 0.00e+00 | +0.37 µs (+16%), 0 fewer launches | +1.17 µs (+37%), 1 fewer launches |
| hc_pre h5120 t1 | torch | 21 | 29.50 | 308.93 | 323.55 | 0.00e+00 |  |  |
| hc_pre h5120 t1 | tilelang | 1 | 2.53 | 82.02 | 88.22 | 6.25e-02 |  |  |
| hc_pre h5120 t1 | unfused | 2 | 3.13 | 123.52 | 131.46 | 0.00e+00 |  |  |
| hc_pre h5120 t1 | fused | 1 | 2.35 | 83.52 | 88.45 | 0.00e+00 | +0.18 µs (+7%), 0 fewer launches | +0.78 µs (+25%), 1 fewer launches |
| hc_pre h5120 t8 | torch | 21 | 33.72 | 302.72 | 310.43 | 0.00e+00 |  |  |
| hc_pre h5120 t8 | tilelang | 1 | 2.54 | 80.93 | 86.82 | 5.00e-02 |  |  |
| hc_pre h5120 t8 | unfused | 2 | 3.28 | 124.38 | 131.84 | 0.00e+00 |  |  |
| hc_pre h5120 t8 | fused | 1 | 2.15 | 83.46 | 163.20 | 0.00e+00 | +0.39 µs (+15%), 0 fewer launches | +1.14 µs (+35%), 1 fewer launches |
| hc_pre h5120 t32 | torch | 21 | 39.14 | 301.02 | 307.78 | 0.00e+00 |  |  |
| hc_pre h5120 t32 | tilelang | 1 | 2.62 | 80.83 | 86.56 | 1.00e-01 |  |  |
| hc_pre h5120 t32 | unfused | 2 | 3.89 | 127.84 | 135.23 | 0.00e+00 |  |  |
| hc_pre h5120 t32 | fused | 1 | 2.79 | 88.10 | 96.48 | 0.00e+00 | -0.17 µs (-6%), 0 fewer launches | +1.10 µs (+28%), 1 fewer launches |
| residual h4096 t1 | torch | 22 | 30.55 | 310.69 | 318.18 | 0.00e+00 |  |  |
| residual h4096 t1 | tilelang | 1 | 2.22 | 82.02 | 88.06 | 5.00e-02 |  |  |
| residual h4096 t1 | unfused | 2 | 3.64 | 138.40 | 149.57 | 0.00e+00 |  |  |
| residual h4096 t1 | fused | 1 | 2.40 | 88.16 | 93.18 | 0.00e+00 | -0.18 µs (-8%), 0 fewer launches | +1.24 µs (+34%), 1 fewer launches |
| residual h4096 t8 | torch | 22 | 34.19 | 313.60 | 320.74 | 0.00e+00 |  |  |
| residual h4096 t8 | tilelang | 1 | 2.23 | 80.26 | 86.05 | 5.56e-02 |  |  |
| residual h4096 t8 | unfused | 2 | 3.62 | 137.06 | 145.82 | 0.00e+00 |  |  |
| residual h4096 t8 | fused | 1 | 2.39 | 85.73 | 91.46 | 0.00e+00 | -0.16 µs (-7%), 0 fewer launches | +1.23 µs (+34%), 1 fewer launches |
| residual h4096 t32 | torch | 22 | 38.50 | 312.90 | 319.46 | 0.00e+00 |  |  |
| residual h4096 t32 | tilelang | 1 | 2.35 | 80.06 | 85.73 | 5.00e-02 |  |  |
| residual h4096 t32 | unfused | 2 | 3.81 | 133.44 | 139.71 | 0.00e+00 |  |  |
| residual h4096 t32 | fused | 1 | 2.54 | 86.94 | 92.58 | 0.00e+00 | -0.19 µs (-8%), 0 fewer launches | +1.27 µs (+33%), 1 fewer launches |

### norm_rope_cast: q-norm + RoPE (q), inverse RoPE + FP8 cast (out)

| case | variant | launches | graph µs/call | eager p50 µs | eager p95 µs | error | fused vs tilelang | fused vs unfused |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| q t1 64x512 | torch | 22 | 34.14 | 332.83 | 341.09 | 0.00e+00 |  |  |
| q t1 64x512 | tilelang | 1 | 1.70 | 65.63 | 75.39 | 6.99e-03 |  |  |
| q t1 64x512 | unfused | 2 | 3.17 | 95.46 | 102.88 | 0.00e+00 |  |  |
| q t1 64x512 | fused | 1 | 1.92 | 57.15 | 65.22 | 0.00e+00 | -0.22 µs (-13%), 0 fewer launches | +1.24 µs (+39%), 1 fewer launches |
| out t1 64x512 | torch | 28 | 41.31 | 457.66 | 467.49 | 0.00e+00 |  |  |
| out t1 64x512 | tilelang | 2 | 3.27 | 101.41 | 115.58 | 0.00e+00 |  |  |
| out t1 64x512 | unfused | 2 | 3.11 | 117.12 | 125.54 | 0.00e+00 |  |  |
| out t1 64x512 | fused | 1 | 1.90 | 74.66 | 80.48 | 0.00e+00 | +1.37 µs (+42%), 1 fewer launches | +1.21 µs (+39%), 1 fewer launches |
| q t8 64x512 | torch | 22 | 37.01 | 341.63 | 368.03 | 0.00e+00 |  |  |
| q t8 64x512 | tilelang | 1 | 2.03 | 65.86 | 73.95 | 6.13e-03 |  |  |
| q t8 64x512 | unfused | 2 | 3.69 | 99.07 | 105.92 | 1.53e-03 |  |  |
| q t8 64x512 | fused | 1 | 2.10 | 57.57 | 61.82 | 1.53e-03 | -0.08 µs (-4%), 0 fewer launches | +1.59 µs (+43%), 1 fewer launches |
| out t8 64x512 | torch | 28 | 44.92 | 433.63 | 444.93 | 0.00e+00 |  |  |
| out t8 64x512 | tilelang | 2 | 3.45 | 101.76 | 107.55 | 0.00e+00 |  |  |
| out t8 64x512 | unfused | 2 | 3.72 | 119.07 | 127.90 | 0.00e+00 |  |  |
| out t8 64x512 | fused | 1 | 2.38 | 74.88 | 82.91 | 0.00e+00 | +1.07 µs (+31%), 1 fewer launches | +1.33 µs (+36%), 1 fewer launches |
| q t32 64x512 | torch | 22 | 52.39 | 350.40 | 362.82 | 0.00e+00 |  |  |
| q t32 64x512 | tilelang | 1 | 4.09 | 65.12 | 70.43 | 5.46e-03 |  |  |
| q t32 64x512 | unfused | 2 | 6.39 | 100.42 | 111.90 | 5.21e-09 |  |  |
| q t32 64x512 | fused | 1 | 3.50 | 56.74 | 62.11 | 5.21e-09 | +0.59 µs (+14%), 0 fewer launches | +2.90 µs (+45%), 1 fewer launches |
| out t32 64x512 | torch | 28 | 61.35 | 458.24 | 467.49 | 0.00e+00 |  |  |
| out t32 64x512 | tilelang | 2 | 4.64 | 101.50 | 107.58 | 0.00e+00 |  |  |
| out t32 64x512 | unfused | 2 | 6.12 | 118.11 | 125.06 | 0.00e+00 |  |  |
| out t32 64x512 | fused | 1 | 3.97 | 74.18 | 81.02 | 0.00e+00 | +0.67 µs (+15%), 1 fewer launches | +2.16 µs (+35%), 1 fewer launches |
| out t1 64x64 | torch | 28 | 39.89 | 431.94 | 441.92 | 0.00e+00 |  |  |
| out t1 64x64 | tilelang | 2 | 3.19 | 100.19 | 108.54 | 0.00e+00 |  |  |
| out t1 64x64 | unfused | 2 | 3.07 | 117.82 | 125.18 | 0.00e+00 |  |  |
| out t1 64x64 | fused | 1 | 1.86 | 73.02 | 78.37 | 0.00e+00 | +1.34 µs (+42%), 1 fewer launches | +1.22 µs (+40%), 1 fewer launches |
| out t32 64x64 | torch | 28 | 43.01 | 436.99 | 447.07 | 0.00e+00 |  |  |
| out t32 64x64 | tilelang | 2 | 3.38 | 101.38 | 107.74 | 0.00e+00 |  |  |
| out t32 64x64 | unfused | 2 | 5.40 | 117.25 | 130.66 | 0.00e+00 |  |  |
| out t32 64x64 | fused | 1 | 2.80 | 76.61 | 87.68 | 0.00e+00 | +0.57 µs (+17%), 1 fewer launches | +2.60 µs (+48%), 1 fewer launches |
| out t1 64x128 | torch | 28 | 40.80 | 436.03 | 443.04 | 0.00e+00 |  |  |
| out t1 64x128 | tilelang | 2 | 3.27 | 102.14 | 108.45 | 0.00e+00 |  |  |
| out t1 64x128 | unfused | 2 | 3.16 | 117.82 | 126.37 | 0.00e+00 |  |  |
| out t1 64x128 | fused | 1 | 1.90 | 73.44 | 79.52 | 0.00e+00 | +1.37 µs (+42%), 1 fewer launches | +1.26 µs (+40%), 1 fewer launches |
| out t32 64x128 | torch | 28 | 46.09 | 460.32 | 470.91 | 0.00e+00 |  |  |
| out t32 64x128 | tilelang | 2 | 3.56 | 102.56 | 109.18 | 0.00e+00 |  |  |
| out t32 64x128 | unfused | 2 | 5.27 | 117.38 | 123.97 | 0.00e+00 |  |  |
| out t32 64x128 | fused | 1 | 2.88 | 74.46 | 80.19 | 0.00e+00 | +0.68 µs (+19%), 1 fewer launches | +2.39 µs (+45%), 1 fewer launches |
| out t1 64x192 | torch | 28 | 41.00 | 436.83 | 445.34 | 0.00e+00 |  |  |
| out t1 64x192 | tilelang | 2 | 3.21 | 103.94 | 112.51 | 0.00e+00 |  |  |
| out t1 64x192 | unfused | 2 | 3.09 | 114.53 | 123.46 | 0.00e+00 |  |  |
| out t1 64x192 | fused | 1 | 1.86 | 73.34 | 80.03 | 0.00e+00 | +1.35 µs (+42%), 1 fewer launches | +1.23 µs (+40%), 1 fewer launches |
| out t32 64x192 | torch | 28 | 49.63 | 430.69 | 438.75 | 0.00e+00 |  |  |
| out t32 64x192 | tilelang | 2 | 3.75 | 104.61 | 116.45 | 0.00e+00 |  |  |
| out t32 64x192 | unfused | 2 | 5.22 | 120.00 | 132.42 | 0.00e+00 |  |  |
| out t32 64x192 | fused | 1 | 3.13 | 76.42 | 86.05 | 0.00e+00 | +0.62 µs (+16%), 1 fewer launches | +2.09 µs (+40%), 1 fewer launches |

### index_topk: indexer top-k + block-table remap (page 64)

| case | variant | launches | graph µs/call | eager p50 µs | eager p95 µs | error | fused vs tilelang | fused vs unfused |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| k128 w2048 b1 | torch | 24 | 45.37 | 347.55 | 357.50 | 0.00e+00 |  |  |
| k128 w2048 b1 | tilelang | 2 | 6.06 | 93.66 | 101.82 | 0.00e+00 |  |  |
| k128 w2048 b1 | unfused | 2 | 6.00 | 94.37 | 100.90 | 0.00e+00 |  |  |
| k128 w2048 b1 | fused | 1 | 4.99 | 66.18 | 72.26 | 0.00e+00 | +1.08 µs (+18%), 1 fewer launches | +1.01 µs (+17%), 1 fewer launches |
| k128 w2048 b8 | torch | 24 | 51.63 | 345.06 | 353.18 | 0.00e+00 |  |  |
| k128 w2048 b8 | tilelang | 2 | 6.08 | 93.60 | 100.16 | 0.00e+00 |  |  |
| k128 w2048 b8 | unfused | 2 | 6.00 | 94.37 | 100.00 | 0.00e+00 |  |  |
| k128 w2048 b8 | fused | 1 | 5.01 | 66.11 | 71.68 | 0.00e+00 | +1.07 µs (+18%), 1 fewer launches | +0.99 µs (+16%), 1 fewer launches |
| k128 w2048 b32 | torch | 24 | 53.44 | 340.13 | 349.22 | 0.00e+00 |  |  |
| k128 w2048 b32 | tilelang | 2 | 6.13 | 93.50 | 100.22 | 0.00e+00 |  |  |
| k128 w2048 b32 | unfused | 2 | 6.03 | 93.92 | 100.26 | 0.00e+00 |  |  |
| k128 w2048 b32 | fused | 1 | 5.06 | 66.05 | 71.52 | 0.00e+00 | +1.07 µs (+17%), 1 fewer launches | +0.97 µs (+16%), 1 fewer launches |
| k128 w8192 b1 | torch | 24 | 64.07 | 360.29 | 370.94 | 0.00e+00 |  |  |
| k128 w8192 b1 | tilelang | 2 | 8.92 | 106.34 | 112.58 | 0.00e+00 |  |  |
| k128 w8192 b1 | unfused | 2 | 8.85 | 106.82 | 116.32 | 0.00e+00 |  |  |
| k128 w8192 b1 | fused | 1 | 7.65 | 78.02 | 83.68 | 0.00e+00 | +1.27 µs (+14%), 1 fewer launches | +1.20 µs (+14%), 1 fewer launches |
| k128 w8192 b8 | torch | 24 | 71.98 | 344.61 | 367.10 | 0.00e+00 |  |  |
| k128 w8192 b8 | tilelang | 2 | 9.01 | 107.33 | 121.57 | 0.00e+00 |  |  |
| k128 w8192 b8 | unfused | 2 | 8.91 | 108.64 | 114.66 | 0.00e+00 |  |  |
| k128 w8192 b8 | fused | 1 | 7.72 | 80.67 | 91.84 | 0.00e+00 | +1.29 µs (+14%), 1 fewer launches | +1.19 µs (+13%), 1 fewer launches |
| k128 w8192 b32 | torch | 24 | 75.83 | 353.92 | 365.06 | 0.00e+00 |  |  |
| k128 w8192 b32 | tilelang | 2 | 12.37 | 96.80 | 105.57 | 0.00e+00 |  |  |
| k128 w8192 b32 | unfused | 2 | 12.31 | 95.97 | 107.71 | 0.00e+00 |  |  |
| k128 w8192 b32 | fused | 1 | 11.84 | 68.38 | 76.48 | 0.00e+00 | +0.53 µs (+4%), 1 fewer launches | +0.47 µs (+4%), 1 fewer launches |
| k128 w32768 b1 | torch | 44 | 59.72 | 457.50 | 472.32 | 0.00e+00 |  |  |
| k128 w32768 b1 | tilelang | 2 | 11.01 | 110.75 | 124.10 | 0.00e+00 |  |  |
| k128 w32768 b1 | unfused | 2 | 10.94 | 108.83 | 120.99 | 0.00e+00 |  |  |
| k128 w32768 b1 | fused | 1 | 9.79 | 78.85 | 89.31 | 0.00e+00 | +1.22 µs (+11%), 1 fewer launches | +1.15 µs (+11%), 1 fewer launches |
| k128 w32768 b8 | torch | 44 | 69.60 | 452.13 | 467.84 | 0.00e+00 |  |  |
| k128 w32768 b8 | tilelang | 2 | 12.68 | 105.31 | 111.81 | 0.00e+00 |  |  |
| k128 w32768 b8 | unfused | 2 | 12.61 | 107.26 | 118.50 | 0.00e+00 |  |  |
| k128 w32768 b8 | fused | 1 | 11.40 | 77.63 | 83.87 | 0.00e+00 | +1.28 µs (+10%), 1 fewer launches | +1.21 µs (+10%), 1 fewer launches |
| k128 w32768 b32 | torch | 44 | 93.60 | 453.86 | 469.06 | 0.00e+00 |  |  |
| k128 w32768 b32 | tilelang | 2 | 23.36 | 110.46 | 122.53 | 0.00e+00 |  |  |
| k128 w32768 b32 | unfused | 2 | 23.25 | 111.30 | 123.97 | 0.00e+00 |  |  |
| k128 w32768 b32 | fused | 1 | 22.06 | 86.82 | 95.01 | 0.00e+00 | +1.29 µs (+6%), 1 fewer launches | +1.19 µs (+5%), 1 fewer launches |
| k512 w2048 b1 | torch | 24 | 62.41 | 336.45 | 348.54 | 0.00e+00 |  |  |
| k512 w2048 b1 | tilelang | 2 | 5.77 | 92.83 | 100.13 | 0.00e+00 |  |  |
| k512 w2048 b1 | unfused | 2 | 5.79 | 95.04 | 101.70 | 0.00e+00 |  |  |
| k512 w2048 b1 | fused | 1 | 4.74 | 64.74 | 69.57 | 0.00e+00 | +1.02 µs (+18%), 1 fewer launches | +1.05 µs (+18%), 1 fewer launches |
| k512 w2048 b8 | torch | 24 | 65.38 | 336.61 | 355.65 | 0.00e+00 |  |  |
| k512 w2048 b8 | tilelang | 2 | 5.77 | 92.96 | 98.88 | 0.00e+00 |  |  |
| k512 w2048 b8 | unfused | 2 | 5.80 | 95.01 | 101.95 | 0.00e+00 |  |  |
| k512 w2048 b8 | fused | 1 | 4.77 | 65.66 | 71.71 | 0.00e+00 | +1.00 µs (+17%), 1 fewer launches | +1.03 µs (+18%), 1 fewer launches |
| k512 w2048 b32 | torch | 24 | 66.99 | 333.25 | 341.98 | 0.00e+00 |  |  |
| k512 w2048 b32 | tilelang | 2 | 5.86 | 93.60 | 99.94 | 0.00e+00 |  |  |
| k512 w2048 b32 | unfused | 2 | 5.89 | 94.27 | 100.77 | 0.00e+00 |  |  |
| k512 w2048 b32 | fused | 1 | 4.81 | 68.80 | 76.29 | 0.00e+00 | +1.05 µs (+18%), 1 fewer launches | +1.08 µs (+18%), 1 fewer launches |
| k512 w8192 b1 | torch | 24 | 78.17 | 348.13 | 360.10 | 0.00e+00 |  |  |
| k512 w8192 b1 | tilelang | 2 | 10.29 | 106.94 | 113.57 | 0.00e+00 |  |  |
| k512 w8192 b1 | unfused | 2 | 10.32 | 107.65 | 114.59 | 0.00e+00 |  |  |
| k512 w8192 b1 | fused | 1 | 9.21 | 82.11 | 88.99 | 0.00e+00 | +1.08 µs (+11%), 1 fewer launches | +1.11 µs (+11%), 1 fewer launches |
| k512 w8192 b8 | torch | 24 | 84.17 | 336.19 | 347.84 | 0.00e+00 |  |  |
| k512 w8192 b8 | tilelang | 2 | 10.35 | 106.08 | 113.47 | 0.00e+00 |  |  |
| k512 w8192 b8 | unfused | 2 | 10.39 | 106.59 | 114.02 | 0.00e+00 |  |  |
| k512 w8192 b8 | fused | 1 | 9.29 | 78.21 | 83.58 | 0.00e+00 | +1.07 µs (+10%), 1 fewer launches | +1.11 µs (+11%), 1 fewer launches |
| k512 w8192 b32 | torch | 24 | 88.75 | 346.11 | 355.17 | 0.00e+00 |  |  |
| k512 w8192 b32 | tilelang | 2 | 11.12 | 92.19 | 99.07 | 0.00e+00 |  |  |
| k512 w8192 b32 | unfused | 2 | 11.14 | 93.63 | 99.71 | 0.00e+00 |  |  |
| k512 w8192 b32 | fused | 1 | 10.65 | 65.28 | 70.30 | 0.00e+00 | +0.47 µs (+4%), 1 fewer launches | +0.49 µs (+4%), 1 fewer launches |
| k512 w32768 b1 | torch | 44 | 74.92 | 440.80 | 459.42 | 0.00e+00 |  |  |
| k512 w32768 b1 | tilelang | 2 | 16.62 | 106.11 | 113.02 | 0.00e+00 |  |  |
| k512 w32768 b1 | unfused | 2 | 16.65 | 107.04 | 114.56 | 0.00e+00 |  |  |
| k512 w32768 b1 | fused | 1 | 15.84 | 78.14 | 83.49 | 0.00e+00 | +0.79 µs (+5%), 1 fewer launches | +0.81 µs (+5%), 1 fewer launches |
| k512 w32768 b8 | torch | 44 | 84.32 | 436.35 | 448.45 | 0.00e+00 |  |  |
| k512 w32768 b8 | tilelang | 2 | 15.54 | 106.69 | 115.81 | 0.00e+00 |  |  |
| k512 w32768 b8 | unfused | 2 | 15.67 | 106.34 | 112.26 | 0.00e+00 |  |  |
| k512 w32768 b8 | fused | 1 | 14.73 | 78.85 | 84.61 | 0.00e+00 | +0.81 µs (+5%), 1 fewer launches | +0.94 µs (+6%), 1 fewer launches |
| k512 w32768 b32 | torch | 44 | 110.46 | 445.82 | 456.10 | 0.00e+00 |  |  |
| k512 w32768 b32 | tilelang | 2 | 25.36 | 112.96 | 121.50 | 0.00e+00 |  |  |
| k512 w32768 b32 | unfused | 2 | 25.38 | 108.00 | 114.78 | 0.00e+00 |  |  |
| k512 w32768 b32 | fused | 1 | 24.16 | 87.23 | 92.29 | 0.00e+00 | +1.20 µs (+5%), 1 fewer launches | +1.22 µs (+5%), 1 fewer launches |
| k512 w131072 b1 | torch | 44 | 79.48 | 443.01 | 452.99 | 0.00e+00 |  |  |
| k512 w131072 b1 | tilelang | 2 | 20.48 | 107.23 | 114.46 | 0.00e+00 |  |  |
| k512 w131072 b1 | unfused | 2 | 20.49 | 108.42 | 114.66 | 0.00e+00 |  |  |
| k512 w131072 b1 | fused | 1 | 19.40 | 82.02 | 86.69 | 0.00e+00 | +1.08 µs (+5%), 1 fewer launches | +1.10 µs (+5%), 1 fewer launches |
| k512 w131072 b8 | torch | 44 | 104.99 | 445.73 | 456.10 | 0.00e+00 |  |  |
| k512 w131072 b8 | tilelang | 2 | 30.43 | 107.39 | 114.05 | 0.00e+00 |  |  |
| k512 w131072 b8 | unfused | 2 | 30.48 | 109.25 | 115.87 | 0.00e+00 |  |  |
| k512 w131072 b8 | fused | 1 | 29.39 | 92.58 | 96.99 | 0.00e+00 | +1.04 µs (+3%), 1 fewer launches | +1.08 µs (+4%), 1 fewer launches |
| k512 w131072 b32 | torch | 44 | 193.58 | 440.70 | 449.50 | 0.00e+00 |  |  |
| k512 w131072 b32 | tilelang | 2 | 77.02 | 142.78 | 148.83 | 0.00e+00 |  |  |
| k512 w131072 b32 | unfused | 2 | 77.44 | 140.00 | 145.34 | 0.00e+00 |  |  |
| k512 w131072 b32 | fused | 1 | 76.47 | 139.71 | 144.74 | 0.00e+00 | +0.55 µs (+1%), 1 fewer launches | +0.97 µs (+1%), 1 fewer launches |

## H200 expectation, and why

Neither registered fusion moves meaningful bytes. (b) saves the rotary kernel's write and the cast's
re-read of the 64 RoPE columns: T × 64 heads × 64 × 2 B × 2 = 16 KB per token, about 3 ns at 4.8 TB/s.
(c) saves the int32 id round trip: k × 4 B × 2 = 4 KB per row. Both savings are the **launch
removed**. On SM89 that is the 1.0–1.4 µs graph-node gap measured at 1 token, shrinking where the
fused kernel does more work per program (0.5–0.7 µs at 32 tokens).

On H200 the gap is not the whole story. DeepInfer turns PDL on for tile-kernels and DeepGEMM on GPUs
(`deepinfer/worker/runtime_config.py:65-66`), and its TileLang ops issue `pdl_sync`/`pdl_trigger`.
With PDL, the second kernel of an unfused pair launches while the first drains, so part of the gap is
already hidden. The Triton kernels issue no PDL, so the next PDL kernel (`fp8_einsum` after
`rope_cast`) cannot start early behind them. Hence the ranges:

- upper end (≈ SM89's 1.4 µs per call): PDL hides little of a ~1 µs node gap at these sizes;
- lower end (≈ 0.3 µs): PDL hides the launch latency and only the dependency wait plus ramp remains,
  minus the overlap lost on the far side.

The re-check is `.venv/bin/python bench/small/run_all.py --device cuda` on the H200 node. There,
`PlatformGPU` needs no pinning and TileLang's PDL is live: delete the `T.pdl_*` no-op in
`_runner.deepinfer_ops` for that run. Adding Triton's `gdc_wait` / `gdc_launch_dependents` to the two
kernels, so they join the PDL chain, can only be tested on SM90; I did not write code I could not run.

For (c) there is one more unknown. The SM90 top-k half is `deep_select.topk` (`TODO(research)` in
`docs/kernels.md`), which I could not run: `vendor/DeepSelect` is empty. The fused saving holds only if
the Triton radix select is no slower than `deep_select`'s. On SM89 the fused kernel beats the torch
chain (`torch.topk` + sort + gather) at every shape. The margin narrows at the widest one:
131 072 columns × 32 rows is 76 µs against 194 µs.

## Findings

1. **Triton lowers fp32 → `float8e4nv` on SM89 through bf16 (Triton 3.6 and 3.8).** That
   double-rounds: −6.2533 → −6.25 → tie → −6.0, where torch gives −6.5. A detour through fp16 fails
   the same way: 50.0126 → 50.0 → tie → 48 instead of 52. The `round_sf=True` path hides it, because
   a bf16 value times a power of two is still bf16. With `round_sf=False`, up to 0.3 % of bytes were off
   by one e4m3 step. `_fp8.e4m3_rne` rounds onto the e4m3 grid in fp32 (power-of-two spacing, so scale,
   `rint`, unscale are exact) before the downcast. After that the kernels are bitwise against torch.
2. **DeepInfer's TileLang `norm` FP8 output is not the cast of its own bf16-rounded value as the
   unfused chain computes it.** Against norm → bf16 → `per_token_cast`, its dequantized output is off
   by up to 0.10 of max (one e4m3 step) on some elements. It quantizes before rounding to bf16 the
   way `norm_ref` does. Both are legitimate, but they are different numbers.
3. **DeepInfer's TileLang `norm` does not compile on SM89.** It issues PDL unconditionally
   (`tilelang_ops/cuda/norm.py:229,266,305`): `PDL is not supported`. The bench no-ops PDL to
   measure it.
4. **`num_warps` dominated two kernels.** 8 warps on a 512-wide row made `norm_rope_cast` 2× slower at
   32 tokens than 1 warp. That alone turned a loss against TileLang (6.95 vs 4.08 µs) into a win.
   Looping over tiles inside one program made `rmsnorm_fp8_quant` 40 % slower: one SM per row is
   latency-bound. Splitting the row across programs is what helped.
5. **Installing tile-kernels 2.1.0 from the Tsinghua index replaced torch 2.10.0+cu128 with
   2.14.1+cu130 and Triton 3.6.0 with 3.8.0.** The final numbers are under the new versions; the JSON
   records them. Triton 3.8 made the top-k core ~2× faster than 3.6 at long widths.

## Environment (the commands that worked)

```sh
ln -s ~/projects/superinfer/.venv .venv                       # shared CPU venv, for scripts/gate.sh
uv venv .venv-gpu --python 3.12
uv pip install --python .venv-gpu/bin/python --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/ torch==2.10.0+cu128
uv pip install --python .venv-gpu/bin/python pytest numpy -r requirements-server.txt      # pypi.tuna.tsinghua.edu.cn
uv pip install --python .venv-gpu/bin/python tilelang==0.1.15 tile-kernels==2.1.0          # tsinghua; upgrades torch to 2.14.1+cu130, triton to 3.8.0
```

Mixing the SJTU index with `--extra-index-url` Tsinghua in one call fails: uv takes only the first
index that has `torch`. tile-kernels' source (`tile_kernels/torch/cast.py`, the cast semantics the
references follow) was read from the Tsinghua wheel.

## Acceptance

```
$ scripts/gate.sh                                   → exit 1: 19 failed, 1013 passed, 167 skipped
$ .venv/bin/pytest -q tests/server/kernels          → exit 0: 70 passed, 57 skipped
$ .venv/bin/python bench/small/run_all.py --device cuda → exit 0 (re-runs under .venv-gpu; 3 tables, 3 JSON files)
```

The gate's 19 failures are **pre-existing**. A clean checkout of `1d2c16b` (`git worktree add
/tmp/optfuse-base HEAD`) fails the same 19 tests in `tests/server/lab`, and the sorted failure lists
diff empty. 14 come from `m-spec.sweep.draft_lengths: unknown key`: the SPEC merge's `m-spec.yaml`
against `lab/config.py`. The rest are the same config failing at load. That is outside this brief, so
I left it. This branch adds no failure. Under `.venv-gpu`, `tests/server/kernels` is 120 passed,
7 skipped, and `test_fused_small.py` alone is 45 passed.

Tests: `tests/server/kernels` had 67 passed + 15 skipped before (shared venv); it has 70 + 57 now,
the 45 new cases of `test_fused_small.py`. Expectations updated because three things changed: the
roles exist (dry-run role count 8 → 10, probe-gate pass count 9 → 11 and 7 → 9, SM100 fact-free
role names); lab configs must declare `index_topk`'s `candidates` fact; and the m2 lab record now
counts the two new roles as fallback hits when the capability is absent (3 → 5).

## Files changed

| file | lines | what |
|---|---:|---|
| `superinfer/kernels/fused/topk.py` | +239 | top-k + remap kernel, split rows, remap-only baseline |
| `superinfer/kernels/fused/rope_cast.py` | +160 | norm + RoPE + FP8 cast kernel |
| `superinfer/kernels/fused/norm_quant.py` | +173 | residual + RMSNorm + FP8 cast kernel (measured, not registered) |
| `superinfer/kernels/fused/reference.py` | +129 | torch chains |
| `superinfer/kernels/fused/_fp8.py` | +30 | exact fp32 → e4m3 RNE |
| `superinfer/kernels/fused/__init__.py` | +22 | exports the two registered kernels |
| `tests/server/kernels/test_fused_small.py` | +212 | table, detection, device tests |
| `bench/small/*.py` | +556 | runner, run_all, three benches |
| `deepinfer/kernels.toml` | +31 | capability, roles `rope_cast`, `index_topk` |
| `deepinfer/platform.py` | +1 | `triton_fused_small` detection |
| `deepinfer/model_executor/models/v4_modules/attn.py` | +19 −2 | `_wv_and_o_proj` dispatch |
| `deepinfer/model_executor/models/v4_modules/index_attn.py` | +5 | `_topk_decode` dispatch |
| `docs/kernels-ranking.md`, `docs/reports/kernels-ranking.md` | +6 −4 | two ranking rows, counts |
| `lab/configs/*.yaml` (6) | +6 | `index_topk: {candidates: false}` |
| `tests/server/{test_dry_run,test_probe_gate}.py`, `ortho/test_axes.py`, `lab/test_run.py` | +5 −5 | role-count expectations |
| `docs/reports/artifacts/opt-fuse/*.json` | new | the bench rows |

## Frozen seams, `vendor/`, change requests

No signature, struct field, route or `docs/internal-api.md` seam changed. `vendor/` is untouched.
`docs/CHANGE-REQUESTS.md`: no entry.

On `deepinfer/`: decision D-2 in `docs/brief-common.md` says `deepinfer/` is not edited. This brief
requires registration in `deepinfer/kernels.toml`, and a role only takes effect where its call site
reads it. So I followed the precedent of the IDXC worktree (`8d3a481`: a lazy
`superinfer.kernels.*` import behind the role's selection, one `_BUILD_CAPABILITIES` line) and added
no new files there. The call-site edits fall back to the original code when the role selects the
unfused option. They are not executed on this box, because the DeepInfer attention and indexer
modules import DeepGEMM and FlashMLA, which are not installed here. What is tested is the kernels
behind them, against the same references, and the table selection.

## Waiting on

- An H200 run of `bench/small/run_all.py` to replace the projected ranges, with TileLang's PDL live,
  and to decide whether Triton PDL hooks are worth adding.
- `deep_select.topk` on SM90 (`docs/kernels.md` `TODO(research)`; the vendor submodule is empty here)
  for the (c) comparison.
- D-3, D-6, D-12, D-15, D-16 did not block anything here.
