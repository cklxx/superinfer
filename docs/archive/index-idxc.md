# IDXC: a Triton candidate MQA logits kernel for the SM90 `candidate_index` role

Brief: `docs/brief-idxc.md`. Branch `idx-cand`, cut from `c779e84`.

**Verdict.** On SM90, `candidate_index` now resolves to `triton_candidate_mqa_logits` when the process
can import Triton (new build capability `triton_indexer`). Otherwise it falls back to
`torch_candidate_mqa_logits`, which stays the last option. The kernel matches the fp32 reference to
≤ 3.6e-7 scaled max error (tolerance 1e-5) on four shapes. On the local RTX 4070 Ti SUPER (SM89) it runs
19–45x faster than the torch fallback on real-model shapes (graph vs graph). It has not run on SM90.

## 0. Which path, and why: our own kernel

The owner's correction asked, in order: wire DeepGEMM SM90, else port vLLM's Triton, else write our own.
I checked each one before keeping the kernel.

1. **DeepGEMM `1fc9c66` (our pin).** `csrc/apis/attention.hpp` does ship SM90 indexer kernels, but only the
   dense ones. They are exposed as `fp8_fp4_mqa_logits` (`:124-128`, `sm90_fp8_mqa_logits`) and
   `fp8_fp4_paged_mqa_logits` (`:272-275`, `sm90_fp8_paged_mqa_logits`). There is no Python
   `fp8_mqa_logits` / `fp8_paged_mqa_logits` at the pin: `deep_gemm/__init__.py:71-78` lists only the
   `fp8_fp4_*` names. Both are already wired, as `index` (`fp8_fp4_mqa_logits(non-MX)`) and as
   `decode_index` with `candidates=false, page_size=64`. The candidate entry points
   `get_sparse_mqa_logits_metadata` (`:313`) and `get_paged_sparse_mqa_logits_metadata` (`:344`) assert
   `arch_major == 10`, and so does `fp8_fp4_sparse_mqa_logits` (`:380`). So the pin has no SM90 kernel
   that scores only candidate columns.
   The one wiring left would be a composition: dense `sm90_fp8_mqa_logits` over `[ks, ke)`, then a gather
   of the candidate columns. I rejected it. It scores every key in the window: at V4.1's 2048×8 = 16384
   candidate columns against long compressed contexts, that is the full dense cost the candidate scheme
   exists to avoid. It also cannot run on SM89, so this box could not validate it.
2. **vLLM `vllm/model_executor/kernels/attention/dsa/sparse_mqa_logits.py`** (main, fetched 2026-10-25).
   Its Triton kernels are glue only. `_expand_candidates_kernel` turns candidate blocks into DeepGEMM
   sparse indices; `_sparse_topk_remap_kernel` maps top-k columns back to positions. Scoring is
   `fp8_fp4_(paged_)sparse_mqa_logits`; the module docstring says "DeepGEMM >= 2.8, SM100 only" and
   "Only the MXFP4 indexer cache is supported". There is no FP8/SM90 scorer to port.
3. **sglang `python/sglang/srt/layers/attention/dsv4/v41_indexer/`** (`1335d37`). `make_candidate_indexer`
   (`__init__.py`) sends every non-SM100 device to `DenseBlocksBackend`, whose prefill scores on torch.
   On SM90, `scoring.decode_scores` runs its own dense paged logits kernel plus a candidate mask. There is
   no SM90 candidate prefill scorer to port.

So the third option applies: an in-tree Triton kernel.

## 1. Signature filled

The role's existing interface (`deepinfer/model_executor/models/v4_modules/index_attn.py:66`), unchanged:

```python
triton_candidate_mqa_logits(q, kv, weights, blocks, block_size, starts, ends, *, block_table=None, fp8_mma=False)
```

- `q`: `[T, H, 128]`, FP8 E4M3 (what `MQA` passes on SM90; per-head scales are already folded into
  `weights` by `non_mx_index_query`) or BF16.
- `kv`: `(FP8 keys [N, 128], fp32 scales [N])`, or with `block_table` the paged
  `(views.quantized_data [P, page, 128], views.sf_data [P, page, 1])`.
- `weights`: `[T, H]` fp32. Any row stride is accepted, including the `_align_mqa_weights` padding.
- `blocks`: `[T, C]` sequence-local candidate block ids, `-1` padded.
- `starts` / `ends`: the prefill `ks` / `ke`, which can be unaligned.

The output matches the fallback: fp32 `[T, C * block_size]`, a view of a buffer padded to a 256-column
row stride. Column `c * B + j` is token `t = blocks[q, c] * B + j`, valid iff `0 <= t < ends - starts`.
The key is row `starts + t`, or page `block_table[q, t // page]` row `t % page` when paged. Every invalid
column is `-inf`, including padding. Causal and sink handling live in `ks`/`ke` and the candidate ids the
caller passes; the kernel adds none of its own. Top-k stays with the caller (`deep_select.topk`, then
`restore_candidate_indices_inplace`), unchanged.

`fp8_mma` is an extra keyword-only argument with a default. The engine never passes it; it is the
speed/precision switch measured in §4.

Wiring:
- `deepinfer/kernels.toml`: capability `triton_indexer`, and option `triton_candidate_mqa_logits`
  (`platforms=["sm90"]`, `requires=["triton_indexer"]`) placed before `torch_candidate_mqa_logits`.
- `deepinfer/platform.py`: `_BUILD_CAPABILITIES["triton_indexer"]`. It is detected when the platform has
  `cuda_runtime` and `superinfer.kernels.indexer.triton_mqa` exports the kernel, which it does only when
  Triton imports.
- `index_attn.py` `_compute_prefill_p_sum`: the `candidate_index` branch calls whichever of the two the
  profile selects, with the same arguments.
- `decode_index` is not touched; it is IDXD's role. The kernel already handles `block_table`, and the
  long-context case in §3 tests that path.

## 2. Kernel structure

There is one launch, `grid = (T, ceil(padded / (64 * TILES)))`. Each program owns one query row and
`TILES ∈ {1,2,4,8}` consecutive 64-column tiles. The host picks the largest `TILES` that still leaves at
least 4 waves of programs on the device's SMs.

The program loads the query's `[H, 128]` tile once, upcasts FP8 to FP16 (exact), and keeps it transposed
as the dot's B operand, along with the head weights and `ks`/`ke`. Per tile it:
1. loads the 64 candidate block ids covering its columns and forms the sequence-local tokens and the
   validity mask;
2. resolves physical rows, through the block table when paged;
3. gathers the 64 FP8 key rows (128 contiguous bytes each, contiguous across a candidate block) and their
   fp32 scales;
4. runs one `[64, 128] × [128, H]` `tl.dot` into fp32;
5. scales by the key scale, applies ReLU, takes the head-weighted sum, and stores 64 fp32 logits (`-inf`
   where invalid).

Config was swept on SM89 over 32/64/128-wide tiles × 2/4/8 warps. 64 columns × 4 warps was the best
overall. Swapping the dot operands (K as A, Q^T as B) gained 5–8% on the prefill shapes.

LOC: `superinfer/kernels/indexer/triton_mqa.py` is 152 lines, of which 44 are the `@triton.jit` kernel.
`reference.py` 38, `__init__.py` 8, test 113, bench 109. Wiring is +16 −2 across `kernels.toml`,
`platform.py`, `index_attn.py` and one test line.

## 3. Correctness

Test: `tests/server/kernels/test_indexer_triton.py`. It compares against an independent fp32 torch
reference, `superinfer/kernels/indexer/reference.py`, which dequantizes Q and K and loops over rows.
Metric: max |kernel − reference| / max |reference| over valid columns, plus exact equality of the `-inf`
mask.

**Tolerance 1e-5**, the same as the numerics suite's bound for `torch_candidate_mqa_logits`. FP8 → FP16
is exact, and FP16 products are exact in the MMA's fp32 accumulator, so only summation order (and
scaling after the dot instead of before it) differs.

| case | T × H × cols | layout | Q | observed |
|---|---|---|---|---:|
| small | 3 × 16 × 16 | gathered, unaligned `ks` | FP8 | 3.52e-7 |
| model-heads | 64 × 32 × 2048 (256 blocks of 8) | gathered, unaligned `ks` | FP8 | 2.07e-7 |
| model-heads-64-bf16q | 16 × 64 × 1024 | gathered | BF16 | 1.55e-7 |
| long-context-paged | 4 × 32 × 16384 (2048 blocks of 8; 256-page × 64 table) | paged | FP8 | 2.97e-7 |

Every case has `-1` padded candidates and rows whose last block runs past `ke`.

A finding from the first version: with the FP8 × FP8 MMA (`fp8_mma=True`), the scaled error is
**1.9e-4 to 2.5e-4 on SM89**. The same inputs through the FP16 dot give 2e-7, so the gap is the FP8 MMA's
reduced-precision accumulation, the same effect DeepGEMM's FP8 WGMMA has on Hopper. That is why exact
FP16 is the default and FP8 MMA is opt-in.

## 4. Microbench (RTX 4070 Ti SUPER, SM89, 16 GB, 672 GB/s DRAM, 48 MB L2)

Command: `.venv-gpu/bin/python bench/indexer_idxc.py --reps 100`. Run with 10 warmup + 100 reps
(torch: 2 warmup + 20 reps), torch 2.10.0+cu128, Triton 3.6.0, driver 615.71.09.

How to read the columns:
- **graph**: CUDA-event time around a CUDA-graph replay of one call, i.e. device time.
- **eager**: one normal Python call.
- **GB/s**: logical KV traffic, valid columns × 132 B (128 FP8 + 4 scale bytes) divided by the graph p50.
  When queries share keys this counts L2 hits, so it can exceed DRAM peak.
- **torch**: the engine's `torch_candidate_mqa_logits`, loaded from `index_attn.py`.

| shape | Q x H x cols | triton graph p50 us | p95 us | GB/s | triton eager p50 us | fp8-mma graph p50 us | torch eager p50 us | p95 us | speedup eager | torch graph p50 us | speedup graph |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 3x16x16 | 12.3 | 14.3 | 0 | 71.7 | 12.3 | 336.8 | 352.3 | 4.7x | 32.8 | 2.7x |
| decode-1q | 1x32x16384 | 12.3 | 14.3 | 176 | 68.6 | 12.3 | 344.1 | 357.4 | 5.0x | 71.7 | 5.8x |
| prefill-chunk | 256x32x16384 | 458.8 | 459.8 | 1198 | 502.8 | 294.9 | 21517.2 | 21724.2 | 42.8x | 20894.7 | 45.5x |
| prefill-64h | 128x64x16384 | 419.8 | 420.9 | 654 | 463.9 | 229.6 | 13021.2 | 13382.7 | 28.1x | 12633.0 | 30.1x |
| short-cands | 2048x32x512 | 114.7 | 115.7 | 925 | 157.7 | 75.8 | 76773.2 | 79890.4 | 486.8x | 13016.1 | 113.5x |
| paged-long | 32x32x16384 | 126.0 | 128.0 | 547 | 166.9 | 122.9 | 3191.6 | 3201.9 | 19.1x | 2927.6 | 23.2x |

Shapes use V4.1's real indexer geometry (32 index heads, dim 128, `candidate_topk_blocks=2048`,
`candidate_block_size=8`). `prefill-64h` is the 64-head SM90 variant. `paged-long` gives every query its
own 256-page table out of a 67 MB pool, larger than L2, so its 547 GB/s (81% of DRAM peak) is the honest
bandwidth number. `prefill-chunk` and `short-cands` overlap their key windows, so L2 serves repeats.

Other numbers measured:
- The four extra graph-timed probes below, also run to look for a torch win. Format is
  (T, H, C, block, page): triton vs torch µs.
  - (1, 64, 2048, 64, –): 35.8 vs 790.5
  - (8, 16, 64, 64, –): 12.2 vs 150.4
  - (2, 32, 8192, 8, 64): 25.6 vs 746.5
  - (1, 16, 16, 64, 64): 11.3 vs 50.2
- On `decode-1q` the profiler shows 4.4 µs of kernel time against 51 µs of host time per eager call.

**Where Triton loses.** Against the torch fallback, nowhere: none of the 10 shapes measured, eager or
graph. The shape where it does lose is **`prefill-64h`**, against its own FP8-MMA variant: 419.8 vs
229.6 µs (1.83x). That variant is the closest local stand-in for what an FP8-WGMMA kernel like DeepGEMM's
does. The exact FP16 dot pays for full-precision accumulation with twice the operand bytes per MMA. A
second, smaller loss: eager calls on tiny shapes sit at a ~70 µs floor that is all Python/Triton launch
overhead. That stops mattering under CUDA graphs, but prefill is not graph-captured today.

## 5. SM90 caveat

Nothing here has run on SM90; no H200 was available. The kernel uses only portable Triton (`tl.dot`,
masked pointer loads, no TMA or arch-specific intrinsics), so it should compile for `sm_90a`, where
Triton lowers the dot to WGMMA. Still unmeasured on H200:
1. the correctness test (`.venv-gpu/bin/python -m pytest tests/server/kernels/test_indexer_triton.py`);
2. the bench and a re-sweep of `BLOCK_T` and warps, because H200's 4.8 TB/s moves the compute/bandwidth
   balance;
3. an end-to-end prefill through `MQA._compute_prefill_p_sum` with the capability detected. On this box
   the dispatch branch is exercised only by resolution tests, because `index_attn.py` imports `deep_gemm`.

`PlatformGPU()` declares the capability automatically on any CUDA node where Triton imports. It is a
build capability, not a static platform fact, so `platform_facts("sm90")` and the probe/ranking tables
still report `torch_candidate_mqa_logits`.

## 6. What could make this slower than DeepGEMM on H200

The exact FP16 dot. DeepGEMM's SM90 kernels feed FP8 straight into FP8 WGMMA. This kernel upcasts every
gathered key tile to FP16, which doubles register and shared-memory operand bytes and halves peak MMA
throughput. On SM89 that already costs 1.6–1.8x on the prefill shapes (§4). With H200's bandwidth the
kernel turns compute-bound sooner, so the gap could widen. `fp8_mma=True` closes it at a scaled error of
~2e-4, the same order as DeepGEMM's FP8 accumulation (the numerics suite allows 1e-2 for
`fp8_fp4_mqa_logits(non-MX)`). Switching the default is the owner's call. A second, smaller factor: keys
arrive through plain gathered loads rather than DeepGEMM's TMA and warp-specialized pipeline.

## 7. Environment and acceptance

```sh
uv venv .venv-gpu --python 3.12
uv pip install --python .venv-gpu/bin/python --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/ torch==2.10.0+cu128
uv pip install --python .venv-gpu/bin/python pytest numpy -r requirements-server.txt   # default index: pypi.tuna.tsinghua.edu.cn
```

That installs torch 2.10.0+cu128 and triton 3.6.0. Disclosure: my first `.venv-gpu` pulled
torch 2.14.1+cu130 from `download.pytorch.org`, before the mirror rule reached me. I deleted it and
rebuilt from the SJTU mirror, and every number above comes from the rebuilt venv. The vLLM reference file
was read from `raw.githubusercontent.com` (main); it was only read, never executed or vendored.

Acceptance:
- `.venv/bin/pytest -q tests/server/kernels`: **68 passed, 19 skipped**. The device cases skip on the
  shared CPU venv; under `.venv-gpu` they are 6/6 passed.
- `scripts/gate.sh`: **does not pass, and did not pass at the base commit either.** The import check and
  route table pass. Pytest has 19 failures in `tests/server/lab/*`, and clean `c779e84` fails the same
  identical 19, all from `m-spec.sweep.draft_lengths: unknown key`. `lab/configs/m-spec.yaml` (merged in
  `9073c73`) uses a sweep axis that `lab/config.py` does not accept. That belongs to the SPEC/lab owner
  and is not touched here. This branch adds no failure on the shared venv, and none under `.venv-gpu` for
  `tests/server/kernels` + `tests/server/sm90` (same 41 pre-existing failures as base, from missing
  native packages).
- Two test-isolation fixes came with the capability:
  - `test_flashinfer_attention.py::test_detection_needs_the_import_the_symbols_and_cuda_runtime` now hides
    the Triton kernel module. On a venv with Triton, `triton_indexer` is truthfully detected.
  - The new test imports `deepinfer` inside its functions, so
    `test_conversions.py::test_cpu_conversions_import_no_native_modules` still sees a clean `sys.modules`.
