# KX-candidate_index: `candidate_index` on an adapted public SM90 implementation

Branch `kx-candidate_index`, brief `docs/brief-kx-candidate_index.md`. Not pushed, not merged.

## What ships

`triton_candidate_mqa_logits`, the symbol the table resolves `candidate_index` to on SM90 and that the engine
imports from `superinfer.kernels.indexer.triton_mqa` (`index_attn.py:399`, unchanged), is now an adaptation of:

- repository: `vllm-project/vllm`
- file: `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py`, L542-692 (`_fp8_paged_mqa_logits_decode_kernel`,
  `rocm_fp8_paged_mqa_logits_triton`) and L3703-3706 (`_decode_cu_count`)
- commit: `6f51433838b858a9cd0478b2ffee4d2c610a1712` (main, 2026-10-25)
- licence: Apache-2.0

Copied to `superinfer/kernels/upstream/vllm/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` (upstream layout kept),
header line "Copied from vllm-project/vllm@6f51433… (Apache-2.0) and adapted; see NOTICE". Adaptations are listed in
`superinfer/kernels/upstream/vllm/NOTICE` and marked `adapted:` on each changed line: compact candidate columns instead
of `[0, seq_len)`, separate FP8 keys and FP32 scales (flat with row starts, or paged with a per-column page lookup),
BF16 Q, an exact FP16 upcast of FP8 operands unless `fp8_mma=True`, -inf for invalid columns, and a 256-column row stride.
Grid, split heuristic, BLOCK_KV, warps, stages and the dot/ReLU/weighted-sum/scale epilogue are upstream's.

The earlier hand-written kernel moved to `superinfer/kernels/indexer/handwritten_mqa.py` as a test and bench reference.

## Candidates evaluated

| candidate | Hopper candidate-logits path? | outcome |
|---|---|---|
| vLLM `sparse_attn_indexer.py` (the brief's first pointer) | no Triton logits kernel there: SM90 runs DeepGEMM `fp8_fp4_mqa_logits` dense, then a Triton candidate *mask* (`:723-762`, `kernels/attention/dsa/candidate_blocks.py`); the sparse path (`kernels/attention/dsa/sparse_mqa_logits.py`) is DeepGEMM SM100 MXFP4 only | its dense route is ported as `dense_gather` |
| vLLM `rocm_aiter_mla_sparse.py` Triton `_fp8_paged_mqa_logits_decode_kernel` | the only public Triton kernel computing `sum_h w*relu(q.k)*sf`; portable Triton, not ROCm-specific code | **shipped**, adapted to candidate columns |
| SGLang `sgl-project/sglang@c00e7e12b64b` (`sgl-kernel/` no longer exists; kernels are under `python/sglang/kernels/ops/attention/`) | `dsv4/index_logits.py`: DeepGEMM sparse logits on SM100 only, dense DeepGEMM `fp8_fp4_mqa_logits` elsewhere; `dsa/tilelang_kernel.py` `fp8_paged_mqa_logits` is dense paged decode (TileLang, page 64 only) | no candidate kernel to port; its dense route is the same as vLLM's and is covered by `dense_gather` |

Both ports sit behind one entry point, `superinfer.kernels.indexer.candidate_mqa_logits(impl=)` over
`CANDIDATE_INDEX_IMPLS = {triton, dense_gather, handwritten, torch}`. `dense_gather` composes DeepGEMM with the engine's own
`gather_candidate_logits` and `_align_mqa_weights` (loaded from `index_attn.py` by AST). It needs deep_gemm on SM90, so it is
unmeasured here and its device test skips.

## Acceptance

Float64 numpy reference `superinfer.kernels.indexer.numpy_candidate_mqa_logits`. On engine-scaled inputs (48 rows,
64 heads, 128 candidate blocks of 8, FP8 Q with the scale folded into the weights):

| mode | max_abs_err (bar 1e-2) | min top-512 overlap (bar 0.95) |
|---|---:|---:|
| default (FP16 upcast) | 5.7e-6 | 1.000 |
| `fp8_mma=True` (upstream's FP8 dot) | 7.4e-3 | 0.998 |

`tests/server/kernels/test_candidate_index.py` (2 tests, 4 cases, marked `gpu`): flat FP8, paged-64 FP8 and paged-16
BF16 pass on SM89; dense_gather skips (no deep_gemm on SM89). The CPU suite is 60 passed, 4 skipped.

## Measurement (SM89 dev box, RTX 4070 Ti SUPER; does not fill the SM90 matrix)

`python bench/indexer_idxc.py` at f520585, CUDA-graph replay, 50 reps after 10 warmup:

| shape | Q x H x cols | triton p50 us | p95 us | GB/s | triton-fp8mma p50 us | p95 us | GB/s | handwritten p50 us | p95 us | GB/s | dense_gather p50 us | p95 us | GB/s | torch p50 us | p95 us | GB/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 3x16x16 | 11.3 | 13.3 | 0 | 11.5 | 15.2 | 0 | 11.4 | 13.4 | 0 | n/a | n/a | n/a | 31.7 | 33.8 | 0 |
| decode-1q | 1x32x16384 | 12.3 | 13.3 | 176 | 12.3 | 13.2 | 176 | 12.3 | 13.3 | 176 | n/a | n/a | n/a | 72.6 | 73.7 | 30 |
| prefill-chunk | 256x32x16384 | 469.9 | 471.0 | 1169 | 275.7 | 277.5 | 1993 | 456.7 | 461.6 | 1203 | n/a | n/a | n/a | 20899.7 | 21353.5 | 26 |
| prefill-64h | 128x64x16384 | 436.2 | 437.2 | 630 | 225.3 | 228.4 | 1219 | 418.8 | 419.8 | 656 | n/a | n/a | n/a | 12705.8 | 12723.2 | 22 |
| short-cands | 2048x32x512 | 112.6 | 113.7 | 941 | 67.6 | 69.6 | 1569 | 114.6 | 115.6 | 926 | n/a | n/a | n/a | 12078.1 | 12132.4 | 9 |
| paged-long | 32x32x16384 | 126.0 | 128.0 | 547 | 121.9 | 122.9 | 565 | 126.0 | 127.8 | 547 | n/a | n/a | n/a | 2922.4 | 2926.6 | 24 |

Read: the adaptation matches the hand-written kernel within noise, except prefill-chunk/prefill-64h where it is 3-4%
slower (upstream's split heuristic launches fewer programs than the old 4-waves rule). `fp8_mma` is 1.7-1.9x faster on the
compute-heavy prefill shapes but is held back by its error margin. Every Triton variant is 3-107x faster than the torch fallback (graph vs graph).
The shape list for the harness is `python bench/indexer_idxc.py --print-shapes`.

## Open, for the node

1. Run the commands in `docs/kernel-matrix-v41.md` on H200; fill the row from the WINNER lines.
2. If `dense_gather` wins a regime, apply CR-KXCI-4. CR-KXCI-1..3 fix stale citations in `deepinfer/kernels.toml`.
3. Re-check `fp8_mma` error on SM90 (wgmma FP8 accumulation differs from SM89); flip the default only with margin.
4. `docs/vllm-reuse.md` D08 points at `triton_mqa.py:98`, which is now a re-export; the decision there (do not take
   `sparse_mqa_logits.py`) still holds.
