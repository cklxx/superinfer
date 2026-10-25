# V4.1 kernel matrix

One row per V4.1 role: the implemented candidates, the source commit of each, the measured winner on H200 (or
`pending device` with the command that fills it), and the decision. Numbers from any other device are labelled
with that device and never stand in for H200.

| Role | Candidates (source @ commit, licence) | H200 winner | Decision |
|---|---|---|---|
| `decode_index` | `vllm`: vLLM `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` `_fp8_paged_mqa_logits_decode_kernel` @ `6f51433838b8` (Apache-2.0). `sglang`: SGLang `python/sglang/kernels/ops/attention/dsv4/fp4_indexer.py` `_fp4_index_logits_paged_kernel` @ `c00e7e12b64b` (Apache-2.0). Both adapted in `superinfer/kernels/upstream/` behind `superinfer.kernels.indexer.paged_decode.triton_paged_mqa_logits`. Reference point: DeepGEMM `sm90_fp8_paged_mqa_logits` (dense, page 64). | pending device: commands below | Ship `vllm` (`paged_decode.VARIANT`). RTX 4070 Ti SUPER (SM89): 1183.8 vs 1444.0 µs summed p50 over the 9 shapes (18.0% lower): ahead on cand bs128 L=256K, cand bs64 L=4K, dense bs64 L=2K, dense bs4 L=256K h64, within 1% on the other 5; 1 launch per call for both; max |err| 1.7e-3 (`vllm`, FP8 MMA) and 2.6e-6 (`sglang`), top-512 overlap >= 0.998. Table order vs DeepGEMM for dense page 64: CR-KXDI-1 |

## decode_index

What runs: `superinfer.kernels.indexer.paged_decode.triton_paged_mqa_logits(q, (data, sf), weights, blocks,
block_size, starts, ends, block_table=..., variant=None)`, the `torch_candidate_mqa_logits` contract on the paged
decode branch. `variant` defaults to `VARIANT = "vllm"`; `"sglang"` selects the other port.

Acceptance: max |err| <= 1e-2 against the float64 numpy reference (`superinfer.kernels.indexer.numpy_paged_mqa_logits`),
top-512 overlap >= 0.95 per row, one launch per call.

Candidates looked at and not ported:
- vLLM `vllm/model_executor/layers/sparse_attn_indexer.py` (CUDA) calls DeepGEMM `fp8_fp4_paged_mqa_logits`; its
  `vllm/model_executor/kernels/attention/dsa/sparse_mqa_logits.py` calls DeepGEMM's paged sparse kernel, which is
  SM100-only. Neither has an SM90 kernel of its own.
- FlashInfer `flashinfer/attn_scores/attn_scores.py` @ `85fcf535775b`: `fp8_paged_mqa_logits` is gated to compute
  capabilities 100/103/107 (`_PAGED_MQA_CCS`, :759); the `experimental/deepgemm_dense_mqa` and `b12x` paged
  indexers target SM100a/SM103a and SM120. No SM90 path.
- SGLang `python/sglang/kernels/ops/attention/dsa/paged_mqa_logits.py`: DeepGEMM, AITER (ROCm) and a CuTe DSL
  kernel built on `tcgen05` (SM100). Its SM90 V4.1 path is the `sglang` port above.

Node commands (H200, from the repo root):

```sh
# device tests: both ports vs the numpy reference, one launch per call, the unpaged call rejected
CUDA_VISIBLE_DEVICES=0 timeout 10m python -m pytest -q -rxs tests/server/kernels/test_decode_index.py
# microbench: both ports, the engine's torch fallback, and DeepGEMM on dense page-64 shapes; last line WINNER
CUDA_VISIBLE_DEVICES=0 timeout 20m python bench/indexer_paged_decode.py | tee $OUT/decode_index.txt
# the shape list as JSON lines, for lab/microbench.py (no device)
python bench/indexer_paged_decode.py --shapes-json
```

The decision flips to `sglang` if the H200 `WINNER` line names it; CR-KXDI-1 (docs/CHANGE-REQUESTS.md) is applied
only if the `vllm` rows are at or below the `deepgemm` rows on the dense page-64 shapes.
