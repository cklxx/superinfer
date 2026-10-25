# V4.1 kernel matrix on SM90 (H200)

This branch (kx-candidate_index) carries only the `candidate_index` section; on merge it folds into the
`candidate_index` row of the matrix from kx-microbench. A winner is filled only from an SM90 run.

## candidate_index

| implementation (entry `superinfer.kernels.indexer.candidate_mqa_logits(impl=)`) | source | measured winner on SM90 |
|---|---|---|
| `triton` = `triton_candidate_mqa_logits` (the table's SM90 option; shipped) | vLLM's Triton MQA-logits kernel, `vllm-project/vllm@6f51433838b858a9cd0478b2ffee4d2c610a1712` `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` L542-692 (Apache-2.0), adapted in `superinfer/kernels/upstream/vllm/` | pending device |
| `triton` with `fp8_mma=True` (bench name `triton-fp8mma`) | same kernel, upstream's FP8 x FP8 dot instead of the exact FP16 upcast | pending device |
| `dense_gather` | DeepGEMM `sm90_fp8_mqa_logits` (`vendor/DeepGEMM` @ `1fc9c66`) then the engine's `gather_candidate_logits`: the SM90 route of vLLM (`sparse_attn_indexer.py:723-762` @ `6f51433`) and SGLang (`dsv4/index_logits.py:76-116` @ `c00e7e1`) | pending device |
| `handwritten` | earlier in-tree kernel, `superinfer/kernels/indexer/handwritten_mqa.py`; reference only, not shippable | pending device |
| `torch` = `torch_candidate_mqa_logits` | `deepinfer/model_executor/models/v4_modules/index_attn.py` | pending device |

Decision: the table keeps `triton_candidate_mqa_logits` first on SM90. `fp8_mma` stays off by default (its SM89 error
is 7.4e-3 against the 1e-2 bar); `dense_gather` joins the table only through CR-KXCI-4 if it wins a shape regime.

Commands that fill the row, on the node (the venv needs torch, Triton and deep_gemm):

```sh
python bench/indexer_idxc.py --impl triton,triton-fp8mma,dense_gather,handwritten,torch   # WINNER lines per shape
python bench/indexer_idxc.py --print-shapes                                              # shape list, no device
.venv/bin/python lab/microbench.py --role candidate_index --impl triton,torch,current    # after the kx-microbench merge
```

Device tests (marked `gpu`, skipped without CUDA and Triton; the dense_gather case also skips without deep_gemm on SM90):

```sh
python -m pytest -q tests/server/kernels/test_candidate_index.py
```
