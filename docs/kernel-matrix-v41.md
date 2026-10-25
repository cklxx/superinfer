# V4.1 kernel matrix on SM90

One row per V4.1 role: the implemented candidates, the source commit of each, the measured winner, and the
decision. No number here comes from anything but an H200 run; until one exists the winner is `pending device`
with the command that fills it.

| Role | Candidates (entry point `impl`) | Source | Winner | Decision |
|---|---|---|---|---|
| `attention` | `flashinfer`: FlashInfer FA3 batch MLA as NoPE page_size=1 MLA (the resolver's `flashinfer_mla_sparse_sm90`). `flashmla`: FlashMLA SM90 sparse prefill, d_qk 512, h 64/128, native sink | `flashinfer-ai/flashinfer@beabf5004585b03da60e927bbb803acbaa62fe36` (v0.7.2.post1, Apache-2.0) `csrc/batch_mla_sm90_{plan,run,binding}.cu`, `include/flashinfer/attention/mla_hopper.cuh`; wiring `vllm-project/vllm@4e591657157a021cab997f911d67f50c0d18a71e` (Apache-2.0) `vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py`; `deepseek-ai/FlashMLA@ba89a3466e9470ad08ab39738d4e7bb66989e1e7` (MIT) `csrc/kernels/sm90/prefill/sparse/`, `csrc/api/sparse_prefill.cpp`. Copies in `superinfer/kernels/upstream/{flashinfer,vllm,flashmla}/` | `pending device` | Ship `flashinfer` (the resolver's choice) until the microbench measures both; `flashmla` replaces it for prefill only if it wins (CR-KXA-2) |

## attention

Entry point: `superinfer.kernels.attention.sparse_attention(query, kv, indices, scale, sink, lengths, impl=...)`.
Both implementations raise `AttentionKernelUnavailable` naming the module when it is not built.

What was checked off-device (SM89 box, no CUDA torch): the four FlashMLA SM90 instantiations
(`phase1_k{512,576}{,_topklen}.cu`) compile for `sm_90a` with nvcc 13.4 and CUTLASS `147f567`, and the adapted host
binding `csrc/api/sparse_prefill.cpp` passes a C++20 syntax check against torch 2.14 headers. Neither kernel has run.
The numpy reference matches DeepInfer's `torch_sparse_prefill` to 6e-7 on a CPU case with dead entries, an empty row,
lengths and a sink.

Device test (H200, `flashinfer-python==0.7.2.post1` and Triton installed; for `flashmla`, a CUTLASS checkout at
`147f567` in `$SUPERINFER_FLASHMLA_CUTLASS` or `vendor/FlashMLA/csrc/cutlass`):

```sh
.venv/bin/python -m pytest -q -m gpu tests/server/kernels/test_attention_sm90.py
```

Shapes to measure (the M2 grid of `superinfer/bench/kernels.py`: `ATTENTION_BATCH` x `ATTENTION_CONTEXT` over the
V4.1 config, 64 heads, head_dim 512, one KV head, topk 512), one JSON line per `(impl, batch, context)`:

```sh
.venv/bin/python -m superinfer.kernels.attention --model <V4.1 checkpoint dir>
```

| impl | batch | context | kv slots | topk |
|---|---|---|---|---|
| flashinfer, flashmla | 1 | 8192 | 8192 | 512 |
| flashinfer, flashmla | 32 | 8192 | 262144 | 512 |
| flashinfer, flashmla | 1 | 131072 | 131072 | 512 |
| flashinfer, flashmla | 32 | 131072 | 4194304 | 512 |

Microbench (KX-microbench; `lab/microbench.py` is not on this branch yet):

```sh
.venv/bin/python lab/microbench.py --role attention --impl flashinfer,flashmla,current
```
