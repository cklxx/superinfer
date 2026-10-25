# V4.1 kernel matrix on SM90 (H200) — measured winners per role

One row per `deepseek_v4_1` role of `deepinfer/kernels.toml`. A winner is filled only from a `lab/microbench.py` run on
an SM90 device: its `WINNER` line and its run directory. Until then the cell says `pending device` and gives the command
that fills it. No estimate, no number from another GPU.

How a row is measured: `lab/microbench.py --role <role>` runs every implementation on the same inputs over the role's
grid from `superinfer/bench/shapes.py`, sized by the V4.1 checkpoint `config.json`. It reports p50/p95 µs, the HBM
fraction (bytes the math must move ÷ 4.8 TB/s), TFLOP/s for compute-bound roles, and kernels launched per call. The
winner is the lowest geometric-mean p50. `current` is what the SM90 profile resolves in the measuring process. On the
node, `bash scripts/bench-kernels.sh` runs every row with time caps.

Source commit: for in-tree code, the last commit that touched the file. For vendored code, the pinned submodule commit.
For a pip package, the version this repo pins or cites. "unpinned" means this repo records none.

| role | implementations (harness name: table kernel) | source commit of each | current on SM90 (table, no build capabilities) | measured winner | decision |
|---|---|---|---|---|---|
| attention | `torch`: torch_sparse_attention; `flashinfer`: flashinfer_mla_sparse_sm90; `flashmla`: not a table option on SM90. Copied SM90 ports behind `superinfer.kernels.attention.sparse_attention`: `impl="flashinfer"` (FA3 batch MLA, page_size=1) and `impl="flashmla"` (FlashMLA SM90 sparse prefill, bf16 KV) | torch: `deepinfer/model_executor/layers/attention_backend.py` @ `8ceb218`; flashinfer: same file @ `8ceb218` + FlashInfer 0.7.2.post1 (cited in that file); flashmla: `vendor/FlashMLA` @ `2e5429f`. Copies: FlashInfer `beabf50` (Apache-2.0), vLLM `4e59165` (Apache-2.0), FlashMLA `ba89a34` (MIT), see the attention section | torch_sparse_attention (flashinfer_mla_sparse_sm90 when `flashinfer.mla` imports) | pending device: `.venv/bin/python lab/microbench.py --role attention --impl torch,flashinfer,flashmla,current`; the copied ports need two harness rows first (attention section) | Keep the table order (flashinfer, then torch) until measured. The harness `flashmla` row calls `vendor/FlashMLA` @ `2e5429f`, which has no `sm90/`, so it will be an error row on H200; the copied FlashMLA `ba89a34` port is the SM90 FlashMLA candidate. It replaces flashinfer for prefill only if it wins (CR-KXA-2). |
| moe | m_grouped_fp8_fp4_gemm_nt_contiguous; m_grouped_bf16_gemm_nt_contiguous | `vendor/DeepGEMM` @ `1fc9c66` | m_grouped_fp8_fp4_gemm_nt_contiguous (fp8 mma) | pending adapter: no microbench adapter; shapes.py has the M1 expert GEMMs but no routing load | No decision. Needs a role grid with a routing load in shapes.py, then an adapter in `lab/microbench.py`. |
| gate | bf16_gemm_nt+moe_topk_gate | `vendor/DeepGEMM` @ `1fc9c66` (GEMM); top-k gate in-tree, unpinned | bf16_gemm_nt+moe_topk_gate | pending adapter: shapes.py `moe.gate` covers the GEMM half only | Single SM90 option; nothing to choose until a second candidate exists. |
| mhc | tile_kernels.mhc | tile-kernels 2.1.0 (`requirements.txt`) | tile_kernels.mhc | pending adapter: no shape grid in shapes.py | Single SM90 option; nothing to choose. |
| index | `deep_gemm`: fp8_fp4_mqa_logits(non-MX) | `vendor/DeepGEMM` @ `1fc9c66` | fp8_fp4_mqa_logits(non-MX) | pending device: `.venv/bin/python lab/microbench.py --role index` | Single SM90 option. The run records its latency, HBM fraction and launches as the baseline for later candidates. |
| candidate_index | `triton`: triton_candidate_mqa_logits; `torch`: torch_candidate_mqa_logits | triton: `superinfer/kernels/indexer/triton_mqa.py` @ `8d3a481`; torch: `deepinfer/model_executor/models/v4_modules/index_attn.py` @ `f35577a` | torch_candidate_mqa_logits (triton_candidate_mqa_logits when Triton imports) | pending device: `.venv/bin/python lab/microbench.py --role candidate_index --impl triton,torch,current` | Keep triton first in the table only if it wins. vLLM/SGLang ports (brief KX-candidate_index) join this row as new implementations. |
| decode_index | `deep_gemm`: fp8_fp4_paged_mqa_logits; `triton`: triton_paged_mqa_logits; `torch`: torch_candidate_mqa_logits | deep_gemm: `vendor/DeepGEMM` @ `1fc9c66`; triton: `superinfer/kernels/indexer/paged_decode.py` @ `a86d695`; torch: `index_attn.py` @ `f35577a` | fp8_fp4_paged_mqa_logits (dense, page 64) | pending device: `.venv/bin/python lab/microbench.py --role decode_index --impl deep_gemm,triton,torch,current` | The measured winner on the dense page-64 grid decides whether triton_paged_mqa_logits keeps precedence over DeepGEMM. The candidate (sparse) case has no shapes.py grid yet. |
| absorb_einsum | fp8_einsum_bf16_out | `vendor/DeepGEMM` @ `1fc9c66` | fp8_einsum_bf16_out | pending adapter: shapes.py has the BF16 `attn.wv_group` GEMM, not the FP8 einsum grid | Single SM90 option; nothing to choose. |
| rope_cast | triton_rope_cast; rotary+per_token_cast | triton: `superinfer/kernels/fused/rope_cast.py` @ `54255ff`; chain: tile-kernels 2.1.0 | rotary+per_token_cast (triton_rope_cast when Triton imports) | pending shapes: no rope_cast grid in shapes.py; the KX-rope_cast port must add one, then an adapter | No decision until measured. |
| index_topk | `triton`: triton_topk_remap; `chain`: topk+convert_kv_index | triton: `superinfer/kernels/fused/topk.py` @ `b1663d7`; chain: `vendor/DeepSelect` @ `bfa4507` + `deepinfer/model_executor/layers/tilelang_ops/flash_mla_utils.py` @ `d585e65` | topk+convert_kv_index (triton_topk_remap when Triton imports) | pending device: `.venv/bin/python lab/microbench.py --role index_topk --impl triton,chain,current` | Choose by measured latency. SGLang/vLLM ports (brief KX-index_topk) join as implementations. |

## attention: the copied SM90 ports (KX-attention)

Entry point: `superinfer.kernels.attention.sparse_attention(query, kv, indices, scale, sink, lengths, impl=...)`, bf16
query `[rows, heads, 512]` and bf16 KV `[slots, 1, 512]`; `(output, lse)` with the contract of DeepInfer's
`torch_sparse_prefill`. Each impl raises `AttentionKernelUnavailable` naming its module when it is not built.

| impl | Source (repository, file, commit, licence) | Copy |
|---|---|---|
| `flashinfer` | `flashinfer-ai/flashinfer` `csrc/batch_mla_sm90_{plan,run,binding}.cu`, `include/flashinfer/attention/mla_{hopper,params}.cuh` @ `beabf5004585b03da60e927bbb803acbaa62fe36` (v0.7.2.post1), Apache-2.0; built by the wheel's JIT. Wiring: `vllm-project/vllm` `vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py` @ `4e591657157a021cab997f911d67f50c0d18a71e`, Apache-2.0 | `superinfer/kernels/upstream/flashinfer/`, `superinfer/kernels/upstream/vllm/vllm/v1/attention/backends/mla/` |
| `flashmla` | `deepseek-ai/FlashMLA` `csrc/kernels/sm90/prefill/sparse/`, `csrc/api/sparse_prefill.cpp`, `flash_mla/flash_mla_interface.py` @ `ba89a3466e9470ad08ab39738d4e7bb66989e1e7`, MIT; JIT-built SM90a-only, CUTLASS `147f567` from `$SUPERINFER_FLASHMLA_CUTLASS` | `superinfer/kernels/upstream/flashmla/` |

Checked off-device (SM89, no CUDA torch): the four FlashMLA instantiations `phase1_k{512,576}{,_topklen}.cu` compile for
`sm_90a` with nvcc 13.4 and CUTLASS `147f567`; the adapted `csrc/api/sparse_prefill.cpp` passes a C++20 syntax check
against torch 2.14 headers. Neither kernel has run. The numpy reference (`superinfer/kernels/attention/reference.py`)
matches DeepInfer's `torch_sparse_prefill` to 6e-7 on a CPU case with dead entries, an empty row, lengths and a sink.

Device test (H200 with `flashinfer-python==0.7.2.post1` and Triton; for `flashmla`, CUTLASS `147f567` at
`$SUPERINFER_FLASHMLA_CUTLASS` or `vendor/FlashMLA/csrc/cutlass`):
`.venv/bin/python -m pytest -q -m gpu tests/server/kernels/test_attention_sm90.py`.

Shapes: `.venv/bin/python -m superinfer.kernels.attention --model <V4.1 checkpoint dir>` prints the harness grid
(`attention_shape` x `ATTENTION_BATCH` x `ATTENTION_CONTEXT`: 64 heads, head_dim 512, topk 512; batch 1/32 x context
8192/131072) once per impl.

Harness request (owner of `lab/microbench.py`): `_attention_inputs` keeps only the FP8 records; add
`"kv": kv.view(-1, 1, dim)` and two rows, `Impl("si_flashinfer", "flashinfer_mla_sparse_sm90",
"superinfer.kernels.attention.sparse_attention(impl='flashinfer')", ...)` and the same with `impl='flashmla'` and
kernel `None`, each building `lambda: sparse_attention(x["q"], x["kv"], x["indices"], x["scale"], x["sink"], impl=...)`.

## Filling a row

1. On the node, with a clean tree: `bash scripts/bench-kernels.sh` (or the row's command above).
2. Copy the `WINNER <role> <impl> <delta-vs-current>%` line and the run directory it printed into the row. A failed
   implementation shows as an `error:` row in `lab/runs/bench-kernels/<role>.txt`. The winner is taken only over shapes
   that every compared implementation measured.
3. A later run compares with `lab/compare.py <old run> <new run>` and renders with `lab/report.py <run>`.

## Device tests

The microbench needs an SM90 device; `--allow-arch` runs it on another GPU, labelled with that GPU's arch, and such a
run does not fill this table. `--dry-run` needs no device and prints every numeric field as `-`:
`.venv/bin/python lab/microbench.py --role attention --impl current --dry-run`.
