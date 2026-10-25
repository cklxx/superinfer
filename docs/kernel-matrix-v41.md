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
| attention | `torch`: torch_sparse_attention; `flashinfer`: flashinfer_mla_sparse_sm90; `flashmla`: not a table option on SM90 | torch: `deepinfer/model_executor/layers/attention_backend.py` @ `8ceb218`; flashinfer: same file @ `8ceb218` + FlashInfer 0.7.2.post1 (cited in that file); flashmla: `vendor/FlashMLA` @ `2e5429f` | torch_sparse_attention (flashinfer_mla_sparse_sm90 when `flashinfer.mla` imports) | pending device: `.venv/bin/python lab/microbench.py --role attention --impl torch,flashinfer,flashmla,current` | Keep the table order (flashinfer, then torch) until measured. The flashmla row carries a TODO(h200): DeepInfer calls FlashMLA on SM100 only, so it may fail on V4.1 528-byte records. A failure is recorded as an error row, not a result. |
| moe | m_grouped_fp8_fp4_gemm_nt_contiguous; m_grouped_bf16_gemm_nt_contiguous | `vendor/DeepGEMM` @ `1fc9c66` | m_grouped_fp8_fp4_gemm_nt_contiguous (fp8 mma) | pending adapter: no microbench adapter; shapes.py has the M1 expert GEMMs but no routing load | No decision. Needs a role grid with a routing load in shapes.py, then an adapter in `lab/microbench.py`. |
| gate | bf16_gemm_nt+moe_topk_gate | `vendor/DeepGEMM` @ `1fc9c66` (GEMM); top-k gate in-tree, unpinned | bf16_gemm_nt+moe_topk_gate | pending adapter: shapes.py `moe.gate` covers the GEMM half only | Single SM90 option; nothing to choose until a second candidate exists. |
| mhc | tile_kernels.mhc | tile-kernels 2.1.0 (`requirements.txt`) | tile_kernels.mhc | pending adapter: no shape grid in shapes.py | Single SM90 option; nothing to choose. |
| index | `deep_gemm`: fp8_fp4_mqa_logits(non-MX) | `vendor/DeepGEMM` @ `1fc9c66` | fp8_fp4_mqa_logits(non-MX) | pending device: `.venv/bin/python lab/microbench.py --role index` | Single SM90 option. The run records its latency, HBM fraction and launches as the baseline for later candidates. |
| candidate_index | `triton`: triton_candidate_mqa_logits; `torch`: torch_candidate_mqa_logits | triton: `superinfer/kernels/indexer/triton_mqa.py` @ `8d3a481`; torch: `deepinfer/model_executor/models/v4_modules/index_attn.py` @ `f35577a` | torch_candidate_mqa_logits (triton_candidate_mqa_logits when Triton imports) | pending device: `.venv/bin/python lab/microbench.py --role candidate_index --impl triton,torch,current` | Keep triton first in the table only if it wins. vLLM/SGLang ports (brief KX-candidate_index) join this row as new implementations. |
| decode_index | `deep_gemm`: fp8_fp4_paged_mqa_logits; `triton`: triton_paged_mqa_logits; `torch`: torch_candidate_mqa_logits | deep_gemm: `vendor/DeepGEMM` @ `1fc9c66`; triton: `superinfer/kernels/indexer/paged_decode.py` @ `a86d695`; torch: `index_attn.py` @ `f35577a` | fp8_fp4_paged_mqa_logits (dense, page 64) | pending device: `.venv/bin/python lab/microbench.py --role decode_index --impl deep_gemm,triton,torch,current` | The measured winner on the dense page-64 grid decides whether triton_paged_mqa_logits keeps precedence over DeepGEMM. The candidate (sparse) case has no shapes.py grid yet. |
| absorb_einsum | fp8_einsum_bf16_out | `vendor/DeepGEMM` @ `1fc9c66` | fp8_einsum_bf16_out | pending adapter: shapes.py has the BF16 `attn.wv_group` GEMM, not the FP8 einsum grid | Single SM90 option; nothing to choose. |
| rope_cast | triton_rope_cast; rotary+per_token_cast | triton: `superinfer/kernels/fused/rope_cast.py` @ `54255ff`; chain: tile-kernels 2.1.0 | rotary+per_token_cast (triton_rope_cast when Triton imports) | pending shapes: no rope_cast grid in shapes.py; the KX-rope_cast port must add one, then an adapter | No decision until measured. |
| index_topk | `triton`: triton_topk_remap; `chain`: topk+convert_kv_index | triton: `superinfer/kernels/fused/topk.py` @ `b1663d7`; chain: `vendor/DeepSelect` @ `bfa4507` + `deepinfer/model_executor/layers/tilelang_ops/flash_mla_utils.py` @ `d585e65` | topk+convert_kv_index (triton_topk_remap when Triton imports) | pending device: `.venv/bin/python lab/microbench.py --role index_topk --impl triton,chain,current` | Choose by measured latency. SGLang/vLLM ports (brief KX-index_topk) join as implementations. |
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
# V4.1 kernel matrix
One row per V4.1 role: the implemented candidates, the source of each, the measured winner, the decision. A
missing H200 measurement is `pending device` with the command that fills it. KX-microbench owns the table and
its harness (`lab/microbench.py`); each KX-<role> branch adds its row.
| role | candidates (source) | SM89 measured | H200 winner | decision |
|---|---|---|---|---|
| `index_topk` (`triton_topk_remap`) | `sglang_v2`: SGLang `python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh` @ `c00e7e12b64b587da336c4350b1d2484c7dffcd6` (Apache-2.0); `sglang_v1`: same repo and commit, `csrc/deepseek_v4/topk_v1.cuh`; `triton`: the earlier hand-written kernel, now the reference | `sglang_v2` fastest on 27/27 shapes, all exact (`artifacts/microbench-small/fused_topk_remap.json`, RTX 4070 Ti SUPER) | pending device | ship `sglang_v2` behind `superinfer.kernels.fused.topk.topk_remap`; `sglang_v1` stays selectable (`impl=`) |
## index_topk
Port: `superinfer/kernels/upstream/sglang_dsv4_topk/` (see its NOTICE). Entry point:
`superinfer.kernels.fused.topk.topk_remap(scores, k, ends, block_tables, block_size, impl="sglang_v2")`.
Acceptance: exact ids against `superinfer.kernels.fused.reference.topk_remap_np` on 100% of rows. The output is
unordered, so rows are compared sorted.
SM89 graph time, k = 512, µs (`artifacts/microbench-small/fused_topk_remap.json`):
| width | end | batch | triton | sglang_v1 | sglang_v2 |
|--:|--:|--:|--:|--:|--:|
| 8192 | 8192 | 32 | 19.10 | 8.64 | 4.33 |
| 32768 | 32768 | 32 | 51.67 | 17.86 | 8.29 |
| 131072 | 131072 | 1 | 40.48 | 115.30 | 14.06 |
| 131072 | 131072 | 32 | 156.10 | 152.66 | 17.79 |
| 262144 | 8192 | 32 | 125.20 | 8.75 | 4.28 |
| 262144 | 65536 | 32 | 188.09 | 78.79 | 11.38 |
`end` rows are deepinfer's layout: `p_sum` is `runtime_max_model_len // ratio` wide, and each row holds `end` columns.
Half of each batch uses `end * 3 // 4`. The SM90 cluster paths of `sglang_v2` (8-CTA clusters for long rows, a
30-cluster persistent pool past 30 rows) do not exist on SM89; the H200 run decides them.
Node commands (H200; the JIT build needs nvcc and tvm-ffi, which ships with flashinfer):
```sh
SUPERINFER_RUN_GPU=1 .venv/bin/python -m pytest -q tests/server/kernels/test_index_topk.py   # 3 device cases
.venv/bin/python bench/small/fused_topk_remap.py            # writes artifacts/microbench-small/fused_topk_remap.json
.venv/bin/python bench/small/fused_topk_remap.py --shapes   # the shape list, JSON, for lab/microbench.py
```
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
# device tests: both ports vs the numpy reference, one launch per call, the unpaged call rejected
CUDA_VISIBLE_DEVICES=0 timeout 10m python -m pytest -q -rxs tests/server/kernels/test_decode_index.py
# microbench: both ports, the engine's torch fallback, and DeepGEMM on dense page-64 shapes; last line WINNER
CUDA_VISIBLE_DEVICES=0 timeout 20m python bench/indexer_paged_decode.py | tee $OUT/decode_index.txt
# the shape list as JSON lines, for lab/microbench.py (no device)
python bench/indexer_paged_decode.py --shapes-json
The decision flips to `sglang` if the H200 `WINNER` line names it; CR-KXDI-1 (docs/CHANGE-REQUESTS.md) is applied
only if the `vllm` rows are at or below the `deepgemm` rows on the dense page-64 shapes.
| attention | `torch`: torch_sparse_attention; `flashinfer`: flashinfer_mla_sparse_sm90; `flashmla`: not a table option on SM90. Copied SM90 ports behind `superinfer.kernels.attention.sparse_attention`: `impl="flashinfer"` (FA3 batch MLA, page_size=1) and `impl="flashmla"` (FlashMLA SM90 sparse prefill, bf16 KV) | torch: `deepinfer/model_executor/layers/attention_backend.py` @ `8ceb218`; flashinfer: same file @ `8ceb218` + FlashInfer 0.7.2.post1 (cited in that file); flashmla: `vendor/FlashMLA` @ `2e5429f`. Copies: FlashInfer `beabf50` (Apache-2.0), vLLM `4e59165` (Apache-2.0), FlashMLA `ba89a34` (MIT), see the attention section | torch_sparse_attention (flashinfer_mla_sparse_sm90 when `flashinfer.mla` imports) | pending device: `.venv/bin/python lab/microbench.py --role attention --impl torch,flashinfer,flashmla,current`; the copied ports need two harness rows first (attention section) | Keep the table order (flashinfer, then torch) until measured. The harness `flashmla` row calls `vendor/FlashMLA` @ `2e5429f`, which has no `sm90/`, so it will be an error row on H200; the copied FlashMLA `ba89a34` port is the SM90 FlashMLA candidate. It replaces flashinfer for prefill only if it wins (CR-KXA-2). |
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
One row per V4.1 role: the implemented candidates, the source commit of each, the measured winner (or
`pending device` with the command that fills it), and the decision. Rows are added by the KX workers; the
harness that fills the H200 column is `lab/microbench.py` (branch `kx-microbench`).
| Role | Candidates (source) | Measured winner | Decision |
| `rope_cast` | `vllm`: `fused_inv_rope_fp8_quant`, vllm-project/vllm@`6f51433838b858a9cd0478b2ffee4d2c610a1712`, `vllm/models/deepseek_v4/common/ops/fused_inv_rope_fp8_quant.py`, Apache-2.0, copied to `superinfer/kernels/upstream/vllm/`; `triton`: the in-tree `norm_rope_cast_triton` (reference only); `tilelang`: tile-kernels `apply_rotary` + `per_token_cast` (the `rotary+per_token_cast` fallback) | H200: `pending device`. SM89 (RTX 4070 Ti SUPER, not the target): `vllm` 1.91 / 2.02 / 3.37 / 8.67 / 37.25 µs graph at 1 / 8 / 32 / 128 / 512 tokens, against `triton` 1.84 / 2.43 / 3.77 / 9.99 / 43.22 µs (`artifacts/microbench-small/rope_cast.json`) | `triton_rope_cast` runs `vllm`. FlashInfer `rope_quantize_fp8` takes a static per-tensor scale and SGLang's DSV4 inverse-RoPE path writes bf16 or SM100 UE8M0, so neither computes the role's per-128 FP32 scales |
## rope_cast
Shapes (V4.1, 64 heads x 512, RoPE on the last 64 columns, interleaved, quant group 128), for the harness:
python bench/small/rope_cast.py --shapes
`{"tokens": t, "heads": 64, "head_dim": 512, "rotary_dim": 64, "group": 128}` for t in 1, 8, 32, 128, 512.
Commands on the H200 node, from the repo root:
python bench/small/rope_cast.py                                     # torch / tilelang / triton / vllm, writes artifacts/microbench-small/rope_cast.json
python lab/microbench.py --role rope_cast --impl vllm,triton,current  # once kx-microbench is merged
SUPERINFER_RUN_GPU=1 python -m pytest -q tests/server/kernels/test_rope_cast.py   # the two device tests
Numerics, measured on SM89 against the numpy reference `inv_rope_fp8_quant_np`
(`superinfer/kernels/fused/reference.py`, float64 rotation), 64 heads x 512, unit-normal input:
- FP32 scales: bit-identical at 1, 32 and 1024 tokens (relative error 0).
- bf16 before the cast: bit-identical except single-ulp rounding flips, 53 of 33.5M elements at 1024 tokens
  (1 of 1M at 32 tokens). A flip on a value in [2, 4) is 1.56e-2, so the brief's 1e-3 absolute bound holds only
  below 0.25 in magnitude (input std 0.1: max 9.77e-4); the test bounds each element by max(1e-3, one bf16 ulp).
- FP8 codes: 7 of 33.5M differ by one e4m3 step at 1024 tokens, all downstream of those flips.
# V4.1 kernel matrix on SM90 (H200)
This branch (kx-candidate_index) carries only the `candidate_index` section; on merge it folds into the
`candidate_index` row of the matrix from kx-microbench. A winner is filled only from an SM90 run.
## candidate_index
| implementation (entry `superinfer.kernels.indexer.candidate_mqa_logits(impl=)`) | source | measured winner on SM90 |
| `triton` = `triton_candidate_mqa_logits` (the table's SM90 option; shipped) | vLLM's Triton MQA-logits kernel, `vllm-project/vllm@6f51433838b858a9cd0478b2ffee4d2c610a1712` `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` L542-692 (Apache-2.0), adapted in `superinfer/kernels/upstream/vllm/` | pending device |
| `triton` with `fp8_mma=True` (bench name `triton-fp8mma`) | same kernel, upstream's FP8 x FP8 dot instead of the exact FP16 upcast | pending device |
| `dense_gather` | DeepGEMM `sm90_fp8_mqa_logits` (`vendor/DeepGEMM` @ `1fc9c66`) then the engine's `gather_candidate_logits`: the SM90 route of vLLM (`sparse_attn_indexer.py:723-762` @ `6f51433`) and SGLang (`dsv4/index_logits.py:76-116` @ `c00e7e1`) | pending device |
| `handwritten` | earlier in-tree kernel, `superinfer/kernels/indexer/handwritten_mqa.py`; reference only, not shippable | pending device |
| `torch` = `torch_candidate_mqa_logits` | `deepinfer/model_executor/models/v4_modules/index_attn.py` | pending device |
Decision: the table keeps `triton_candidate_mqa_logits` first on SM90. `fp8_mma` stays off by default (its SM89 error
is 7.4e-3 against the 1e-2 bar); `dense_gather` joins the table only through CR-KXCI-4 if it wins a shape regime.
Commands that fill the row, on the node (the venv needs torch, Triton and deep_gemm):
python bench/indexer_idxc.py --impl triton,triton-fp8mma,dense_gather,handwritten,torch   # WINNER lines per shape
python bench/indexer_idxc.py --print-shapes                                              # shape list, no device
.venv/bin/python lab/microbench.py --role candidate_index --impl triton,torch,current    # after the kx-microbench merge
Device tests (marked `gpu`, skipped without CUDA and Triton; the dense_gather case also skips without deep_gemm on SM90):
python -m pytest -q tests/server/kernels/test_candidate_index.py
