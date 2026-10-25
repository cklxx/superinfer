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
