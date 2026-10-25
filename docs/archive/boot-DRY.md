# BOOT-DRY report: `--dry-run` for the real engine, and `scripts/boot-check.sh`

Branch `boot-dry`. It was cut from `ac05d76` and merged with `main` at `b196f3a` (boot-api + boot-eng).
Commits: `fc70c57` (dry-run + `precision_for`), `b60cba0` (merge main), `3f131bb` (memory estimate,
kernels, prerequisites, boot-check, tests), plus a cleanup commit and this report. No `git stash` was used.

## 1. Changes (`git diff --stat b196f3a`)

```
 docs/CHANGE-REQUESTS.md                   |   1 +
 scripts/boot-check.sh                     |  72 ++++
 superinfer/models/ports/h200.py           |  99 ++++++
 superinfer/server/__main__.py             |  17 +-
 superinfer/server/args.py                 |   6 +
 superinfer/server/dryrun.py               | 574 ++++++++++++++++++++++++++++++
 tests/server/models/test_h200_profiles.py |  54 +++
 tests/server/test_boot_check.py           |  47 +++
 tests/server/test_cli.py                  |  24 ++
 tests/server/test_dry_run.py              | 223 ++++++++++++
 10 files changed, 1112 insertions(+), 5 deletions(-)
```

- `superinfer/server/dryrun.py` (new): `main(argv)` / `run(args, platform)` print the six check lines
  (`config`, `family`, `precision`, `kernels`, `memory`, `prerequisites`), then the breakdown, `MEMORY:`, `MISSING:`
  and `DRY-RUN:` lines. Exit 0 = OK, 2 = config OK with prerequisites missing, 1 = config FAIL.
  `v41_memory` and `port_memory` are the pure arithmetic. `smallest_fitting_ep` searches powers of two.
- `superinfer/server/args.py`: parser only. Adds `--dry-run` and `--platform {sm90,sm100}` (default sm90).
  `ServerArgs` is unchanged.
- `superinfer/server/__main__.py`: parses the namespace once. With `--dry-run` it checks `--engine deepinfer` and then calls
  `sys.exit(dryrun.run(...))` before `build_runtime`.
- `superinfer/models/ports/h200.py`: adds `precision_for(family, checkpoint, platform)`. It also adds
  `native_precision`/`native_kernels`, which are thin wrappers over `deepinfer.platform` for V4.1. Without them `dryrun.py`
  would import deepinfer directly, and `tests/server/test_engine_seam.py` only lets the adapter and ports do that.
  This is logged in `docs/CHANGE-REQUESTS.md`.
- `scripts/boot-check.sh` (new): runs 7 rows (`gate`, `blackbox`, `openapi`, `precision:<3 families>`,
  `fit:deepseek_v4_1@8xH200`) and never stops early. It prints one PASS/FAIL line per row and a `LOCAL-CHECK: PASS|FAIL` line.
  `BOOT_CHECK_GATE` overrides the gate command.

### Precision sources (real config fields)
- GLM-5.3: top-level `quantization_config` = `quant_method fp8, fmt e4m3, activation_scheme dynamic,
  weight_block_size [128,128]`. The BF16 modules are listed in `modules_to_not_convert`. Result: native FP8 with
  128x128 blocks and FP32 block scales (research-glm53 #34), no dequant on load. The indexer is FP8 (research-glm53 #20).
- Kimi-K3: `text_config.quantization_config` = compressed-tensors `mxfp4-pack-quantized`, one `group_0` with
  `num_bits 4, type float, group_size 32, strategy group, symmetric, scale_dtype torch.uint8`. `ignore` lists
  self_attn, shared_experts, the dense MLP, lm_head and vision. Result: `source fp4 (1,32) e8m0`, `expert_dtype bf16`
  (Marlin W4A16, dequant in registers, `mma bf16xbf16`), `dequant_on_load False`.
- Any key that is not in the expected table, or any value that differs from it, raises `ValueError` naming the full
  key path (tested).

## 2. Memory estimate: what is counted, and how it was checked

The arithmetic follows the V4.1 parameter containers (`v4_modules/{mla_attn,moe,hc_blocks,heads,containers,
engram_parameters}.py`), `deepinfer/config.py` (`engram_parallel_size` defaults to dp·cp, and `max_model_len` to 4096) and
`worker/cache_engine.py` (KV/state layout).

- **Cross-check against a meta-device build.** A scratch script stubbed the native packages and PG/PLATFORM. It built
  the real `V41Builder` model on `torch.device("meta")` with CPU torch and summed parameter and `.sf` bytes per
  category at EP8. Every V4.1 component matches it: routed 67.9477+0.0166 GB, MTP routed 1.6987+0.0004, attention 5.1466+0.0012+0.3799+0.0001,
  gates 0.1574+0.0039, norms+mHC 0.1581+0.0119, embed/head 2×1.3238 plus the MTP Markov/projection extras.
  Engram (sm100 build) gives table 24.5767 GB/GPU, which equals `sum(engram_num_embeddings)` padded and split over 8 ranks,
  and projections 0.3147. The script is not checked in because it needs CPU torch and module stubs. The pure function
  is pinned instead by `test_v41_memory_matches_hand_computation_at_ep8`, which writes every term out from config numbers.
- **Lead's hand estimate, corrected.** Routed experts are 40×48×3×5120×2304 = 67.95 GB/GPU in FP8 at EP8 (lead: ≈70).
  FP8 128×128 scales add 0.017 GB. MTP/dspark experts (3 layers × 128 experts, 16 per GPU) add 1.70 GB. The **Engram
  tables** are 24.58 GB/GPU as the lead said, but by default **they are not in HBM**.
  `deepseek.py:476` materializes `is_engram` params on `cpu` unless `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE` is set, and
  `userbuffer.allocate_engram` then uses CPU RDMA storage. Only the FP32 scales are on the GPU: after BOOT-ENG that is one
  per 1×128 block, 0.77 GB/GPU. The dry-run prints the table line with `[not in HBM total]` and counts it in HBM only when
  the env var is set. With it set, the total is 106.53 + 2.69 = 109.2 GB, which still fits 119.85 GB.
- **KV.** With `--max-model-len` unset, DeepInfer uses 4096. The KV is `max_num_seqs × min(max_model_len or 4096,
  max_position_embeddings)` per DP rank. V4.1 stores paged KV only on the kv-source layers (2, 8, 14 at ratio 2 and 20 at ratio 1):
  528 B main + 132 B FP8 index per compressed token, which is 1650 B/token in total. On top of that there are int(1.2·seqs)+1 state slots
  of 3.13 MB each (43 SWA rings of 134×528 B plus 3 compression rings). Ports use the profile KV dtype (bf16) for MLA KV and for
  KDA recurrent+conv state per sequence.
- Not modelled, and stated in the output: activations, CUDA graphs, DeepEP/Engram communication buffers.
- HBM = 141 GB (decimal, `docs/facts-h200.md`). No SM100 capacity fact exists in `docs/`, so `--platform sm100` prints
  `MEMORY: unknown` and lists the missing fact under MISSING. It does not guess.

### Findings worth the lead's attention
- **Kimi-K3 does not fit H200 with DeepInfer's DP-replicated attention.** Its non-expert BF16 weights (KDA 61 GB,
  shared+latent 35 GB, MLA 11 GB, embeddings 4.7 GB) are about 114 GB/GPU. That is before experts (1446 GB/EP) and before
  KDA state (237 MB/seq; 256 seqs = 61 GB). Even at ep 64, weights alone are 136.97 GB/GPU. The vLLM H200 recipe
  (max-num-seqs 5) presumably uses TP. The dry-run reports this under MISSING (exit 2). It does not mark the config as failed.
- GLM-5.3 fits at `--ep 8` (54.5 GB weights + 33.3 GB KV/state at 256 seqs × 4096).
- V4.1 fits at `--ep 8`: 81.96 GB weights + 2.69 GB KV, with 35 GB of headroom for unmodelled buffers.

## 3. Tests (all new) and their failure on the old code

Old code means `main` at `b196f3a` checked out with `git worktree add --detach /tmp/dry-base main` (then removed), with only
the new test files copied in.

```
tests/server/test_dry_run.py::test_v41_memory_matches_hand_computation_at_ep8
tests/server/test_dry_run.py::test_engram_tables_count_in_hbm_only_when_forced_onto_the_gpu
tests/server/test_dry_run.py::test_sm90_fp4_experts_take_twice_the_sm100_bytes
tests/server/test_dry_run.py::test_real_configs_are_config_ok_with_prerequisites_missing[deepseek_v4_1]
tests/server/test_dry_run.py::test_real_configs_are_config_ok_with_prerequisites_missing[glm_5_3]
tests/server/test_dry_run.py::test_real_configs_are_config_ok_with_prerequisites_missing[kimi_k3]
tests/server/test_dry_run.py::test_v41_fits_on_8xh200_and_names_the_dequant_expansion
tests/server/test_dry_run.py::test_kimi_needs_more_than_the_8_gpu_layout
tests/server/test_dry_run.py::test_dry_run_imports_no_kernel_package_and_opens_no_weight
tests/server/test_dry_run.py::test_bad_config_is_config_fail
tests/server/test_dry_run.py::test_family_override_must_match_the_config_architecture
tests/server/test_dry_run.py::test_unknown_quantization_metadata_fails_precision
tests/server/test_dry_run.py::test_dry_run_requires_the_deepinfer_engine
tests/server/test_boot_check.py::test_boot_check_reports_every_row_and_one_verdict
tests/server/test_boot_check.py::test_a_failing_row_is_no_go_and_does_not_stop_the_run
tests/server/test_cli.py::test_dry_run_flags_are_cli_only
tests/server/test_cli.py::test_dry_run_exits_with_its_code_before_building_a_runtime
tests/server/test_cli.py::test_dry_run_rejects_other_engines
tests/server/models/test_h200_profiles.py::test_glm_precision_is_native_fp8_128_blocks_from_the_real_config
tests/server/models/test_h200_profiles.py::test_kimi_precision_keeps_mxfp4_experts_for_w4a16_bf16_mma
tests/server/models/test_h200_profiles.py::test_precision_rejects_unknown_quantization_metadata_by_key[glm_5_3-<lambda>-quantization_config.weight_block_size]
tests/server/models/test_h200_profiles.py::test_precision_rejects_unknown_quantization_metadata_by_key[glm_5_3-<lambda>-quantization_config.new_field]
tests/server/models/test_h200_profiles.py::test_precision_rejects_unknown_quantization_metadata_by_key[glm_5_3-<lambda>-quantization_config.quant_method]
tests/server/models/test_h200_profiles.py::test_precision_rejects_unknown_quantization_metadata_by_key[kimi_k3-<lambda>-group_0.weights.group_size]
tests/server/models/test_h200_profiles.py::test_precision_rejects_unknown_quantization_metadata_by_key[kimi_k3-<lambda>-quantization_config.ignore]
tests/server/models/test_h200_profiles.py::test_precision_rejects_unknown_quantization_metadata_by_key[kimi_k3-<lambda>-quantization_config.kv_cache_scheme]
tests/server/models/test_h200_profiles.py::test_precision_is_sm90_only_and_port_owned
```

Failure lines on the old code:
- `tests/server/test_dry_run.py` (all 13): `E   ImportError: cannot import name 'dryrun' from 'superinfer.server'`
  (and, with the new `h200.py` copied in, the same error).
- `test_boot_check.py::*`: `E       assert [] == ['gate', 'bla...kimi_k3', ...]` / `KeyError: 'gate'` (no script).
- `test_cli.py::test_dry_run_flags_are_cli_only`: `AttributeError: 'Namespace' object has no attribute 'dry_run'`.
- `test_cli.py::test_dry_run_exits_with_its_code_before_building_a_runtime`: `IndexError: list index out of range` (no stdout;
  argparse rejected `--dry-run`).
- `test_cli.py::test_dry_run_rejects_other_engines`: `AssertionError: assert '--dry-run is only valid with --engine deepinfer' in
  '... error: unrecognized arguments: --dry-run'`.
- `test_h200_profiles.py` precision tests (9): `ImportError: cannot import name 'precision_for' from 'superinfer.models.ports.h200'`.
- Total on old code: `14 failed, 16 passed` for the three non-dry-run files, plus a collection error for `test_dry_run.py`.

The import-free property is enforced by `test_dry_run_imports_no_kernel_package_and_opens_no_weight`. A `sys.meta_path`
blocker pretends torch/triton/cuda/deep_gemm/flash_mla/deep_ep/tile_kernels/tilelang/deep_select/flashinfer/vllm/pynvml exist,
so `find_spec` succeeds, but it fails and records any real import. `open`/`io.open`/`os.open` are patched to fail on
`*.safetensors`. The fake checkpoint contains such a file. Result: no import, no open, `MISSING: none`, exit 0.

## 4. Acceptance output (real, post-merge)

Gate (`PYTHON=/home/ckl/projects/superinfer/.venv/bin/python bash scripts/gate.sh`), tail:
```
-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
806 passed, 81 skipped, 1 warning in 39.87s
exit=0
```

### Dry-run, `deepseek_v4_1 --platform sm90`
```
OK config: tests/server/models/checkpoints/deepseek_v4_1/config.json sha256=8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879
OK family: deepseek_v4_1 (architecture DeepseekV41ForCausalLM)
OK precision: experts=fp8 (dequant-on-load from fp4), block=128x128, granularity=128, scales=fp32 (checkpoint ue8m0), index=fp8, mma=fp8xfp8, main_kv=fp8
OK kernels: 8 roles: attention=torch_sparse_attention, moe=m_grouped_fp8_fp4_gemm_nt_contiguous, gate=bf16_gemm_nt+moe_topk_gate, mhc=tile_kernels.mhc, index=fp8_fp4_mqa_logits(non-MX), candidate_index=torch_candidate_mqa_logits, decode_index=fp8_fp4_paged_mqa_logits|torch_candidate_mqa_logits, absorb_einsum=torch_bf16_einsum
OK memory: estimated from config fields for dp=1 ep=1 cp=1 (1 GPUs, max_num_seqs=256)
  routed experts: 543.71 GB/GPU — 40 layers x 384/384 experts x 3x5120x2304, fp8 (dequant-on-load from fp4)
  MTP/dspark routed experts: 13.59 GB/GPU — 3 layers x 128/128 experts, fp8
  shared experts: 1.52 GB/GPU — 43 layers x 1 x 3x5120x2304, fp8
  router gates: 0.16 GB/GPU — bf16 Wgate + fp32 biases
  attention: 5.53 GB/GPU — 43 layers, fp8 projections + bf16 compressor/indexer
  norms + mHC: 0.17 GB/GPU — 43 blocks, hc_mult=4
  embeddings + heads: 2.86 GB/GPU — vocab 129280 x 5120 embed + head, bf16; MTP tied
  Engram tables: 196.61 GB/GPU — 2 layers x ~384,006,400 rows/GPU x 256 fp8 over 1 ranks; host RDMA storage, not HBM [not in HBM total]
  Engram scales: 6.14 GB/GPU — fp32, one per 1x128 block, on GPU
  Engram projections: 0.31 GB/GPU — fp8 6144x25600 per layer
  vision tower + projector: 0.97 GB/GPU — 32 ViT blocks, bf16
  KV + state: 2.69 GB/GPU — 256 seqs x 4096 tokens x 1650 B/token (fp8 main KV) + 308 state slots x 3.13 MB
  note: activations, CUDA graphs and DeepEP/Engram communication buffers are not modelled
MEMORY: exceeds — weights 574.98 GB/GPU, kv 2.69 GB/GPU, budget 119.85 GB/GPU (0.85 × 141 GB, 1 GPUs)
FAIL prerequisites: 12 missing
MISSING: HBM: 577.67 GB/GPU exceeds 119.85 GB/GPU at 1 GPUs (smallest fitting --ep is 8); *.safetensors in tests/server/models/checkpoints/deepseek_v4_1; model.safetensors.index.json; tokenizer.json; python package torch; python package deep_gemm; python package flash_mla; python package deep_ep; python package tile_kernels; python package tilelang; python package deep_select; GPUs: layout has 1, deepseek_v4_1 needs ≥ 8
DRY-RUN: CONFIG OK
exit=2
```

### Dry-run, `deepseek_v4_1 --ep 8 --platform sm90`
```
OK config: tests/server/models/checkpoints/deepseek_v4_1/config.json sha256=8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879
OK family: deepseek_v4_1 (architecture DeepseekV41ForCausalLM)
OK precision: experts=fp8 (dequant-on-load from fp4), block=128x128, granularity=128, scales=fp32 (checkpoint ue8m0), index=fp8, mma=fp8xfp8, main_kv=fp8
OK kernels: 8 roles: attention=torch_sparse_attention, moe=m_grouped_fp8_fp4_gemm_nt_contiguous, gate=bf16_gemm_nt+moe_topk_gate, mhc=tile_kernels.mhc, index=fp8_fp4_mqa_logits(non-MX), candidate_index=torch_candidate_mqa_logits, decode_index=fp8_fp4_paged_mqa_logits|torch_candidate_mqa_logits, absorb_einsum=torch_bf16_einsum
OK memory: estimated from config fields for dp=8 ep=8 cp=1 (8 GPUs, max_num_seqs=256)
  routed experts: 67.96 GB/GPU — 40 layers x 48/384 experts x 3x5120x2304, fp8 (dequant-on-load from fp4)
  MTP/dspark routed experts: 1.70 GB/GPU — 3 layers x 16/128 experts, fp8
  shared experts: 1.52 GB/GPU — 43 layers x 1 x 3x5120x2304, fp8
  router gates: 0.16 GB/GPU — bf16 Wgate + fp32 biases
  attention: 5.53 GB/GPU — 43 layers, fp8 projections + bf16 compressor/indexer
  norms + mHC: 0.17 GB/GPU — 43 blocks, hc_mult=4
  embeddings + heads: 2.86 GB/GPU — vocab 129280 x 5120 embed + head, bf16; MTP tied
  Engram tables: 24.58 GB/GPU — 2 layers x ~48,000,800 rows/GPU x 256 fp8 over 8 ranks; host RDMA storage, not HBM [not in HBM total]
  Engram scales: 0.77 GB/GPU — fp32, one per 1x128 block, on GPU
  Engram projections: 0.31 GB/GPU — fp8 6144x25600 per layer
  vision tower + projector: 0.97 GB/GPU — 32 ViT blocks, bf16
  KV + state: 2.69 GB/GPU — 256 seqs x 4096 tokens x 1650 B/token (fp8 main KV) + 308 state slots x 3.13 MB
  note: activations, CUDA graphs and DeepEP/Engram communication buffers are not modelled
MEMORY: fits — weights 81.96 GB/GPU, kv 2.69 GB/GPU, budget 119.85 GB/GPU (0.85 × 141 GB, 8 GPUs)
FAIL prerequisites: 10 missing
MISSING: *.safetensors in tests/server/models/checkpoints/deepseek_v4_1; model.safetensors.index.json; tokenizer.json; python package torch; python package deep_gemm; python package flash_mla; python package deep_ep; python package tile_kernels; python package tilelang; python package deep_select
DRY-RUN: CONFIG OK
exit=2
```

### Dry-run, `glm_5_3 --platform sm90`
```
OK config: tests/server/models/checkpoints/glm_5_3/config.json sha256=bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f
OK family: glm_5_3 (architecture Glm5NextForConditionalGeneration)
OK precision: experts=fp8 (stored fp8), block=128x128, granularity=128, scales=float32 (checkpoint float32), index=fp8, mma=fp8xfp8
OK kernels: 15 roles: flash_kda.prefill=flashkda_prefill|chunk_kda_with_fused_gate, kda.decode=fused_kda_decode|fused_recurrent_kda, causal_conv1d=causal_conv1d, fla.fused_rms_norm_gated=fused_rms_norm_gated, kda.state_checkpoint=kda_checkpoint, flashinfer.mla_sparse_sm90=flashinfer_mla_sparse_sm90, deep_gemm.fp8_paged_mqa_logits=fp8_paged_mqa_logits|triton_sparse_indexer, indexer.topk=indexer_topk|flashinfer_topk, glm5.kpool_compress=kpool_compress, moe.triton_cutlass_fp8=triton_cutlass_moe|triton_fused_moe, moe.grouped_topk_sigmoid=grouped_topk_sigmoid|fused_topk_bias_router, moe.ep_dispatch=deepep_dispatch_combine|tp_no_dp_ep, fp8.scaled_mm_blockwise=scaled_mm_blockwise_sm90_fp8|deepgemm_fp8_gemm_nt, fp8.per_token_group_quant=per_token_group_quant, mhc.tilelang=mhc_tilelang|mhc_triton
OK memory: estimated from config fields for dp=1 ep=1 cp=1 (1 GPUs, max_num_seqs=256)
  routed experts: 311.73 GB/GPU — 43 layers x 288/288 experts x 3x4096x2048, fp8
  shared experts + routers: 1.18 GB/GPU — 43 layers x 1 shared
  dense MLP: 0.45 GB/GPU — 3 layers x 3x4096x12288
  KDA attention: 9.37 GB/GPU — 34 layers, 64x128, bf16
  MLA attention: 1.78 GB/GPU — 12 layers incl. MTP, + indexer
  norms + residual mixing: 0.15 GB/GPU — 46 blocks, mhc
  embeddings + heads: 2.60 GB/GPU — vocab 154880 x 4096, bf16
  KV + state: 33.27 GB/GPU — 256 seqs x 4096 tokens x 12684 B/token (bfloat16 MLA KV) + 256 x 78.0 MB KDA state
  note: port estimate: no runtime factory yet; activations and communication buffers are not modelled
  note: vision tower excluded: the port is text-only
MEMORY: exceeds — weights 327.26 GB/GPU, kv 33.27 GB/GPU, budget 119.85 GB/GPU (0.85 × 141 GB, 1 GPUs)
FAIL prerequisites: 13 missing
MISSING: HBM: 360.53 GB/GPU exceeds 119.85 GB/GPU at 1 GPUs (smallest fitting --ep is 8); *.safetensors in tests/server/models/checkpoints/glm_5_3; model.safetensors.index.json; tokenizer.json; python package torch; python package deep_gemm; python package flash_mla; python package deep_ep; python package tile_kernels; python package tilelang; python package deep_select; glm_5_3 runtime factory (superinfer/models/ports/worker.py; engine_architecture is None); GPUs: layout has 1, glm_5_3 needs ≥ 8
DRY-RUN: CONFIG OK
exit=2
```

### Dry-run, `kimi_k3 --platform sm90`
```
OK config: tests/server/models/checkpoints/kimi_k3/config.json sha256=9710e121a58d03ac92c8d6da287a19541994319afbbe6d6202af001ffd379213
OK family: kimi_k3 (architecture KimiK3ForConditionalGeneration)
OK precision: experts=bf16 (stored fp4), block=1x32, granularity=32, scales=e8m0 (checkpoint e8m0), index=none, mma=bf16xbf16
OK kernels: 13 roles: moe.marlin_mxfp4=marlin_mxfp4_w4a16, kimi_k3.attn_res=attn_res_triton, flash_kda.prefill_k3=flash_kda_prefill|fla_chunk_kda, kda.decode_k3=fused_kda_decode|fla_fused_recurrent_kda, flash_mla.dense_nope_576=flashmla_dense_nope_576, kimi_k3.mla_kv_insert=fused_kimi_k3_mla_kv_insert, causal_conv1d_k3=causal_conv1d|fla_causal_conv1d, act.situ_and_mul=situ_and_mul, kimi_k3.latent_moe=latent_moe_allreduce_overlap, moe.grouped_topk_sigmoid_k3=grouped_topk_sigmoid, moe.ep_dispatch_k3=moonep_dispatch_combine|deepep_dispatch_combine, fla.fused_rms_norm_gated_k3=fused_rms_norm_gated, kimi_k3.low_latency_proj=kimi_k3_projections_sm90|torch_mm
OK memory: estimated from config fields for dp=1 ep=1 cp=1 (1 GPUs, max_num_seqs=256)
  routed experts: 1446.46 GB/GPU — 92 layers x 896/896 experts x 3x3584x3072, fp4
  shared experts + routers: 34.95 GB/GPU — 92 layers x 2 shared, latent down/up
  dense MLP: 1.45 GB/GPU — 1 layers x 3x7168x33792
  KDA attention: 61.24 GB/GPU — 69 layers, 96x128, bf16
  MLA attention: 11.15 GB/GPU — 24 layers
  norms + residual mixing: 0.01 GB/GPU — 93 blocks, attn_res
  embeddings + heads: 4.70 GB/GPU — vocab 163840 x 7168, bf16
  vision tower + projector: 0.89 GB/GPU — 27 blocks, bf16 (approximate)
  KV + state: 89.77 GB/GPU — 256 seqs x 4096 tokens x 27648 B/token (bfloat16 MLA KV) + 256 x 237.4 MB KDA state
  note: port estimate: no runtime factory yet; activations and communication buffers are not modelled
MEMORY: exceeds — weights 1560.83 GB/GPU, kv 89.77 GB/GPU, budget 119.85 GB/GPU (0.85 × 141 GB, 1 GPUs)
FAIL prerequisites: 13 missing
MISSING: HBM: 1650.60 GB/GPU exceeds 119.85 GB/GPU at 1 GPUs (no --ep up to 64 fits: at ep 64 weights alone are 136.97 GB/GPU, replicated on every DP rank); *.safetensors in tests/server/models/checkpoints/kimi_k3; model.safetensors.index.json; tokenizer.json; python package torch; python package deep_gemm; python package flash_mla; python package deep_ep; python package tile_kernels; python package tilelang; python package deep_select; kimi_k3 runtime factory (superinfer/models/ports/worker.py; engine_architecture is None); GPUs: layout has 1, kimi_k3 needs ≥ 16
DRY-RUN: CONFIG OK
exit=2
```

Before the merge of `b196f3a` (Engram refusal still present), V4.1 printed
`FAIL precision: MissingCapability: sm90 lacks capability 'fp4_mma': SM90 Engram weight conversion is unsupported; use an
Engram-free checkpoint or SM100` and `DRY-RUN: CONFIG FAIL — precision` (exit 1). The final code skips kernels/memory when
precision fails instead of substituting a platform-default precision.

### `PYTHON=/home/ckl/projects/superinfer/.venv/bin/python bash scripts/boot-check.sh`
```
== gate
  /home/ckl/projects/superinfer/.venv/lib/python3.12/site-packages/starlette/testclient.py:45: DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.
    _PortalFactoryType = Callable[[], AbstractContextManager[anyio.abc.BlockingPortal]]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
806 passed, 81 skipped, 1 warning in 40.79s
== blackbox
PASS POST /generate 400 malformed json
PASS POST /requests/{request_id}/abort 404 unknown id
PASS POST /requests/{request_id}/abort 200 live request
PASS POST /cache/flush 200 idle
blackbox: 14 passed, 0 failed
== openapi
openapi: OK (8 paths, 32 schemas)
== precision:deepseek_v4_1
OK precision: experts=fp8 (dequant-on-load from fp4), block=128x128, granularity=128, scales=fp32 (checkpoint ue8m0), index=fp8, mma=fp8xfp8, main_kv=fp8
MISSING: HBM: 577.67 GB/GPU exceeds 119.85 GB/GPU at 1 GPUs (smallest fitting --ep is 8); *.safetensors in tests/server/models/checkpoints/deepseek_v4_1; model.safetensors.index.json; tokenizer.json; python package torch; python package deep_gemm; python package flash_mla; python package deep_ep; python package tile_kernels; python package tilelang; python package deep_select; GPUs: layout has 1, deepseek_v4_1 needs ≥ 8
DRY-RUN: CONFIG OK
== precision:glm_5_3
OK precision: experts=fp8 (stored fp8), block=128x128, granularity=128, scales=float32 (checkpoint float32), index=fp8, mma=fp8xfp8
MISSING: HBM: 360.53 GB/GPU exceeds 119.85 GB/GPU at 1 GPUs (smallest fitting --ep is 8); *.safetensors in tests/server/models/checkpoints/glm_5_3; model.safetensors.index.json; tokenizer.json; python package torch; python package deep_gemm; python package flash_mla; python package deep_ep; python package tile_kernels; python package tilelang; python package deep_select; glm_5_3 runtime factory (superinfer/models/ports/worker.py; engine_architecture is None); GPUs: layout has 1, glm_5_3 needs ≥ 8
DRY-RUN: CONFIG OK
== precision:kimi_k3
OK precision: experts=bf16 (stored fp4), block=1x32, granularity=32, scales=e8m0 (checkpoint e8m0), index=none, mma=bf16xbf16
MISSING: HBM: 1650.60 GB/GPU exceeds 119.85 GB/GPU at 1 GPUs (no --ep up to 64 fits: at ep 64 weights alone are 136.97 GB/GPU, replicated on every DP rank); *.safetensors in tests/server/models/checkpoints/kimi_k3; model.safetensors.index.json; tokenizer.json; python package torch; python package deep_gemm; python package flash_mla; python package deep_ep; python package tile_kernels; python package tilelang; python package deep_select; kimi_k3 runtime factory (superinfer/models/ports/worker.py; engine_architecture is None); GPUs: layout has 1, kimi_k3 needs ≥ 16
DRY-RUN: CONFIG OK
== fit:deepseek_v4_1@8xH200
MEMORY: fits — weights 81.96 GB/GPU, kv 2.69 GB/GPU, budget 119.85 GB/GPU (0.85 × 141 GB, 8 GPUs)

PASS gate
PASS blackbox
PASS openapi
PASS precision:deepseek_v4_1
PASS precision:glm_5_3
PASS precision:kimi_k3
PASS fit:deepseek_v4_1@8xH200
LOCAL-CHECK: PASS — 7/7 checks passed
exit=0
```

The last line was printed under the old verdict word; after the DOCNUM rename the script prints
`LOCAL-CHECK: PASS` for the same 7/7 (`docs/vocabulary.md`).

## 5. Not done / needs
- No hardware claims: every number above is arithmetic from config.json and the containers. All of it is unverified on H200.
  The memory estimate needs one real `--ep 8` load on 8×H200 to compare against `torch.cuda.memory_allocated()` after
  weights, before the KV pool is sized.
- Activations and DeepEP/Engram communication buffers are not modelled. Host RAM for the CPU-resident Engram tables
  (about 197 GB per node, pinned for RDMA) is not checked.
- The GLM/Kimi estimates follow the checkpoints' tensor lists and research docs, because no port runtime exists. The
  Kimi vision tower is approximate. The GLM MTP layer is assumed to share the embedding and lm_head.
- `--platform sm100` has no HBM fact in `docs/`. Port precision is sm90-only by design.
- `docs/CHANGE-REQUESTS.md`: lead may move the two `native_*` wrappers into `dryrun.py` by allowlisting it in
  `tests/server/test_engine_seam.py`.

## 6. Re-run after merging main at 529b0eb (commit 30bf733)

The only conflict was in `docs/CHANGE-REQUESTS.md`, and I kept both sides. Nothing on this branch imports deepinfer at module level:
`dryrun.py` has no deepinfer import, and `h200.py` imports it inside function bodies only. Gate tail: `827 passed, 90 skipped, 1 warning`
(exit 0). Boot-check: 7/7 checks passed (exit 0). The dry-run outputs above are byte-identical after the merge.
