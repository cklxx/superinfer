# What vLLM v0.32.0 runs for the V4.1 routed experts on H200

Scope: one TP4 rank, DeepSeek-V4.1-Flash (fp4 experts), the baseline launch in
`/data/tmp/ix/node/run-ix.sh` (no `VLLM_HUMMING_*` env, `moe_backend=auto`).
vLLM refs are paths in this tree. Humming refs are relative to
`humming-0.1.17/wheel/humming/` (PyPI wheel, sha256-verified, at
`/data/tmp/kdeps/pkgs/humming-0.1.17/`; byte-identical to the image's installed copy, checked by
the coordinator 2026-10-29).

Labels: CODE = read from source; LOG = baseline `/data/tmp/ix/ours/serve.log`;
MEASURED = run on an H200; MODEL = computed, not measured on an H200.

## Summary

| Question | Answer | Label |
| --- | --- | --- |
| Backend / class | `HUMMING` Mxfp4 backend, `HummingIndexedExperts` | LOG 48-49, CODE |
| Activation format | BF16, no input quantization (W4A16) | CODE |
| Weights | FP4 e2m1 + E8M0 per 32 along K, dequantized to bf16 in software | CODE |
| Padding | W13 N 1152 → 1280, W2 K 576 → 640; the pad is streamed from HBM | CODE |
| MMA | WGMMA, RS form: dequantized weights in registers, activations from smem | MEASURED (config), CODE |
| Tile at M = 36 | W13 8 × 128 × 128, 3 CTAs/SM; W2 8 × 256 × 128, 2 CTAs/SM; 4 stages, no stream-K | MEASURED |
| SwiGLU | clamped SiLU, limit 10, in a separate Humming `process_input` kernel | CODE |
| Router weights | applied after W2, fp32 sum in `moe_fused_mul_sum` | CODE |
| Launches per layer (experts only) | 6 | CODE |
| Weight bytes, 21 experts | 109.7 MB padded → 22.8 µs at 4.8 TB/s | MODEL |

## 1. Selection

- `models/deepseek_v41/quant_config.py:251-261`: fp4 experts get
  `Mxfp4MoEMethod(layer.moe_config)` with no `activation_key`.
- `fused_moe/oracle/mxfp4.py:425-449`: on SM90 the candidates are TRTLLM, DeepGEMM
  FP4, Marlin and Humming. `prioritize_humming` (`quantization/utils/humming/priority.py:26-48`)
  moves Humming ahead of Marlin. The first two do not support SM90, so Humming wins (LOG 49).
- `fused_moe/oracle/mxfp4.py:258-269` lists the Humming classes.
  `fused_humming_moe.py:109-123` picks `indexed` when EP is off (LOG 48), so the
  class is `HummingIndexedExperts`.
- Prepare/finalize: `MoEPrepareAndFinalizeNoDPEPModular` (LOG 144). Input quant is
  deferred (`prepare_finalize/no_dp_ep.py:21-22`), so no kernel runs. Finalize is
  `TopKWeightAndReduceNoOP`, which skips the copy when the caller's output buffer
  is aliased (`modular_kernel.py:1303-1322`).

## 2. Activation format: BF16

- `quantization/mxfp4.py:547` defaults `activation_key=None`; `:831` passes it on.
- `fused_moe/oracle/mxfp4.py:1547-1558`: with no key and no
  `VLLM_HUMMING_INPUT_QUANT_CONFIG`, `input_schema=None`.
- `quantization/utils/humming/moe.py:570-582` then builds
  `HummingInputSchema.from_config({})`, so `a_dtype=None`.
  `quantization/utils/humming/schema.py:336-341` returns it unchanged.
- Humming `transform.py:44,70`: `a_dtype = input a_dtype or param dtype` = bf16.
  `c_dtype` = bf16 too (`:75`).
- `fused_humming_moe.py:219-237` → Humming `forward.py:86-92`: nothing to
  quantize, so no kernel runs before W13. W13 reads `hidden_states` (bf16
  `[tokens, 5120]`) directly.

## 3. Weight layout after `convert_to_humming_moe_kernel_format`

Path: `fused_moe/oracle/mxfp4.py:1554` → `quantization/utils/humming/moe.py:516-625`,
per sublayer `_process_single_sublayer` (`:427-513`).

1. Checkpoint → Humming schema: Humming `schema/mxfp4.py:53-78`. The weight is a
   uint8 pair-packed e2m1 viewed as int32; the scale is uint8 viewed as
   `float8_e8m0fnu`, group 32 along K.
2. Padding: `quantization/utils/humming/moe.py:411-412` (`pad_n_to_multiple=256`,
   `pad_k_to_multiple=128`); Humming `transform.py:34-35,76-79`.

   | Sublayer | N × K logical | N × K stored | pad |
   | --- | --- | --- | --- |
   | W13 (gate rows 0..575, up rows 576..1151) | 1152 × 5120 | 1280 × 5120 | 128 zero rows of N |
   | W2 | 5120 × 576 | 5120 × 640 | 64 zero columns of K |

   Pad weights are zeros. Pad scales are 1 (`transform.py:204`).
3. Derived LayerConfig flags for a = bf16, b = e2m1, bs = e8m0, SM90 (from the
   script below, cross-checked against `config/config.py`):
   - `use_fused_e8m0_scale=False`: only for fp8/int8 activations, `:369-377`.
   - `use_block_scaled_mma=False` and `use_raw_weight=False`: UMMA/MXMMA only, `:152-185`.
   - `use_native_dequant=False`: SM9x is excluded at `:195-198`.
   - `should_apply_bs_on_c=False`: the scale is applied to B before the MMA, `:480-488`.
4. Weight repack: Humming `transform.py:411-424` → `ops.repack_weight`
   (`include/humming/kernel/process.cuh:130-225`). It works on 64 × 64 (n, k)
   tiles per expert. For 16-bit activations the 4-bit codes are laid out in MMA
   fragment order (comment at `process.cuh:190-203`), with `interleave_mode=3`
   (`transform.py:607`) for register-level FP4 → bf16 conversion. The WGMMA
   path swaps two registers per fragment into RS order after dequant
   (`mma/wgmma.cuh:114-118`).
5. Scale transform: `transform.py:626-646` → `transform_humming_weight_scale`
   (`:477-527`). The scale is transposed to `[E, K/32, N]` uint8 e8m0, and N is
   permuted within each 64-wide group (`[0,8,…,56,1,9,…]`). For bf16 output the
   scales are not repacked to e5m0 (`:626-629` only applies to fp16).

Resulting layout (`moe_gemm.cu` reads it; `moe_gemm_bench.py --ours` checks the
output against the fp32 reference): weights are
int32 `[E][K/16][N/64][lane][4]`, one m16n8k16 A fragment per word, nibble p
(p = 2 x row half + k half) the lower-k element and nibble p + 4 the upper;
scales are e8m0 `[E][K/32][N]`. A second copy in our own layout would cost
about 1.8 GB per layer per rank, so `moe_gemm.cu` reads these tensors in place
(`mxfp4_tile.cuh`). The bench must still build the Humming tensors through
vLLM's own conversion.

## 4. Kernel config Humming picks (MEASURED)

`superinfer/kernels/moe_gemm/humming_config.py` builds both LayerConfigs exactly
as above and calls Humming's `get_heuristics_config(..., gemm_type=INDEXED)`,
the call vLLM makes at `fused_humming_moe.py:157-179`. It then selects the
interval the way `prepare_humming_moe_kwargs` (`:694-707`) and the launcher
(`csrc/launcher/launcher.cpp:95`) do.

The table below is MEASURED: the script ran on a real H200 inside the pinned
image (`/data/tmp/ix/node2/humming_config.h200.json`, coordinator run
2026-10-29). Off-node, `--fake-h200` substitutes an H200 device profile and
reproduces that JSON exactly (all 6 picks and both layer configs). It stops with
an error if Humming does not resolve `Sm90Heuristics`.

`rows` is `valid_shape_m`, which vLLM computes as tokens × top-k
(`fused_humming_moe.py:280-293`: `topk_ids.size(0) * topk_ids.size(1)` with no
DP metadata, scaled by local/global experts = 384/384 at TP). The verify step
at c1 k5 is 6 tokens × 6, so **M = 36**. MRV2 rounds uniform-decode graph sizes
up to a multiple of 6 (`v1/worker/gpu/cudagraph_utils.py:318`), so no 8-token
padding applies.

| Rows M | Sublayer | Interval | block (M,N,K) | warp | stages | CTAs/SM | stream-K |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6 | W13 | (0, 8] | 8,128,256 | 8,32,64 | 4 | 1 | yes |
| 12 | W13 | (8, 24] | 8,128,128 | 8,32,64 | 4 | 2 | no |
| 36 | W13 | (24, 56] | 8,128,128 | 8,32,64 | 4 | 3 | no |
| 6 | W2 | (4, 8] | 8,128,128 | 8,32,64 | 4 | 3 | no |
| 12, 36 | W2 | (8, 2336] | 8,256,128 | 8,64,64 | 4 | 2 | no |

All entries are `mma_type=wgmma`, with cp.async loads (no TMA for A/C/scales:
`tune/__init__.py:84-89` disables it for indexed GEMMs) and
`use_block_scaled_mma=False`.

How WGMMA is used (CODE, `mma/wgmma.cuh:126-179`): RS form. The FP4 weights are
dequantized to bf16 in registers and passed as the register operand (`:174`).
The activation tile comes from shared memory through a descriptor. So the 64-row
WGMMA side is weight N and the token rows sit on WGMMA's N side, which is why
block M is 8.

Grid and work split (CODE; counts are MODEL arithmetic):

- Grid: the picks set no `num_sms`, so the launcher uses the device SM count
  (`launcher.cpp:102-113`). `gridDimX = num_ctas_per_sm × 132`
  (`launcher.cpp:150,225`): 396 CTAs for W13 and 264 for W2 at M = 36.
- Row blocks: `moe_align_block_size` pads every expert to an 8-row block
  (`moe_align_block_size.py:137-160`, block = W13 `block_shape[0]`). With ≤ 6
  rows per expert, `m_blocks` = distinct experts D (`scheduler.cuh:151-153`).
  W2's block M is also 8, so there is no second align
  (`fused_humming_moe.py:739-756`).
- W13 at M = 36: D × 10 N-tiles (1280 / 128), each over the full 40 K-blocks,
  data-parallel. At D = 21 that is 210 tiles on 396 CTAs, so each busy CTA
  streams one 128 × 5120 FP4 tile and 186 CTAs have no work.
- W2 at M = 36: D × 20 N-tiles (5120 / 256) over 5 K-blocks. At D = 21 that is
  420 tiles on 264 CTAs = 1.59 rounds; at D = 36, 2.73 rounds.
- Each expert's weight tile is read once per step: one M-block per expert.
- B loads index the padded `ProblemShape::N`/`K` with no pad predicate
  (`include/humming/memory/g2s_loader/loader_b.cuh:153,193-200`). Only A is
  K-predicated (`loader_a.cuh:141-176`), and the epilogue masks pad columns
  (`epilogue/gmem_writer.cuh:161`). So the pad is streamed.

Correction: the first version of this PR showed `mma.sync` 16 × 256 × 128 on 66
CTAs. That came from a `--fake-h200` bug: Humming read the local RTX 4070 Ti
(Sm89Heuristics, 66 SMs) because `humming.device` binds the device-info getter
by name. Fixed in the script.

## 5. SwiGLU, routing weights, rounding

- V4.1 config: `hidden_act=silu`, `swiglu_limit=10.0`
  (`/data/tmp/ix/config.json:35-36`). `Mxfp4MoEMethod.get_fused_moe_quant_config`
  takes `swiglu_limit` from the layer with no alpha/beta (`quantization/mxfp4.py:1038-1083`).
  `ApplyMoEActivationConfig.from_configs` yields limit 10, alpha 1, beta 0
  (`fused_moe/activation.py:175-195`).
- `quantization/utils/humming/activation.py:96-125`: SILU with a clamp uses the
  `_CLAMPED_SILU_IMPL` body (`:20-25`) with `binary_split` (gate = first 576
  columns, up = last 576):
  `out = silu(min(gate, 10)) * clamp(up, -10, 10)` in fp32.
- Order of operations (`fused_humming_moe.py:805-854`):
  1. W13 writes bf16 `gate_up_output [36, 1152]`. Row = token × 6 + slot
     (`gmem_writer.cuh:84`).
  2. Humming `process_input` reads it, applies the activation, and writes bf16
     `[36, 576]`.
  3. W2 (`top_k=1`) writes bf16 `down_output [36, 5120]`.
  4. `moe_fused_mul_sum` computes the fp32 router-weighted sum over the 6 slots
     and writes bf16 `[6, 5120]`.
- Router weights never enter the GEMMs (`apply_router_weight_on_input` is
  asserted False at `:787`).
- The shared expert, the add and the TP all-reduce come after, outside the
  experts module. si-moe owns those.

## 6. Launches per MoE layer, experts module only (CODE)

| # | Kernel | Source |
| --- | --- | --- |
| 1-2 | `moe_align_block_size_kernel` + `count_and_sort_expert_tokens_kernel` | `csrc/moe/moe_align_sum_kernels.cu:719,757,778` (the small-batch single-kernel path needs ≤ 64 experts; we have 384) |
| 3 | Humming GEMM W13 | `fused_humming_moe.py:812` |
| 4 | Humming `process_input` (clamped SiLU) | `fused_humming_moe.py:822` |
| 5 | Humming GEMM W2 | `fused_humming_moe.py:830` |
| 6 | `moe_fused_mul_sum` (Triton) | `fused_humming_moe.py:847` |

Not counted here: router GEMM + top-k, shared expert, residual add, all-reduce.

## 7. Weight-bandwidth floor (MODEL)

Per expert per rank, computed in Python from the shapes above:

| | W13 | W2 | Total |
| --- | --- | --- | --- |
| Brief (FP4 only, logical) | 2,949,120 B | 1,474,560 B | 4,423,680 B |
| + E8M0 scales, logical | 3,133,440 B | 1,566,720 B | 4,700,160 B |
| + Humming padding (streamed) | 3,481,600 B | 1,740,800 B | 5,222,400 B (×1.111) |

At the brief's 4.8 TB/s:

| Distinct experts D | Brief | Logical + scales | Humming as stored |
| --- | --- | --- | --- |
| 21 | 19.4 µs | 20.6 µs | 22.8 µs |
| 36 (all slots distinct) | 33.2 µs | 35.3 µs | 39.2 µs |

The brief's 19 µs ignores the scales (+6%) and Humming's padding (+11%).
Humming's floor at 21 experts is 22.8 µs. A kernel that skips the pad and reads
the scales has a 20.6 µs floor. 4.8 TB/s is the H200 peak; sustained HBM reads
are lower, so both floors are optimistic.

D = 21 comes from the old MPK runs (R6 verify ≈ 21.4 distinct). It is not
measured on vLLM. If routing were independent across the 36 slots, D would be
34.4 (MODEL: 384 × (1 − (383/384)^36)). The bench therefore covers both ends.

## Not verified

- The tile table is MEASURED on an H200. Launch count and kernel timings are
  not; they come from code until the coordinator's nsys profile lands.
- The `--fake-h200` profile's L2/clock values are assumptions. They match the
  real H200 picks for these two layers only; other shapes are unchecked.
- The DSpark drafter's MoE layers (128 experts, top-3) are not traced here.
- Whether finalize aliases or copies depends on the caller's output buffer. That
  needs an nsys/profiler trace on the node.
