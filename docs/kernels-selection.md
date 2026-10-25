# SM90 kernel selection: ordered options and the call facts that choose

This covers every role that has more than one viable SM90 option in `docs/kernels-ranking.md`.
For each role it gives the options in order, the call facts (`M`, batch, context, EP size, ...)
that should pick between them, and the `when:` rows in the schema `deepinfer/kernels.toml` already
supports. Resolution keeps the options whose `platforms` contain the platform and whose precision
keys match, then takes the first whose call facts match (`deepinfer/platform.py:70-84`). A `when`
key must be a `Precision` field or a fact the role declares in `facts` (`platform.py:199-201`).
Values are lists, so a threshold is written as a bucket the caller computes.

Documentation only: `kernels.toml` is unchanged. The snippets are proposals; each one is quoted
with the evidence section in `docs/kernels-ranking.md` that motivates it.

## Facts callers produce today

| Fact | Produced by | Roles |
|---|---|---|
| `mma` | `deepinfer/model_executor/models/v4_modules/mlp.py:189` | `deepseek_v4_1.moe` |
| `within_nvl` | `mlp.py:189` (`PG.is_within_nvl_domain`) | `deepseek_v4_1.moe` |
| `page_size` | `deepinfer/model_executor/models/v4_modules/index_attn.py:477,525` | `deepseek_v4_1.decode_index` |
| `candidates` | `index_attn.py:477,525` | `deepseek_v4_1.decode_index` |
| `expert_parallel` | `superinfer/models/ports/h200.py:54` (`profile_for`) | GLM `moe.*`, `moe.ep_dispatch` |

## Facts no caller produces today

| Fact | Values | Who would produce it | Needed by |
|---|---|---|---|
| `phase` | `"prefill"`, `"decode"` | the EP layer per forward | GLM `moe.ep_dispatch` |
| `candidate_dense_ok` | `true`, `false` | indexer: `max_kv_len * 132 <= candidate_width * 2304` (ranking §E4) | `deepseek_v4_1.candidate_index`, `deepseek_v4_1.decode_index` |
| `spec_tokens` | `0`, `">0"` | the KDA layer, from the spec-decode metadata | GLM `kda.decode`, Kimi `kda.decode_k3` |
| `kda_heads` | per-GPU head count, e.g. `12, 24, 48, 96` | KDA layer: `num_heads // tp` | GLM `kda.decode`, Kimi `kda.decode_k3` |
| `state_dtype` | `"float32"`, `"bfloat16"` | KDA state cache config | GLM `kda.decode`, Kimi `kda.decode_k3` |
| `m_bucket` | `"le_16"`, `"le_256"`, `"gt_256"` | the linear layer, from the token count | GLM `fp8.scaled_mm_blockwise`, Kimi `kimi_k3.low_latency_proj` |
| `ep_size` | integer | EP group size (today only the boolean `expert_parallel`) | Kimi `moe.ep_dispatch_k3` |

`Precision.expert_dtype = "fp4"` on SM90 is also a value no caller produces:
`resolve_precision` rejects it when the platform lacks `fp4_mma` (`deepinfer/platform.py:236-243`).

## DeepSeek-V4.1

### `attention`: no fact

No `phase` fact: every option serves both entry points, `prefill_attn_varlen_sparse`
(`attention_backend.py:385`) and `decode_mla_mqa_sparse` (`attention_backend.py:443`), and the
option is fixed at load time, by the imports (`attention_backend.py:8`) and the Q-weight permutation
for the fused option (`attn.py:91`).

Order today: the table's static order per platform. The change that would make `phase` a real fact
is a prefill-only option: FlashMLA SM90 sparse prefill (FM@ba89, ranking §E1), while V4.1 decode on
SM90 stays on the torch path until the decode port lands. That option would add, and the role would
then declare, the fact:

```toml
[families.deepseek_v4_1.roles.attention]
facts = ["phase"]
[[families.deepseek_v4_1.roles.attention.options]]
kernel = "flash_mla_sm90"                 # FlashMLA ba89a34, vendored beside the 2e5429f build
platforms = ["sm90"]
when = { phase = ["prefill"] }
[[families.deepseek_v4_1.roles.attention.options]]
kernel = "torch_sparse_attention"
platforms = ["sm90", "sm100", "ascend"]
```

It also needs `select("attention", phase=...)` at the two entry points instead of
`kernels["attention"]`. After the decode port, the same FlashMLA build serves both phases and the
fact goes away again.

### `absorb_einsum`: no fact

FP8 wins at every shape on the bound: memory-bound up to b = 206 with half the bytes, and above
that compute-bound with twice the peak (ranking §E2). Order: `fp8_einsum_bf16_out`, then
`torch_bf16_einsum`. The fallback is for availability (`tile_kernels.quant` on SM90 unverified),
not for shape. Proposed change: `platforms = ["sm90", "sm100", "ascend"]` on the
`fp8_einsum_bf16_out` row.

### `moe`: facts `["mma", "within_nvl"]` + `Precision.expert_dtype`

Order on SM90:

1. `marlin_mxfp4_w4a16` when `expert_dtype = "fp4"` (FP4 weights kept resident): best while
   M < 103 tokens per expert.
2. `m_grouped_fp8_fp4_gemm_nt_contiguous` when `mma ∈ {fp8xfp8}`: best above M = 103, and the only
   FP8 choice.
3. `m_grouped_bf16_gemm_nt_contiguous` when `mma = bf16xbf16`.

The deciding fact is M per expert = batch × 6 / 384 over the EP group (ranking §E3). It cannot
be a per-call fact, because switching kernels per call means holding both FP4 and FP8 expert
weights. So the choice is per deployment, through `expert_dtype`: pick `fp4` when the expected
decode batch per step is under 64 × 103 = 6592 tokens, otherwise `fp8`. `expert_dtype` is already
a `Precision` field, so no schema change is needed; `resolve_precision` must accept `"fp4"` on
SM90 with `dequant_on_load=False`, and `mma` needs a new value `bf16xfp4` (`mlp.py:183` asserts
the three current values).

```toml
[[families.deepseek_v4_1.roles.moe.options]]
kernel = "marlin_mxfp4_w4a16"
platforms = ["sm90"]
when = { expert_dtype = ["fp4"], mma = ["bf16xfp4"] }
```

`within_nvl` picks the SM100 megakernels and has no effect on SM90.

### `candidate_index`: facts `["candidate_dense_ok"]` (none today)

Order: dense `fp8_fp4_mqa_logits(non-MX)` over `[ks, ke)` plus a candidate gather while
`candidate_dense_ok`; otherwise `torch_candidate_mqa_logits` (ranking §E4). The threshold is
L_c ≤ 17.5 × W, where W = `candidate_topk_blocks × candidate_block_size` = 16 384 for V4.1.

```toml
[families.deepseek_v4_1.roles.candidate_index]
facts = ["candidate_dense_ok"]
[[families.deepseek_v4_1.roles.candidate_index.options]]
kernel = "fp8_mqa_logits+candidate_gather"
probe = "deep_gemm.fp8_fp4_mqa_logits"
platforms = ["sm90"]
when = { index_dtype = ["fp8"], candidate_dense_ok = [true] }
[[families.deepseek_v4_1.roles.candidate_index.options]]
kernel = "torch_candidate_mqa_logits"
platforms = ["sm90", "sm100", "ascend"]
```

### `decode_index`: facts `["page_size", "candidates"]`

Order on SM90 (in `kernels.toml` since IDXD, `docs/reports/index-paged-decode.md`):

1. `fp8_fp4_paged_mqa_logits` when `candidates = false`, `page_size = 64`.
2. `triton_paged_mqa_logits` (in-tree, `superinfer/kernels/indexer/paged_decode.py`) for any page
   size and either candidate mode, when the `triton_indexer` build capability is detected. It
   reads only the candidate keys (W × 132 B per row).
3. `fp8_paged_mqa_logits+candidate_gather` when `candidates = true`, `page_size = 64`: option 1's
   kernel over the row's context, then a gather into the candidate columns. Reads L × 132 B per
   row; below the torch path for every V4.1 context (L ≤ 262 144 < 17.5 W), so no
   `candidate_dense_ok` fact is needed for V4.1.
4. `torch_candidate_mqa_logits` otherwise.

Options 2 and 3 are ordered by bytes read, not by measurement: no H200 run compares them yet.

`page_size = 64` is a hard kernel constraint (`DeepGEMM csrc/apis/attention.hpp:201-202`). The
index page is `block_size // ratio` (`deepinfer/worker/cache_engine.py:208`), so the engine block
size decides whether option 1 is reachable at all.

## GLM-5.3

### `kda.decode`: facts `["kda_heads", "spec_tokens", "state_dtype"]` (none today)

Order: `fused_kda_decode` only when `kda_heads ∈ {12, 24, 48, 96}`, `spec_tokens = 0` and
`state_dtype = "float32"` (`vllm/models/kimi_k3/nvidia/kda.py:184-211`); otherwise
`fused_recurrent_kda`. GLM-5.3's 64 heads never satisfy the first, so at today's shapes the
resolved order must be `fused_recurrent_kda` first (ranking §E5).

```toml
[families.glm_5_3.roles."kda.decode"]
facts = ["kda_heads", "spec_tokens", "state_dtype"]
[[families.glm_5_3.roles."kda.decode".options]]
kernel = "fused_kda_decode"
platforms = ["sm90"]
when = { kda_heads = [12, 24, 48, 96], spec_tokens = [0], state_dtype = ["float32"] }
[[families.glm_5_3.roles."kda.decode".options]]
kernel = "fused_recurrent_kda"
platforms = ["sm90"]
```

### `moe.triton_cutlass_fp8` / `moe.flashinfer_cutlass_fp8`: facts `["expert_parallel"]`

The fact exists and matches vLLM's SM90 oracle (`fused_moe/oracle/fp8.py`: TRITON at
`ep_size == 1`, FLASHINFER_CUTLASS at `ep_size > 1`). The within-TP order (`triton_cutlass_moe`,
then `triton_fused_moe`) is for availability. The CUTLASS SM90 grouped GEMM is built for
M ∈ (16, ∞) (research-glm53 #25); a smaller M is a candidate `m_bucket` split, but there is no
published comparison.

### `moe.ep_dispatch`: facts `["expert_parallel"]` + `phase`

`expert_parallel = false` → `tp_no_dp_ep`. Within DeepEP, the mode is a phase choice:
high-throughput for prefill and low-latency for decode (research-sm90-opts §3.7: [P] 153–158 GB/s
intranode HT, 77 µs dispatch at EP8 LL, H800). The kernel table names one `deepep_dispatch_combine`
row, so the mode is either a `phase` fact on this role or two rows:

```toml
[[families.glm_5_3.roles."moe.ep_dispatch".options]]
kernel = "deepep_low_latency"
platforms = ["sm90"]
when = { expert_parallel = [true], phase = ["decode"] }
[[families.glm_5_3.roles."moe.ep_dispatch".options]]
kernel = "deepep_high_throughput"
platforms = ["sm90"]
when = { expert_parallel = [true] }
```

### `deep_gemm.fp8_paged_mqa_logits`: facts `["page_size"]` (none today)

DeepGEMM on SM90 needs `page_size = 64` and 32 or 64 index heads (`attention.hpp:201,273`). GLM has
32 heads, so only the page size can push it to the Triton indexer
(`vllm/model_executor/layers/sparse_attn_indexer.py`).

### `fp8.scaled_mm_blockwise`: facts `["m_bucket"]` (none today)

Order: CUTLASS `scaled_mm_blockwise_sm90_fp8`, then DeepGEMM `fp8_gemm_nt`. The fact that should
decide is M: DeepGEMM has no split-K, so at M ≤ 16 and N = 7168 it fills 56 of 132 SMs [F]
(research-sm90-opts row 25). No published CUTLASS-vs-DeepGEMM SM90 number exists, so the bucket
boundaries come from an experiment, not from this document.

### Roles whose second option is availability only

`flash_kda.prefill` (FlashKDA if built; the vLLM dispatcher at `glm5next/common/kda.py:137-160`
has no shape condition beyond `head_dim == 128`), `indexer.topk`, `moe.grouped_topk_sigmoid`,
`mhc.tilelang` (TileLang SM90 codegen). For these the order is a build or import check, not a
`when:` key, and `KernelProfile.select(role, available=...)` (`platform.py:80`) already expresses
it.

## Kimi-K3

### `kda.decode_k3`: facts `["kda_heads", "spec_tokens", "state_dtype"]` (none today)

Same rule as GLM `kda.decode`. Kimi's 96 heads give 12 per GPU at TP8, so `fused_kda_decode` is
eligible without spec decode. With the DSpark draft (`spec_tokens > 0`) it is not, and
`fla_fused_recurrent_kda` must run.

### `kimi_k3.low_latency_proj`: facts `["m_bucket"]` (none today)

vLLM's `KIMI_K3_PROJECTIONS_SM90` is itself a per-M table (`low_latency_gemm.py`, research-kimi-k3
K8). Superinfer's role has no fact, so it cannot reflect that table. `m_bucket` would carry the
token count to it; `torch_mm` is the M-independent fallback.

### `moe.ep_dispatch_k3`: facts `["ep_size"]` (none today)

Order: MoonEP, then DeepEP. MoonEP's published benchmarks are H20 at EP=8 only (`MoonEP`
README @ `d86fda4`), so `ep_size` is the fact that would bound where the MoonEP-first order is
backed by evidence. There is no published comparison at other sizes.

### Roles whose second option is availability only

`flash_kda.prefill_k3` (FlashKDA, then FLA Triton; [P] 1.85–2.29× at T=8192 only) and
`causal_conv1d_k3`.

## Summary

| Role | Deciding fact | Produced today? |
|---|---|---|
| `deepseek_v4_1.attention` | none (static order); `phase` only once a prefill-only option exists | n/a |
| `deepseek_v4_1.absorb_einsum` | none (static order) | n/a |
| `deepseek_v4_1.moe` | `Precision.expert_dtype` (`fp4` on SM90) + `mma` | `mma` yes; `expert_dtype="fp4"` on SM90 no |
| `deepseek_v4_1.candidate_index` | `candidate_dense_ok` | no |
| `deepseek_v4_1.decode_index` | `page_size`, `candidates`, `candidate_dense_ok` | first two yes; third no |
| `glm_5_3.kda.decode` | `kda_heads`, `spec_tokens`, `state_dtype` | no |
| `glm_5_3.moe.triton_cutlass_fp8` | `expert_parallel` | yes |
| `glm_5_3.moe.flashinfer_cutlass_fp8` | `expert_parallel` | yes |
| `glm_5_3.moe.ep_dispatch` | `expert_parallel`, `phase` | first yes; second no |
| `glm_5_3.deep_gemm.fp8_paged_mqa_logits` | `page_size` | no (GLM ports produce no facts besides `expert_parallel`) |
| `glm_5_3.fp8.scaled_mm_blockwise` | `m_bucket` | no |
| `kimi_k3.kda.decode_k3` | `kda_heads`, `spec_tokens`, `state_dtype` | no |
| `kimi_k3.kimi_k3.low_latency_proj` | `m_bucket` | no |
| `kimi_k3.moe.ep_dispatch_k3` | `ep_size` | no |
