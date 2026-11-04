# Upstream candidates: our vLLM changes vs v0.32.0

Audit date 2026-11-02, main `ddbe47ca2`. This is CPU-only and reads the code and our records; nothing new was run on a GPU.

- **Scope:** `git diff 62c3b60fe HEAD -- vllm`, against the v0.32.0 import commit (`pins.yaml` `import_commit`). That is 15 files, +1884/−40.
- **Rows:** one per change that is on by default: a `superinfer_flags.flag()` path, or the DSpark post-forward / draft-prep default gate.
- **Gain numbers:**
    - Every gain is MEASURED, end to end, as b1 tok/s/user p50 unless the row says otherwise.
    - Each was measured on its own base in its own run, so the gains do not add up. The current default stack is 464.2 tok/s on the real trace (run 29).
- **Line counts:**
    - Counts are changed lines (added + deleted) in `vllm/`, from `git diff --numstat` against `62c3b60fe`, split by commit where files are shared.
    - Kernel lines count the `.cu`, `.py` and `.h` files under the `superinfer/kernels/` package that the row imports.
- **Duplicate checks:**
    - Run on 2026-11-02 with `gh pr list --repo vllm-project/vllm --state open --search "<keywords>"` and `gh issue list ... --search "<keywords>"`, using the keywords listed in each row.
    - "Overlap" means an open upstream PR changes the same thing, or replaces it.

No upstream PR is opened by this document. Per `AGENTS.md`, that needs the user and a human submitter who defends every line, plus `pr-checklist` on the actual diff.

## Rows

### R1. Fused all-reduce + mHC and mHC overlap on SM90 (`SUPERINFER_MHC_SM90`)

- **What:** Admits SM90 in `supports_mhc_overlap`. Upstream's SM100 path then runs the coefficients on `mhc_stream`, and `AllReduceMHC` runs the Lamport all-reduce together with the mHC post/collapse/norm. This needs DeepGEMM's SM90 `tf32_hc_prenorm_gemm`, which the pinned image has.
- **Files:** `models/deepseek_v41/nvidia/ops/mhc.py` (#464, `62d21f250`; flipped to default in `e5e8e28d0`).
- **Diff:** 10 lines. No kernel code.
- **Gain:**
    - 391.3 → 401.6 tok/s (+2.6%), run 12.
    - 413.2 as part of the default stack, run 15.
    - Per boundary at M=6 (4×H200): stock 18.89 vs fused 10.66 µs.
    - gsm8k gate PASS (run 12).
- **Scope:** DeepSeek-V4.1 + SM90. The fused all-reduce needs TP4 with NVLink multicast.
- **Depends on:** none. R5 depends on this row, because `mhc_stream` exists only on the overlap path.
- **Duplicate check** (keywords "mhc SM90", "mhc hopper", "mhc overlap", "all_reduce_mhc"): **overlap found.**
    - #64892 (mgoin, draft, 2026-10-31, +36/−22) makes the same change and also raises the overlap cap to 144 tokens on SM90. It claims −4 to −5% median ITL on H200 TP4 at concurrency 1–16 and depends on #59129.
    - #60768 (draft) is an opt-in without the fused all-reduce.
    - #64893 stacks on #64892.
- **Tests upstream would need:** `tests/kernels/mhc/test_mhc_kernels.py`, which #64892 already extends.
- **Recommendation:** **Keep in the fork until #64892 merges, then drop ours.** Do not open a competing PR. A human may offer our run-12 numbers on #64892.

### R2. Layer 20's decode candidate top-k via `top_k_per_row_decode` (`SUPERINFER_CANDIDATE_DECODE_TOPK`)

- **What:** For decode rows (no `row_ks`), `select_candidate_blocks` replaces `torch.topk` over block scores with vLLM's `top_k_per_row_decode`.
    - The score kernel also writes each row's valid block count.
    - A store kernel maps out-of-range or `-inf` picks to −1.
    - Prefill chunks keep `torch.topk`.
- **Files:** `model_executor/kernels/attention/dsa/candidate_blocks.py` (#499 / amd #8, `de2e2f01a`; default amd #29, `f3efbd965`).
- **Diff:** 60 lines against the import (61+/0 opt-in, then a 2+/3 flip). No kernel code.
- **Gain:**
    - Run 29 paired real trace (862 requests): per-request ratio 1.0045 (+0.45%). p50 464.2 vs 463.0. Wall per draft step −79 µs (7.923 vs 8.002 ms).
    - Runs 23/24: +0.8 to +1.9% per request.
    - Op: 113.9 → 20.5 µs at 6 rows × 19,500 blocks, k=2048 (H200, run 19).
- **Accuracy:**
    - gsm8k gate PASS.
    - Long-context retrieval gate PASS at 32K/128K/256K (run 21) and 300K (run 23, 0 flips).
    - Unit test includes a 131,072-block heavy-tie case.
- **Scope:** General CUDA; it also runs on SM89. It applies to any model whose indexer takes the candidate-block decode path in `layers/sparse_attn_indexer.py`. On V4.1 that is layer 20. Our flag only defaults it on for SM90.
- **Depends on:** none.
- **Duplicate check** ("top_k_per_row_decode", "candidate blocks", "DeepSeek V4 top-k decode"): **none found for this change.** Related but different:
    - #56558 (draft) skips the sort only when all blocks fit the budget.
    - #62463 scores candidate blocks only; that is the stage after selection.
    - #62378 bounds the mask writes.
- **Tests upstream would need:** a new `tests/kernels/attention/test_candidate_blocks.py` (no upstream suite covers `select_candidate_blocks`). Port our unit test: serving width, heavy ties, −1 padding, and a mutant. Also:
    - a long-context retrieval eval;
    - gsm8k;
    - an e2e decode A/B on a model that uses the path.
- **Must fix first:**
    - Issue #60829: `top_k_per_row_decode` raises an illegal memory access when topK > 8192. Our call does not guard `topk_blocks`, so the upstream version needs a `torch.topk` fallback above 8192.
    - Tie behavior changes: equal scores may pick other blocks. Reviewers will want that stated, with the eval.
    - The `superinfer_flags` gate becomes the default CUDA path or an upstream config knob.
- **Recommendation:** **Upstream.**

### R3. One FlashMLA plan per layer type across KV-cache groups (`SUPERINFER_SHARE_MLA_PLAN`)

- **What:** `DeepseekSparseSWAMetadataBuilder` reuses one `FlashMLASchedMeta` per layer type across the KV-cache groups of one build, keyed by the `query_start_loc` object.
- **Files:** `v1/attention/backends/mla/sparse_swa.py` (#435, `80bfac775`; flip in `e5e8e28d0`).
- **Diff:** 40 lines.
- **Gain:**
    - FlashMLA planner runs per rank per step fall from 18 to 3 (run 8 j2, 4K, MEASURED).
    - No end-to-end gain was measured in isolation.
    - With the attention layer launch on (R4, the default), the planner is not used: job 8 shows no `get_mla_metadata` kernel. This row therefore contributes nothing to our default stack.
- **Scope:** General to DeepSeek sparse SWA + FlashMLA (V4/V4.1). Not SM90-specific.
- **Depends on:** none.
- **Duplicate check** ("FlashMLA metadata share", "get_mla_metadata", "sparse_swa"): **duplicate found.** #58818 (ShuoleiWang, open, not a draft, 2026-09-26, +21/−2) makes the same change in `sparse_swa.py`, `backend.py` and `attn_utils.py`. It reports 18 planner launches (target) plus 3 (drafter) where 4 are enough, and 16.6 µs per launch on H20.
- **Tests upstream would need:** n/a.
- **Recommendation:** **Drop.** Upstream's #58818 covers it, and our default stack does not use the path. Remove ours when #58818 merges, or earlier, because R4 bypasses the planner.

### R4. Attention layer in one launch: back half + front half (`SUPERINFER_ATTN_LAYER`)

- **What:**
    - On layers without a compressor or indexer, `DeepseekV4FlashMLAAttention.forward` runs superinfer's `back_half.layer_forward`: front half, sparse MLA, combine, `wo_a`, and `wo_b` in one launch.
    - On the other layers, `forward_mqa` and `_o_proj` take the back half.
    - `SUPERINFER_ATTN_BACK_HALF` is the older opt-in alias.
- **Files:** `models/deepseek_v41/nvidia/flashmla.py`, about 37 of its 58 lines (#448/#462: `b33bc4869`, `900066cc4`, plus flips).
- **Kernel:** `superinfer/kernels/attn_layer` (2674 lines; handwritten CUDA, JIT-built).
- **Diff:** about 37 vLLM lines + 2674 kernel lines = about 2711.
- **Gain:**
    - Back half: 315.2 → 359.1 (+13.9%), run 10.
    - Front half: 359.1 → 365.4 (+1.75%), run 10.
    - gsm8k gate PASS.
- **Scope:** DeepSeek-V4.1-Flash, SM90, TP4 decode shapes (≤ `back_half.MAX_TOKENS` rows). Needs the `superinfer` package.
- **Depends on:** the superinfer kernel package. R5 builds on this row.
- **Duplicate check** ("DeepSeek V4 H200", "deepseek_v41 sm90", "mhc hopper"): **overlap found.** #64893 (mgoin, draft, 2026-10-31, +16050/−399) adds a Hopper backend to the V4.1 `latency_specialized` decode executor, with its own attention, MLA, MoE and indexer kernels for H200 TP4 DSpark k=5. It claims −38% ITL at c1 (their measurement).
- **Tests upstream would need:** a kernel suite at the scale of `tests/models/deepseek_v41/nvidia/specialized_decode/` (numerics, layers), plus gsm8k and long-context evals.
- **Recommendation:** **Keep in the fork.** At about 2.7K lines of model-specific CUDA, it is high complexity, and #64893 is upstream's path for this class of change. Before proposing anything, compare our attention layer against #64893's `attn_chain` on the same H200 TP4 setup.

### R5. mHC coefficients inside the attention launch (`SUPERINFER_ATTN_MHC_STATS`)

- **What:**
    - The decoder layer defers the coefficient half of `mhc_pre_delayed_overlap` (an `MHCStats` request).
    - The attention layer launch computes it, instead of the `mhc_stream` side-stream kernels.
    - `mhc_stats_inline` is the stock fallback.
    - Adds the `hosts_mhc_stats` hook.
- **Files:**
    - `models/deepseek_v41/attention.py`
    - `models/deepseek_v41/nvidia/model.py`
    - `models/deepseek_v41/nvidia/ops/mhc.py`
    - about 21 lines of `flashmla.py`
    - Commits: #497/#498/#500 (`7bb4a481b`, `1d3daf026`, `5ef10ba97`).
- **Kernel:** stats epilogue in `superinfer/kernels/attn_layer`.
- **Diff:** about 130 vLLM lines (118+/6 caller, then 2+/4 and 2+/2) plus kernel code counted in R4.
- **Gain:**
    - Paired 112 requests: 421.85 → 429.85 (+1.90% p50), run 19.
    - gsm8k gate PASS, both with and without speculation.
- **Scope:** DeepSeek-V4.1, SM90. Needs the `superinfer` package.
- **Depends on:** R4 (layer launch) and R1 (`mhc_stream` exists only on the overlap path).
- **Duplicate check** ("mhc overlap", "mhc SM90"): **overlap found.**
    - #64893's Hopper `boundary/` modules and #63921 (`latency_specialized` on NVIDIA, which edits `all_reduce_mhc.py`) restructure the same boundary.
    - No open PR moves the mHC coefficients into the attention kernel.
- **Tests upstream would need:** `tests/kernels/mhc/` plus the R4 suite.
- **Recommendation:** **Keep in the fork.** It cannot go upstream without R4.

### R6. MoE dock over Humming's packed weights, plus the ring expert kernel (`SUPERINFER_MOE_GEMM`)

- **What:** `fused_humming_moe.py` hands decode-sized calls to superinfer's `moe_gemm.dock`. The dock reads Humming's packed MXFP4 layout in place, and the ring kernel (#481) takes calls of 6 or more tokens.
- **Files:** `model_executor/layers/fused_moe/experts/fused_humming_moe.py` (#460, `0b3a3d0e3`; flip in `e5e8e28d0`).
- **Kernel:** `superinfer/kernels/moe_gemm` (2333 lines).
- **Diff:** 30 vLLM lines + 2333 kernel lines = 2363.
- **Gain:**
    - Dock: 365.4 → 391.3 (+7.1%), run 11.
    - Ring: 401.6 → 415.1 (+3.4%), run 12.
    - gsm8k gate PASS.
- **Scope:** Humming MXFP4 experts, SM90, decode shapes. Needs the `superinfer` package.
- **Depends on:** the superinfer kernel package and Humming's weight layout.
- **Duplicate check** ("humming moe", "deepseek_v41 sm90"): **overlap found.**
    - #64061 (open) runs DeepGEMM Mega MoE on SM90 with MXFP4 experts, behind a different backend flag.
    - #64893 adds Hopper MoE kernels.
    - No open PR changes Humming's decode kernels.
- **Tests upstream would need:** `tests/kernels/moe/` coverage for the Humming backend, plus evals.
- **Recommendation:** **Keep in the fork.** The kernel is model- and layout-specific. If anything goes upstream, it belongs in Humming, not vLLM.

### R7. DSpark post-forward graph and draft-prep graph (S1; default gate in `default_s1`)

- **What:**
    - Captures the DSpark post-forward region (draft, inline, with persistent metadata) as one CUDA graph.
    - S1 also prepares the next verify step inside it.
    - It is on by default only for `deepseek-ai/DeepSeek-V4.1-Flash` with all of the following: DSpark; standard or synthetic rejection; engram `cpu_offload`; FULL decode graphs; the pinned TP / k / device scope in `default_s1`.
    - `VLLM_DSPARK_POST_FORWARD_GRAPH` overrides the gate.
- **Files:**
    - `v1/worker/gpu/spec_decode/dspark/post_forward.py` (1186)
    - `v1/worker/gpu/model_runner.py` (110)
    - `spec_decode/dflash/speculator.py` (12)
    - `models/deepseek_v41/nvidia/model_state.py` (10)
    - `envs.py` (5)
    - PRs #458/#465/#475/#496.
- **Diff:** 1323 lines, including 110 in the Model Runner V2 core.
- **Gain:**
    - S1: 413.93 → 423.98 (+2.43%), run 17.
    - The post-forward graph alone was flat: 315.3 vs 315.2, run 10.
    - Speculative gsm8k gate PASS (run 19).
- **Scope:** DeepSeek-V4.1-Flash + DSpark, H200 TP4 (pinned). There is also a Qwen3/SM89 opt-in dev path.
- **Depends on:** none of the other rows.
- **Duplicate check** ("dspark", "post-forward cudagraph"): **overlap found.** #63387 (GLM-5.3 MTP drafter) and #64893 each add a generic `v1/worker/gpu/post_forward_cudagraph.py`, enabled through the model state (`ModelState.low_latency_decode`) rather than a pinned model-name gate.
- **Tests upstream would need:**
    - `tests/v1/spec_decode/`
    - `tests/v1/worker/` model-runner tests
    - `VLLM_GPU_SYNC_CHECK=error`
    - a speculative accuracy eval
- **Recommendation:** **Keep in the fork.** It is high complexity, touches the model-runner core, and its gate names one model. Once upstream's `post_forward_cudagraph.py` lands, consider rebasing S1 onto that hook. Only the S1 verify-prep part would then be a possible proposal, and it would need a model-agnostic gate and a paired A/B.

## Not on by default

- **R4 and R5** (`SUPERINFER_ATTN_LAYER`, `SUPERINFER_ATTN_MHC_STATS`): opt-in (`=1`) since 2026-11-04. On the #64893 base the latency-specialized executor runs the decode steps they would take, so unset they only cost the JIT build at init.
- **`SUPERINFER_MHC_STAMPS`** (`73a7845c7`, 272 lines in `ops/cute_dsl/all_reduce_mhc.py` and `primitives.py`): per-CTA timestamps for measurement, off unless set. **Drop** from upstream consideration. It is fork tooling; move it out of the serving files if it is still needed.
- **`superinfer_flags.py`** (28 lines): this fork's SM90 default switch. **Keep in the fork.** Upstream would use its own config (for example, `KernelConfig` as in #60768).

## Ranking

Only R2 is recommended for upstream:

| Rank | Row | MEASURED gain | Diff lines | Gain per 100 lines |
| --- | --- | --- | --- | --- |
| 1 | R2 decode candidate top-k | +0.45% per request (run 29) | 60 | 0.75% |

For reference, the other rows by gain per line are below. These are not recommended, for the reasons given in each row.

| Row | Gain | Lines | Gain per 100 lines | Why not upstream |
| --- | --- | --- | --- | --- |
| R1 | +2.6% (run 12) | 10 | 26% | duplicate of #64892 |
| R5 | +1.90% (run 19) | about 130 + kernel | ≤ 1.5% | needs R4 |
| R6 | +7.1% + 3.4% (runs 11, 12) | 2363 | 0.44% | fork kernel |
| R4 | +13.9% + 1.75% (run 10) | about 2711 | 0.58% | fork kernel; #64893 |
| R7 | +2.43% (run 17) | 1323 | 0.18% | core + model gate; upstream hook |
| R3 | none measured end to end | 40 | — | duplicate of #58818; unused by default |

## For the human submitter (R2)

1. Duplicate check again on the day: `gh pr list --repo vllm-project/vllm --state open --search "candidate blocks"` and `--search "top_k_per_row_decode"`.
2. Make the decode top-k the CUDA default, or add an upstream knob, with a `torch.topk` fallback for `topk_blocks > 8192`.
3. Add `tests/kernels/attention/test_candidate_blocks.py`, ported from our heavy-tie test.
4. Run an A/B on upstream main (gsm8k, long-context retrieval, e2e decode) and state the AI assistance.
5. Run `pr-checklist`.
