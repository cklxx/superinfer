# DeepSeek-V4.1 indexer: reuse and algorithm alignment, reference vs vLLM (si-attn, 2026-11-01)

The user's two questions: is the reuse fully done, and is the algorithm aligned with V4.1? This is an audit. No GPU was used.

## Sources

- **Reference**
  - **DI:** DeepInfer at `/data/tmp/wt-coord/deepinfer` (9f439dd9c). It is upstream DeepInfer d585e6542 plus our SM90 port. Upstream uses FP4 index Q/K, bf16 scores and DeepGEMM sparse MQA. The port uses FP8 with fp32 scores and runs dense logits plus a candidate gather.
  - **HF:** DeepSeek's minimal `inference/model.py` and `kernel.py` from the checkpoint. It assumes one token per decode step, so it is not a reference for 6-row DSpark verify.
  - **Report:** `DeepSeek_V41_Tech_Report.pdf`, p10–12 for the modes and p22 for the config.
  - Full notes with file:line: `/data/tmp/si-attn-scratch/align/reference.md`.
- **vLLM:** amd/main cc5e5ea74, the default H200 path. Notes with file:line: `/data/tmp/si-attn-scratch/align/vllm.md`.
  - The scoring op is `SparseAttnIndexer` with DeepGEMM `sm90_fp8_paged_mqa_logits` (fp32).
  - The top-512 backend is `cooperative_topk`.
  - Layer 20's candidates go through `select_candidate_blocks` (`torch.topk`).
  - Consumers mask with `_candidate_flags_kernel` and `_mask_candidates_kernel`.
  - `SUPERINFER_CANDIDATE_DECODE_TOPK` (#499 v2) is opt-in. #478 / #6 / #7 / #14 are parked.
- **Kernel times:** MEASURED, run 24 `sbdn.sqlite`, device 0, verify graph 3086, 60 replays, per step. The window sits inside one request (ISL 349,191, OSL 2,868; si-moe), so L ≈ 349–352K (MODEL, validated below).
- **Context lengths:** MODEL from MEASURED. Run 24 synbase `profile_export.jsonl` gives 113 requests; steps are spread as (OSL − 1)/AL over ISL…ISL+OSL, which gives 31,483 steps against 31,112 drafts counted.
  - Shares of steps by L: under 64K 5.1%, 64–128K 35.6%, 128–192K 31.7%, 192–256K 0%, over 256K 27.7%.
  - Percentiles: p10 70K, p50 161K, p75 339K, p90 384K. Mean 190K.
- **Run 26 device probe (MEASURED, 2026-11-01):** in-graph key lengths per indexer layer. The values are key entries (layers 2/8/14 already halved).
  - Length phase: 1473 six-row steps; layers 20–36 p10/p50/p90 335,156 / 338,454 / 341,826; layers 2/8/14 167,578 / 169,227 / 170,913.
  - 17 request segments match aiperf: first L = ISL + 6, last L = ISL + OSL + 4..7. So L = ISL + generated holds within 8 tokens, and the step table above is device-validated.
  - Real-trace table (run 24 nxbase, MODEL): p50 76K, p90 113K, mean 82K.
  - Tables and scripts: verify-headroom.md [6], amd #28.

## Short answers

1. **Cross-layer reuse is done as in the reference.**
   - Reuse layers take the preceding index layer's top-512.
   - Consumers alias layer 20's compressed KV and index K cache.
   - Index K is cached across steps.
   - Layer 20's candidates are built once per step and read by 24/28/32/36.

   **Four differences remain.** None is worth 170 µs/step (all four STOP since run 25/26):
   - (a) consumers score every token and then mask, where upstream scores only candidate tokens;
   - (b) the candidate flags are rebuilt in each of the 4 consumers;
   - (c) the reference fuses projections that vLLM runs separately;
   - (d) both score each of the 6 verify rows separately, which is not a gap against the reference.

2. **The algorithm is aligned as a set.** Every selected set is the same up to ties: same topology, score formula, RoPE, compression, block score, pin and padding.
   - vLLM is **more precise** than the reference's scoring: fp32 scores against bf16 upstream, and FP8 index Q/K against FP4 upstream.
   - So near-tie selections can differ from the reference's. The saturated accuracy gates can't see that.

## Per layer type: computed once, or reused

C2s = layers 2/8/14 (ratio 2). C1s = layer 20 (ratio 1, candidate source). C1i = layers 24/28/32/36 (ratio 1, consumers). `kv_source` is [2, 8, 14, 20]; `index_source` is [2, 8, 14, 20, 24, 28, 32, 36]; `candidate_source` is 20.

| Item | Reference (DI / upstream) | vLLM | Gap |
| --- | --- | --- | --- |
| Index K | C2s and C1s compute it: `RMSNorm(W_k · latent)` → RoPE → quantize. One entry per completed group, cached across steps. C1i read layer 20's cache. | The same. `wk` runs on all 6 rows but stores only completed groups; at ratio 2 that is 3 of 6. | None (ratio-2 extra rows are under 1 µs) |
| Compressor outputs and compressed-KV inserts | Only 2/8/14/20 write; consumers alias. Ratio 2 keeps a state ring for the odd token. | The same; the kv-source owns the cache. | None |
| Index Q and `weights_proj` | Per index layer, every step. Fused: `weights_proj` with the compressor GEMM, `q_B_index` with the main `q_B`. | Per index layer, every step. Separate GEMMs; `weights_proj` runs on an aux stream. | (c) |
| Candidate 2048 blocks | Layer 20, from its own dense scores, every step, per row; reused by C1i in the same step. | The same (`torch.topk` over block maxima). | None |
| Candidate flags / mask in C1i | Upstream (FP4): sparse MQA scores only candidate tokens, so there is nothing to mask. DI's SM90 port: dense logits, then a gather of candidate columns. | Dense logits over all L, then `_candidate_flags_kernel` and `_mask_candidates_kernel` in **each** C1i layer, built from the same layer-20 set. | (a), (b) |
| Top-512 | Every index layer, every step; the 30 reuse layers read it. | The same. | None |
| 6 verify rows | DI: each query token is its own row (`q.unsqueeze(1)`, per-token `klen`), so K is read per row. | The same: rows are flattened into 1-row requests because SM90 DeepGEMM takes next_n 1/2/4. | (d), not a gap vs the reference |

## Numerical semantics

| Item | Reference | vLLM | Verdict |
| --- | --- | --- | --- |
| Score | `Σ_h w_h · ReLU(q_h·k_t)`, no softmax. HF: bf16, weights × 1/64. DI: no scale. | The same formula, fp32 logits. Weights × q_scale × 128^-½ × 32^-½, which equals 1/64 × q_scale. | **Match** on rank (a positive scale doesn't change the order). Precision **differs**: fp32 vs upstream bf16 (see ties). |
| Index Q/K format | Upstream: FP4 E2M1, UE8M0 scale per 32 values. DI SM90 port: FP8 e4m3, pow2 fp32 scale per token. | FP8 e4m3, pow2 fp32 scale per token (floor 1e-4). | **Matches** the SM90 port. **Differs** from upstream FP4: vLLM is more precise. Accuracy risk: unknown sign, small. Selection can differ at near-ties. |
| RoPE on index K | Last 64 dims, adjacent pairs, theta 160000 with YaRN, at the group's first position `(p//r)·r`. | GPT-J interleaved (adjacent pairs) on the last 64 dims, the same theta and position. | **Match**. The YaRN cos/sin tables were not compared numerically (unknown, low risk). |
| Ratio-2 compression | Non-overlapping pairs, per-channel fp32 softmax gate, RMSNorm, state ring. | The same. | **Match** |
| Block score | Max over visible positions; bf16 upstream. | Max over valid columns; fp32. | **Match** (precision as above). |
| NaN | DI's DeepSelect traps; HF `torch.topk` ranks NaN first. | The max propagates NaN; `torch.topk` ranks NaN first; NaN blocks are kept. | **Matches HF**. Differs from DI's trap, which only matters if NaNs appear. |
| Newest-block pin | `(klen−1)//8` is pinned to +inf even when full. | The block holding each row's newest token is pinned to +inf, per row. | **Match** |
| −inf → −1, fewer than 2048 blocks | All reachable blocks are kept, with a −1 tail. | Written unless the score is −inf (then −1). With fewer than 2048, all are taken and the tail is −1. Scores are only computed over valid columns. | **Match** |
| Top-k ties | No rule in DeepSelect or `torch.topk`. bf16 block scores make cutoff ties plausible at long context. | `torch.topk` for candidates: implementation-defined. `cooperative_topk`: up to 64 ties broken by score then lower index; more than that, by atomic order. | **Match** (neither is deterministic). fp32 makes vLLM's ties rarer. |
| Top-512 width and padding | DI: always 512 wide, −1 tail. HF: k = min(512, len). | 512 wide, −1 tail from a pre-clear. Rows of length ≤ 512 return `0..len−1`. | **Match** as a set. |
| Candidate set: set or ordered | DI: ascending block ids. HF: a boolean mask. | Descending score order; consumers use it as a set (flags). | **Match** (only the set is used). |
| Short-context fill (len/r ≤ 512) | Dense path with every candidate selected. | Shortcut kernel when eager; under capture the full path runs at every length. | **Match** as a set. No cost here: no step in this load has L ≤ 1024. |
| DeepGEMM accumulation and rounding | Not vendored. | Not checked against the image. | **Unknown** |

## Reuse gaps, sized (optimization-rules.md §2.5)

Kernel times are MEASURED (run 24 node trace, per step). Savings are MODEL.

1. **(a) C1i scores all L, then masks** (upstream scores only the ≤ 16,384 candidate tokens).
   - Today: logits 4 × 43.1 = 172 µs plus mask 64.0 = **236 µs/step** (MEASURED, at the window's L).
   - Screen (MODEL): if candidate-only scoring cost about 16K/L of the dense cost, that 236 µs/step would be close to the saving.
   - Best demonstrated same work: candidate-only was measured inside the layer launch (#478; run 12 harness). Per layer, the fallback minus the launch was 6–32 µs (131–262K). Weighted by the step L table that is about 56 µs/step (MODEL).
   - Run 24 e2e: no gain (+0.8% wall/draft, a loss below 131K). Parked in CLAIMS #22.
   - ~~PROTOTYPE-ONLY~~ → **STOP (run 25, CLAIMS record 3, amd #24/#27).** The standalone candidate-only kernel ran flat at ~67 µs against today's chain at 53 / 60 / 69 / 94 µs (70K / 100K / 161K / 360K). That is 17.6 µs/step step-weighted (MEASURED). Reopening needs a kernel ≤ 30 µs for six-row candidate top-512.
   - First falsifier: a cold-L2 harness of one C1i layer's logits + mask + top-512 at 6 rows and L = 161K / 339K (the step p50 / p75), dense vs candidate-only. It must save ≥ 42.5 µs per layer (170 / 4), with equal sets.
   - Principle metrics: §3.1 DRAM bytes against the logical candidate bytes; §3.6 the launches removed.
2. **(b) Candidate flags rebuilt in each C1i layer:** 37.4 µs/step. Building them once saves ≤ 28 µs/step. **STOP** (< 170). It is free only if done together with (a).
3. **(c) Projection fusions** (`weights_proj` with the compressor GEMM, index `q_B` with the main `q_B`). These are a few µs per layer of launch and edge time across 8 layers, ≤ 16–24 µs/step MODEL. **STOP**.
4. **(d) Per-row K reads** (not a gap vs the reference). The logits are 290.5 µs/step over 8 layers (MEASURED). Whether the 6 rows hit DRAM 6 times or share L2 is unknown.
   - If DRAM sees 6×: a 4 + 2 next_n split cuts reads to 2×, saving ≤ 194 µs/step (MODEL, at the window's L).
   - If L2 already shares the rows: the saving is small.
   - ~~PROTOTYPE-ONLY~~ → **STOP (run 26 L, 2026-11-01).** Per-layer times (MEASURED run 24) are 23.5–24.3 µs at L_i ≈ 175K (ratio 2) and 43.4–44.0 µs at 350K (ratio 1). That fits 4.40 µs + 0.1117 µs per 1K entries (MODEL).
     - Six K reads would need 7.31 TB/s, above the 4.8 TB/s peak, so DRAM reads are ≤ 3.88×. The ≤ 194 µs branch is withdrawn.
     - Reading K once, at the 4.04 TB/s bytes floor, bounds the saving to 166.6 µs at the window (p81), 90.3 µs at the synthetic step mean, 39.0 at the real-trace mean. A 4 + 2 split bounds to 92 µs at the window.
     - Hardware counters stay blocked on Vast.

**Headroom from alignment:** no CONTINUE row and no PROTOTYPE-ONLY row. (a) is STOP since run 25 (measured), (d) is STOP since run 26 (measured L; MODEL bound below 170 at every load mean). The indexer verify row stays PROTOTYPE-ONLY only through its source-layer chain (verify-headroom.md §3), not through these gaps.
