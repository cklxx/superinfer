# The eight indexer layers: the indexer as its own kernel on a side stream

This is the plan for the DeepSeek V4.1 attention layers that have an indexer, at decode, M = 6, on H200 at TP4. It covers items 3 and 4 of the 2026-10-30 plan.

**Status (2026-10-30): both items are parked.** The H200 measurements in §8 replace the MODEL terms of §4.

Item 3 is the source layers. Item 4 is the indexer at real context, off the critical path. It supersedes the in-launch indexer of SOURCE_LAYER.md §2 and PR #478: the S1–S3 kernels stay, but they move out of the layer launch.

## 1. The layers

The config sets `index_source_layer_ids` to [2, 8, 14, 20, 24, 28, 32, 36], `kv_source_layer_ids` to [2, 8, 14, 20] and `candidate_source_layer_id` to 20.

| Type | Layers | Owns | Indexer | vLLM window at ~156K (µs) |
| --- | --- | --- | --- | --- |
| C2s | 2, 8, 14 | compressor and index-K cache, ratio 2 | dense over L/2 positions, top 512 | 171.6 |
| C1s | 20 | compressor and index-K cache, ratio 1 | dense over L positions, top 512 and top 2048 blocks (the candidates) | 280.7 |
| C1i | 24, 28, 32, 36 | none: it reads layer 20's index-K cache | the 2048 candidate blocks × 8 positions, top 512 | 195.5 |
| Regular one-launch layer | the other 32 | | | 63.6 |

- The windows are MEASURED in serving: 6c, `../../reports/data/h200-floor-2026-10-29/window_kernels.6c.txt`, windows 4, 40, 48 and 46. Each includes the all-reduce and mHC.
- Over a regular layer, the eight cost 3 × 108 + 217 + 4 × 132 = **1069 µs a step** at ~156K. That is about 11% of a 9.6 ms step.

## 2. What depends on the indexer

These dependencies come from vLLM's `attention.py`:

- `forward` and `_run_parallel_input_projections`. vLLM already runs the compressor GEMM and weights_proj on two aux streams beside `fused_wqa_wkv`.
- The `kv_source_layer_ids` rule for the index-K cache. Layer 20 writes the C1i layers' index K earlier in the same step.

The chains:

- **Main**, independent of the indexer: x → `fused_wqa_wkv` → q_lora, kv.
    - q_lora → q norm → wq_b → Q.
    - kv → kv norm → SWA insert.
    - Q and the SWA cache → the SWA MLA tasks.
- **Indexer**:
    - q_lora → index wq_b → RoPE, FP8 quant → index q;
    - x → weights_proj;
    - on C2s/C1s only: x → compressor → norm, RoPE → compressed-KV insert and index-K insert (S1);
    - then logits (dense, or the 2048 candidate blocks), then the top 512. C1s also takes the top 2048 blocks.
- **After the join**: the compressed MLA tasks (they read the top 512), then the combine, wo_a, wo_b and the boundary.

So everything before the combine except the compressed MLA tasks can overlap the indexer.

- **Fork**: the layer input x.
    - The side branch also needs q_lora. Either it recomputes wq_a, a 1280 × 5120 FP8 tile set of 6.6 MB, or it waits for main's `fused_wqa_wkv`.
    - C1s/C2s also need this step's own index K (S1), so S1 moves onto the side branch, ahead of the logits.
- **Join**: before the compressed MLA tasks.

## 3. Why not in the layer launch

MEASURED on the RTX 4070 Ti S (correctness box; ratios only). 300 graph replays, memset flush, 6 rows, 300 candidate blocks unless stated, p50 µs. Script: `/data/tmp/si-attn-scratch/c1itime/t.py`.

| | Select v1 (#478) | Select v2 |
| --- | --- | --- |
| Regular layer launch (front half, ratio 1) | 118.8 | 118.8 |
| C1i launch (the same, plus the in-launch indexer) | 229.4 | 198.7 |
| Standalone candidate indexer (`indexer.launch`: scoring and top 512) | 48.1 | 31.7 |
| Same, 1000 / 2000 candidate blocks (8K / 16K context) | 62.5 / 68.6 | 42.0 / 51.2 |

- The indexer inside the launch costs 80–110 µs over the regular layer. Run as its own kernel, it costs 32–48 µs.
    - In the launch, the index chain shares CTAs with the main chain: the index wq_b tiles go first, then one CTA per row selects after every scoring chunk. Its whole length lands on the compressed MLA's critical path.
- H200 shows the same shape. MEASURED, runs 12 and 18: the C1i launch is flat at 146–152 µs per layer, against 46.6 µs for the regular launch, the graph-replay p50 in LATENCY.md.
- This is the ~146 µs floor left open after job 18.

## 4. The overlap

MEASURED on H200, J10 timeline of the regular launch (LATENCY.md §1, ratio 0; median CTA, µs after launch start):

| Point | µs |
| --- | --- |
| `fused_wqa_wkv` done (q_lora ready) | 7.9 (last CTA 10.2) |
| Q ready | 15.1 (last wq_b tile 19.7) |
| MLA partials stored | 26.8 |
| End | 41.0 (post-MLA work 14.2) |

The window W that the indexer can hide in runs from fork to join:

| Case | Arithmetic | W (µs) |
| --- | --- | --- |
| Side branch forks at q_lora (t ≈ 10), compressed tasks start with the SWA tasks (t ≈ 20) | 20 − 10 | ≈ 10 |
| Side branch recomputes wq_a (forks at t = 0), compressed tasks start with the SWA tasks | 20 − 0 | ≈ 20 |
| Recompute wq_a, compressed tasks after the SWA tasks (join at ≈ 27) | 27 − 0 | ≈ 27 |

The side-branch work I, MODEL, H200 except where marked:

| Part | C1i | C2s / C1s | Source |
| --- | --- | --- | --- |
| index q: wq_a recompute, index wq_b, RoPE/quant | about 6 + 8 + 2 | same | 6.6 + 5.2 MB of weights on k SMs; vLLM's `humming` for index wq_b is ~8 MEASURED, but the kernel-to-GEMM mapping is assumed |
| weights_proj | about 6 | same | `nvjet` 5.7 MEASURED, window 48 |
| S1 (compressor, inserts) | none | about 2 + 11 | 6c window 40: nvjet compressor GEMMs plus four inserts, MEASURED |
| Scoring and top 512 | about 15 (512 blocks) to 20 (2048 blocks) | unmeasured | 4070 at 300 to 2000 blocks (32 to 51 µs) ÷ 2.5, the 4070/H200 ratio of the regular launch (118.8 / 46.6) |
| Dense logits and top 512 (+ blocks) at L | none | unmeasured | 4070 dense S2+S3 v2 at 16K / 65K / 150K is 52 / 132 / 272 µs, which is bandwidth-bound there, so the ratio does not transfer |

The per-layer gain, MODEL, is

    Δ = [regular window + P + max(0, I − W)] − vLLM window

where P is the main launch's slowdown on 132 − k SMs. P is not measured.

C1i with W = 20 and P = 5 (a guess): I ≈ 37 µs at 512 blocks and ≈ 42 at 2048, so 17–22 µs is exposed.

| Context | Z′ path (MEASURED) | New (MODEL) | Δ per layer | Δ per step (4 layers) |
| --- | --- | --- | --- | --- |
| ~156K, serving window | 195.5 | 63.6 + 5 + 22 ≈ 91 | −105 | −420 (≈ 4.4%) |
| 4K, layer harness | 119.3 (back-half fallback, run 8) | 46.6 + 5 + 17 ≈ 69 | −50 | −200 |
| 262K, layer harness | 182.0 (job 18) | 46.6 + 5 + 22 ≈ 74 | −108 | −430 |

- Candidate scoring is context-independent once there are ≥ 2048 blocks, so the new column is flat.
- The harness rows compare harness to harness; the serving row compares windows.

C2s / C1s: I is dominated by the dense logits at L. That is unmeasured on H200. SOURCE_LAYER.md's MODEL is 13 µs (S2) + 11 µs (S3) at 156K, against vLLM's 157 µs of logits and selects in window 40.

## 5. Measurements before code: one H200 job, 1 GPU, about 15 minutes

- **M1.** Standalone candidate indexer, select v2: 512, 1024 and 2048 candidate blocks. Every context ≥ 16K saturates at 2048.
- **M2.** Dense S2+S3 v2 (`indexer.launch_dense`) at the trace's ISL mix: L = 4K, 64K, 136K, 188K and 300K for ratio 1, and L/2 for ratio 2.
- **M3.** The regular layer launch with its grid capped at 132 − k, for k = 0, 16 and 32. This gives P.
- **M4**, after the wrapper exists: the side-branch kernel and the main launch together in one CUDA graph, fork and join as in §6. This measures the real overlap.

Then the per-layer harness at 4K, 136K, 188K and 300K, and an e2e A/B with the per-ISL table (`/data/tmp/si-attn-scratch/itl_isl.py`).

## 6. Build order, each step behind a flag and checked before the next

1. **The join.** The regular layer launch gets an optional per-row "top-k ready" counter that the compressed MLA tasks wait on. Two ways:
   - (a) Split the launch at the join: kernel A = front half + SWA MLA, kernel B = compressed MLA + combine + wo. The side stream joins before B with an event (#464's `mhc_stream` pattern, under FULL capture). This costs one kernel boundary.
   - (b) One launch on 132 − k CTAs that spins on the counter the side kernel writes. No boundary, but it needs the side kernel resident on the k free SMs.
   - Start with (a), since it is graph-safe without residency assumptions. Measure, and move to (b) only if the boundary shows.
2. **C1i side kernel.** index q (with the wq_a recompute), weights_proj, scoring and select v2 in one launch on k CTAs. Check: the #463 checks plus the end-to-end layer check.
3. **C1s side kernel.** S1 + S2 + S3 (top 512 and top 2048 blocks), then C2s (S1 at ratio 2, S2 at L/2, top 512).
4. **Per-layer harness** at 4K / 136K / 188K / 300K, then the e2e A/B and Q1.

The in-launch indexer of PR #478 stays parked. Its `kIndex` split is still the right base for the main launch.

## 7. Risks

- **P.** The main launch is latency-bound at M = 6, but fewer CTAs means more tiles per CTA in the GEMVs. M3 measures this before anything is built.
- **I for the dense layers.** This is the unmeasured term, and it decides whether C2s/C1s hide anything at 300K.
- **Graph shape.** Side-stream nodes inside FULL graphs follow `mhc_stream`. Eager prefill keeps vLLM's path (#480).

## 8. H200 results (2026-10-30): both items parked

MEASURED on 1×H200, p50 of graph replays with a memset flush. Logs are in `../../reports/data/h200-indexer-2026-10-30/`:

| Job | Run | Branch, head | Log directory |
| --- | --- | --- | --- |
| 21 | 14 | `si-attn/m123`, f6fae76ad | `job21/` |
| 22 | 15 | `si-attn/c1i-side`, 9ecace628; `s1` = 9fe404a32 | `job22/` |
| 23 | 15 | `si-attn/dense-s2`, 5cb4f9aea | `job23/` |

**The §4 terms, measured (job 21).**

| Term | MODEL in §4 | MEASURED |
| --- | --- | --- |
| I, C1i (standalone scoring + top 512, full grid) | 37–42 | 42.6 / 43.1 / 44.4 at 512 / 1024 / 2048 blocks, flat in blocks |
| P (layer launch on 116 / 100 / 84 CTAs vs 46.6 on 132) | 5 (a guess) | +3.8 / +9.9 / +12.6 |
| Single-CTA select of 2048 positions × 6 rows | | 17.8 |
| Dense S2+S3 at 150K | 24 (SOURCE_LAYER.md §2) | 227.2 |

**Item 4, the C1i split (job 22).** The split runs phase 1 (front half, index q, SWA MLA) and phase 2 (compressed MLA through wo_b) as two launches. The scoring and top 512 run as their own kernel on N side CTAs, on a side stream beside phase 1. Every mode reads `bitwise True` against the one launch.

| Index keys | One launch | Split, side stream, N = 16 / 24 / 32 / 48 | Phases 1 + 2 alone | Side kernel alone, N = 16 / 24 / 32 / 48 |
| --- | --- | --- | --- | --- |
| 2,400 | 121.3 | 218.9 / 154.2 / 165.9 / 149.4 | 96–99 | 131 / 67 / 76 / 58 |
| 39,000 | 124.3 | 234.3 / 192.3 / 173.6 / 156.1 | 95–99 | 147 / 106 / 85 / 64 |
| 75,000 | 126.0 | 241.0 / 197.4 / 177.3 / 158.8 | 96–99 | 154 / 110 / 89 / 67 |

- "Side kernel alone" is the serial split minus phases 1 + 2.
- Phases 1 + 2 already cost about 96 µs, which leaves about 25 µs under the one launch.
- The side kernel needs at least 58 µs on 48 or fewer CTAs, and overlap hides only 7–9 µs (serial minus side stream). So the split cannot win.
- Two concurrent persistent kernels need the same shared-memory carveout. On the 4070, a side kernel with a smaller carveout left its TPC partner SM unable to take a phase-1 CTA: 18 of 42 CTAs became resident, and phase 1 hung. `cudaSharedmemCarveoutMaxShared` on every kernel fixed it. That fix is on `si-attn/c1i-side`.

**The one launch, s1 vs the select changes (job 22).**

- s1 (9fe404a32): 113.4 / 117.1 / 118.5 µs at 2.4K / 39K / 75K index keys.
- The pack with the select changes was 120.7 / 123.3 / 125.2. The changes were the selects on their own CTAs, the register-resident select and the carveout.
- So those changes cost 6.7–7.3 µs on H200, although they saved 9–16 µs on the 4070. None of them ships without an H200 A/B of each part.
- The in-launch indexer still costs about 67 µs over the regular launch (113.4 − 46.6), against 44 µs standalone.

**Item 3, dense S2 (job 23).** The rewrite streams each CTA's K records once, through a 4-stage cp.async ring. All rows score from shared memory, and the logits match the fp64 reference within 1.3e-7 × the row max.

| Positions | Old S2+S3 (m123) | New S2+S3 | New S2 only |
| --- | --- | --- | --- |
| 16K | 71.6 | 47.2 | 19.6 |
| 65K | 110.2 | 63.6 | 34.2 |
| 94K | 147.5 | 78.8 | 48.5 |
| 136K | 221.7 | 108.2 | 75.8 |
| 150K | 227.2 | 108.8 | 76.4 |
| 188K | 260.5 | 125.0 | 90.7 |
| 300K | 372.5 | 166.5 | 130.8 |

- S2 is linear in the positions per CTA: about 14.3 µs per 256 positions a thread, on a 5 µs base. One warp per row spends about 890 cycles per 8-position block.
- It is neither bytes (about 5% of HBM at 150K) nor math (about 10% of f16 peak). The gate was S2 ≤ 2 × the 13 µs MODEL at 150K. At 76.4 µs it fails.
- S3, the grid select, is 27.6–35.8 µs, nearly flat in L, against an 11 µs MODEL.

**Per step, against the 9.64 ms step (run 15, real sampling), MODEL before transfer:**

| Item | MODEL | Status |
| --- | --- | --- |
| C1i one launch at the s1 level, 4 layers | about 30 µs/layer better than runs 12/18 → about 1.2% | under the 2% bar |
| Source layers with S2 at its gate | about 3.5%, about 1.4% at the 40% transfer of recent wins | under the bar after transfer |

Both items are parked. The withdrawn MODELs are I ≈ 20 µs (§4), the §4 per-step table, and SOURCE_LAYER.md's 24 µs S2+S3 at 156K.
