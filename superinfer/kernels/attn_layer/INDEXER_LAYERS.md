# The eight indexer layers: the indexer as its own kernel on a side stream

This is the plan for the DeepSeek V4.1 attention layers that have an indexer, at decode, M = 6, on H200 at TP4. It covers items 3 and 4 of the 2026-10-30 plan.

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
