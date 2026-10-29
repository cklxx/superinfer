# MoE layer path on H200: post-attention residual to post-AR residual

Status: design note, 2026-10-29. No code. This is the plan of record for the MoE
layer on SM90 and supersedes the one-launch plan in [DESIGN.md](DESIGN.md):

- That plan's own peer reduction is replaced by `AllReduceMHC`, now admitted on
  SM90 by #464.
- Measured below, one persistent launch would save at most about 0.5% of the step
  beyond the path described here.

Numbers are labeled. **MEASURED** values come with a source file. **MODEL** values
come with their arithmetic.

## Measured chain today (6b / 6c)

Source: `h200/moe_launches.py` run on the run-10 job-8 nsys exports, device 0, verify
graph 3086. sha256 `c67fca43…` (6b, 1056 kernels per replay) and `13193685…`
(6c, 928). Output is in `h200/moe_launches.6b6c.txt`.

The window follows si-spec's step-floor convention: from the end of the MoE-side
`mhc_pre_big_fuse` to the end of the next one, so it includes the trailing AR and
mHC boundary. Values are medians over replays × 37 regular layers. Layers 0 and 13
(before an Engram layer, whose boundary is mHC post + NCCL all-gather) and layer
39 (head) are excluded.

| # | launch (main stream) | dur 6b | dur 6c | gap before | grid |
| --- | --- | --- | --- | --- | --- |
| 1 | gate GEMM (`ll_bf16_gemm`, CuTe) | 4.51 | 4.48 | −0.16 | 144 |
| 2 | `_dsv4_topk_kernel` | 4.32 | 4.29 | 0.64 | 6 × 32 thr |
| 3 | `moe_align_block_size` | 3.01 | 3.20 | 0.45 | 2 |
| 4 | `count_and_sort_expert_tokens` | 1.31 | 1.41 | 0.45 | 1 |
| 5 | Humming W13 | 54.34 | 54.40 | 0.42 | 396 |
| 6 | Humming `process_input` (SiLU·mul) | 2.18 | 2.18 | 0.32 | 72 |
| 7 | Humming W2 | 20.67 | 20.70 | 0.42 | 264 |
| 8 | `moe_fused_mul_sum` (top-k combine) | 3.62 | 3.65 | 0.45 | 6 |
| 9 | shared + routed add (joins aux) | 1.63 | 1.57 | 0.42 | 30 |
| 10 | FlashInfer one-shot AR | 4.45 | 4.83 | 0.22 | 48 |
| 11 | `mhc_fused_tilelang` (post + prenorm) | 6.08 | 6.05 | −0.26 | 576 |
| 12 | `mhc_pre_big_fuse` (Sinkhorn, collapse, norm) | 5.18 | 5.18 | ~0 | 6 |
| | **sum / window span** | 111.30 / **115.65** | 111.94 / **116.67** | 3.33 | |

All values in µs, MEASURED.

The aux stream runs the shared expert: W13 11.90, act 2.37, W2 12.86 µs. It ends at
least 42.46 µs (6b) / 34.66 µs (6c) before `mul_sum` ends, so it is off the
critical path (MEASURED; confirms the shared-expert no-go). The routing glue
(launches 3, 4, 6, 8 with their gaps) costs 11.78 / 12.06 µs per layer.

Step: 10,478.9 µs (6b) and 9,986.8 µs (6c), from the `prof-6*/step.txt` medians.
The MoE windows are 40 × 115.65 ≈ 4.63 ms, about 44% of the 6b step (MODEL: the
37-layer median applied to all 40).

**Byte floor per window, MODEL** (HBM 4.8 TB/s, D = 22 distinct experts per
6-row verify, from si-gemm's `routes/route_d.dspark4.txt` mean of 21.9):

- gate: 384 × 5120 × 2 B = 3.93 MB → 0.82 µs.
- one expert's rank shard: W13 1152 × 5120 / 2 + e8m0 scales 1152 × 160, plus W2
  5120 × 576 / 2 + 5120 × 18 = 4.70 MB. 22 experts = 103.4 MB → 21.5 µs.
- total ≈ 22.4 µs, against 115.65 measured: 5.2×.

W13 currently streams about 68.9 MB in 54.34 µs (1.27 TB/s) and W2 34.5 MB in 20.67
µs (1.67 TB/s), assuming D = 22 (D in this profile was not measured).

## Target path: five launches on the main stream

```text
            ┌─ aux: shared W13 → act → shared W2 (stock, hidden) ───────────────┐
collect ─┬─► L1 gate GEMM ─► L2 topk ─► L3 dock w13_act ─PDL─► L4 dock w2 (unfinalized)
(prev    │                                                         │PDL
 boundary)                         L5 AllReduceMHC.finalize publish ◄┘ ◄── shared_output
         └─ mHC side stream: prenorm GEMM + Sinkhorn (#464 S)      │PDL
                                    L6 AllReduceMHC collect (post, collapse, RMSNorm)
```

- **L1–L2** are the stock router. The fused router stays parked: same-harness H200
  R2 measured 6.96 vs 7.35 µs at M=6.
- **L3–L4** are si-gemm's routed-expert kernels: the dock (#460) today, or their v2
  streaming kernel, each exposing one extra output mode (see the interface below). The dock's W2
  already loads its weight fragments into registers before
  `griddepcontrol.wait`, so its weight fetch overlaps the W13 tail.
- **L5–L6** are upstream `AllReduceMHC.finalize`. It folds the top-k weighted sum,
  the shared-expert add and the TP sum into the Lamport publish, then runs the
  mHC post, collapse and RMSNorm in the PDL-chained collect. vLLM already plumbs
  this (`DeepseekV41MoE.defer_finalize` → `UnfinalizedMoEOutput` →
  `mhc_shifted_post_pre`), but only for TRTLLM MXFP4 experts.
    - The kernel is compiled in `AllReduceMHC.__init__`, which Y1 built on SM90.
    - Its finalize variant has not run on H200.

Removed launches: align, count_sort, process_input, mul_sum (taken over by the
dock), the add (taken over by finalize), and the TileLang AR and mHC pair (taken
over by #464 F).

## Savings, MODEL

Each delta is taken within one harness, so bench and graph numbers are not mixed
inside a delta.

| step | source | per layer | × layers | per step | % of 10,478.9 |
| --- | --- | --- | --- | --- | --- |
| dock W13/W2 + glue (#460) | H200 bench 36:21, Humming 92.2 → dock 82.8 (11184a0, MEASURED) | −9.4 | 40 | −376 | 3.6% |
| ″ with the current decode | si-gemm MODEL 75.7 at 36:21 | −16.5 | 40 | −660 | 6.3% |
| AR + mHC → F (#464) | Y1 H200 per boundary, 18.89 → 10.66 (MEASURED) | −8.23 | 37 | −304.5 | 2.9% |
| add → finalize (this track) | graph add 1.63 + gap 0.42 (MEASURED) | −2.05 | 37 | −75.9 | 0.72% |
| | finalize publish reads 6 × 6 rows instead of 6 (+307 KB, L2-hot) | + unmeasured | | | |
| **path total** | | −19.7 to −26.8 | | −756 to −1040 | **7.2–9.9%** |

The F row counts only the post-MoE boundaries. F's 40 attention-side boundaries
(another −329 µs MODEL) fall in the attention window.

## Launch boundaries that remain, and what removing each would save

All rows are MODEL: the measured gap, plus ramp where it is stated.

| boundary | measured now | how it would go | per step |
| --- | --- | --- | --- |
| collect → gate | gap −0.16 (already overlapped) | — | 0 |
| gate → topk | gap 0.64; fused router same-harness −0.39 | fuse (parked v2) | −0.39 × 40 = −15.6 (0.15%) |
| topk → dock W13 | gap 0.45 (as topk → align today) | PDL-launch w13 with its prologue before `griddepcontrol.wait` | ≤ −0.45 × 40 = −18 (0.17%) |
| W13 → W2 | dock is already PDL; W2 weights load before the wait | — | 0 |
| W2 → publish | gap ~0.42 (same-stream gaps above) | w2 triggers `launch_dependents` early; publish is PDL already | ≤ −0.42 × 37 = −15.5 (0.15%) |
| publish → collect | PDL inside `AllReduceMHC` (in Y1's 10.66) | — | 0 |
| aux fork and join | shared expert ends ≥ 34.66 µs early, and ≥ 25 µs early once the dock saves 9.4 | — | 0 |

**One persistent launch for the whole layer saves at most about 49 µs (0.5%)** over
the five-launch path. That doesn't justify a megakernel on its own. The time is
inside the launches, not between them.

## Where the remaining time is (per layer after the path, MODEL)

| pool | after the path | floor | above floor × 40 | owner |
| --- | --- | --- | --- | --- |
| routed GEMMs | 75.7–82.8 | 21.5 | 2.2–2.5 ms (21–23%) | si-gemm |
| router (gate + topk + gap) | 4.51 + 0.64 + 4.32 = 9.47 | 0.82 (bytes) | 346 µs (3.3%) | si-moe |
| post-MoE boundary F | 10.66 (Y1 bench) | one FlashInfer Lamport epoch, 2.6–3.1 µs (#452 body) | ~7.5 × 37 ≈ 280 µs (2.7%) | upstream kernel |

The router is the largest MoE pool that isn't a GEMM. Two candidates need a
measurement first; both are H200 work, now paused:

1. **Cold vs warm gate.** The 40 gate matrices total 157 MB, more than L2, so each
   gate GEMM reads HBM cold, at 0.87 TB/s. Proposed step 0: time the gate GEMM in
   a graph cold vs L2-warm. If warm is ≤ 2 µs, prefetch layer L's gate into L2
   from the side stream during layer L's attention, worth ≤ (4.51 − 2) × 40 ≈ 100
   µs (≤ 1%).
2. **topk at 4.3 µs** on 6 CTAs of 32 threads is pure latency. The parked v2 fused
   gate and topk and still took 6.96 µs at M=6, so fusing alone does not reach
   the floor.

The router does not clear a 2% gate without both together. Its floor is not
established.

## Interface any routed W2 kernel exposes (si-gemm owns the kernel)

Low priority (sent to si-gemm 2026-10-29). This is an optional second entry point next
to the finalized one, not a v1 change, and it must not constrain the v2 kernel. v1
examples follow.

- `Dock.apply_unfinalized(hidden_states, topk_weights, topk_ids) ->
  UnfinalizedMoEOutput | None`. It runs w13_act plus w2 without the weighted
  top-k sum tail, and returns:
    - `gemm2_permuted`: the existing BF16 scratch `y` viewed as
    `[kMaxSlots·kMaxTokens, hidden]`. Rows are dense at `hidden`, one row per
    (union slot, token), unweighted.
    - `expanded_idx_to_permuted_idx`: int32 `[M, top_k]`, `slot(topk_ids[t,k]) ·
    kMaxTokens + t`, written by the kernel that builds the union.
    - `expert_weights`: the FP32 `topk_weights` the dock already consumes. They carry
    the 1.5 scaling, because finalize is compiled with `routed_scaling_factor=1.0`.
    To verify: where the 1.5 is applied today.
- `y` is shared by every layer. finalize reads it on the same stream before the
  next layer's dock writes it, so stream order is the guard, also inside a graph.
- `w2` issues `griddepcontrol.launch_dependents` early, so the PDL publish can
  launch. The publish's own `griddepcontrol.wait` still waits for w2 to complete.
- Taken only when the dock takes (≤ 8 tokens) and M ≤ `MHC_OVERLAP_MAX_TOKENS`
  (16). `defer_moe_finalize(8)` makes `defers_finalize(M)` agree with the dock at
  capture time. Otherwise the call takes the stock finalize and add plus
  `AllReduceMHC.__call__`.
- si-moe side, under the same flag:
    - `DeepseekV41MoE.defer_finalize` also accepts dock-enabled Humming experts;
    - the Humming `apply` hook returns the unfinalized output;
    - one TP4 check extends `mhc_ar_check.py`: dock unfinalized + finalize against
    stock (dock finalized + add + `all_reduce` + TileLang mHC), within the stock
    floor. Mutant: swap two `k` in the index map.

## Not verified

- AllReduceMHC's finalize variant on H200 (only `__call__` ran, in Y1).
- The dock on H200 at the current decode (si-gemm's 75.7 is MODEL), and D in the
  6b/6c profile.
- Mixing bench deltas with graph windows assumes the deltas carry over into the
  graph.
- The finalize publish's extra row reads.
- No e2e. With GPU spend paused, nothing here is queued.
