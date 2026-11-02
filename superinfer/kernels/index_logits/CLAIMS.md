# Decode index logits claim records (verification-protocol.md)

One record per lever. Each record is frozen before its code and before its H200 run. A later change creates a new record or a dated addendum and keeps the old text.

## 1. Read the index K once per two CTAs at 6 verify rows (frozen 2026-11-02, before code)

Follows optimization-log row 90 ("Index logits reading K once per row (6×)"). The log closed gap (d) as STOP at the synthetic mean (rows 92 and 94). This record re-sizes it at the run 26 key lengths, for the cheapest exact fix.

### Problem (SOURCE, `amd/main` 0d738aee8)

- **next_n = 6 falls off the native path.** k5 verify sends 6 query rows per request. The SM90 paged logits launcher accepts only next_n ∈ {1, 2, 4} (`third_party/git/DeepGEMM/csrc/jit_kernels/impls/sm90_fp8_mqa_logits.hpp:179-181`; `vllm/utils/deep_gemm.py:640-648`).
- **The fallback reads K six times.** `_use_flattening` is true (`vllm/v1/attention/backends/mla/indexer.py:971-981`). The builder expands each request into 6 single-row items, each with its own length L−5..L and a copy of the block table row (`indexer.py:1183-1205`). DeepGEMM then streams every 64-key tile into an SM once per row.
- **The image ships the same code.** It bundles the same kernel header byte for byte (`vllm/third_party/deep_gemm/include/.../sm90_fp8_paged_mqa_logits.cuh`, `cmp` equal). Its `_C_extension.abi3.so` contains the assert string `next_n == 1 or next_n == 2 or next_n == 4`.

### What the kernel already supports (SOURCE, `deep_gemm/include/deep_gemm/impls/sm90_fp8_paged_mqa_logits.cuh`)

- **Generic over row count.** The kernel template takes `kNextN` and `kNumKVMulticast` and computes `kNextNPerCTA = kNextN / kNumKVMulticast`. Its WGMMA is `FP8MMASelector<kNextNPerCTA × kNumHeads>`, where M = 64 keys and N = rows × heads. Only the host launcher pins next_n = 4 to a 2-CTA cluster and rejects every other value.
- **The "multicast" is co-scheduling, not TMA multicast.** Each CTA issues its own K TMA. The cluster gives both CTAs the same scheduler task (`cluster_id_in_grid`), so the pair reads each tile at the same time: DRAM once, SM ingress twice.
- **Registers decide the split.** The math warpgroups get 104 registers (`kNumMathRegisters`). Index heads = 32 at our shapes (`bench_index_logits.py`: `HEADS = 32`). Per CTA:

| Rows a CTA | N | Accumulators | Weights | Fits 104? |
| --- | --- | --- | --- | --- |
| 1 (today, flattened) | 32 | 16 | 8 | yes |
| 2 (next_n = 4 on 2 CTAs) | 64 | 32 | 16 | yes |
| 3 (next_n = 6 on 2 CTAs) | 96 | 48 | 24 | yes, 72 |
| 4 (next_n = 8 padded on 2 CTAs) | 128 | 64 | 32 | yes, 96 (the heads-64 next_n = 2 footprint) |
| 6 (next_n = 6 on 1 CTA) | 192 | 96 | 48 | **no**, 144 |

- **The static asserts hold for next_n = 6 on 2 CTAs.**
    - `kNumAccum / kNumAccumPerReduce = 48 / 16 = 3 = kNextNPerCTA`.
    - The Q stage is 96 × 128 B = 12,288 B, a multiple of the 1,024 B swizzle.
    - `MMA_64x96x32_F32E4M3E4M3_SS_TN` exists in the selector.
- **The schedule kernel is generic too.** It takes any next_n on SM90: `get_paged_mqa_logits_metadata` asserts only block_kv on arch 9 (`csrc/apis/attention.hpp:430-435`), and it uses the last row's length per request. The launcher's task count is `num_sms / 2` = 66, as for next_n = 4 (`deep_gemm.py:651-660`).

### Options and MODEL bands

Kit: [`model.py`](../../reports/data/index-logits-next-n-2026-11-02/model.py) and its output [`model.txt`](../../reports/data/index-logits-next-n-2026-11-02/model.txt).

**Inputs, all MEASURED.**

- Run 29a flattened fits (attn_layer CLAIMS record 5), cold L2:
    - ratio 1: 8.19 µs + 0.1112 µs per 1K keys;
    - ratio 2: 8.75 µs + 0.1002 µs per 1K keys.
- Run 26 key lengths: 338,454 keys on 5 layers and 169,227 keys on 3 layers.
- Run 24 serving intercept: 4.40 µs.

**Formulas, all MODEL.**

- **What bounds today's call:** K bytes entering SMs. At 338K keys an SM takes 240 tiles of 8.4 KB in about 40 µs, which is 50 GB/s an SM and 6.6 TB/s in total. That is above HBM, and it matches DRAM ≤ 3.88× logical (amd #28); the rest comes from L2.
- **A call's slope:** max(b_flat × copies / 6, bytes per key / DRAM BW).
    - copies is the number of CTAs that read each tile;
    - bytes per key is 132 B of K and scale per DRAM read, plus 4 B a row of fp32 logits;
    - DRAM BW ∈ [3.0, 4.04] TB/s.
- **A second call's re-read** hits L2 in [0, 1].
- **Each extra launch** costs an intercept in [4.40, a_flat].

| Option | Exact? | Per layer at 338K (flattened 45.8) | Per layer at 169K (flattened 25.7) | **Step, run 26 lengths** | Step, real trace p50 (76K / 38K) |
| --- | --- | --- | --- | --- | --- |
| (a) next_n = 4, then next_n = 2 | yes | 31.4..48.9 | 22.2..33.7 | **[−39, +83]** | [−61, −9] |
| (a′) 2 + 2 + 2 | yes | 41.3..72.0 | 29.1..49.9 | **[−203, +13]** | [−150, −52] |
| (b) next_n = 6 on 2-CTA clusters, 3 rows a CTA | yes | 21.3..26.8 | 15.3..18.5 | **[+117, +154]** | [+20, +35] |
| (b′) pad to 8, 4 rows a CTA | yes | 21.9..27.7 | 15.6..19.0 | [+111, +150] | [+19, +34] |

All values are µs (MODEL). Step = 5 ratio-1 layers + 3 ratio-2 layers.

- **(a) needs no new kernel but does not clear the bar.** It still makes 3 ingress copies, can read DRAM twice, and adds a launch. Its band straddles zero. 2 + 2 + 2 is worse: none of the paged layouts needs it, since next_n = 2 and 4 both take the shared (B, n) block table.
- **(b) is the cheapest fix that clears ~60 µs/step.** It makes 2 ingress copies and one DRAM read, and it reaches the DRAM floor (0.0386 µs per 1K keys at 4.04 TB/s). It needs a new host launcher for DeepGEMM's unchanged kernel template, since the image's compiled launcher rejects next_n = 6. Padding to 8 (b′) has the same ingress plus 2 dead rows, a Q pad copy and wider logits, so (b) dominates it.
- **Real-trace lengths do not clear the bar.** At 76K, (b) is MODEL +20..+35 µs/step, below the bar. The lever pays at long context only; it is not claimed for the real-trace gate.
- **Not taken: upstream vllm#64893.** Its CuTe kernel reads each tile once against all R × 32 rows and folds the candidate mask. It is a new kernel, a review burden and EXTERNAL code (read only).

### Exactness (argument; the test is the falsifier)

**Logits.** For every row r, logits[r, :len_r] are bitwise equal to the flattened call's:

- **The per-element dot product doesn't change.** Each logit is one 64 × N × 128 WGMMA column, accumulated over the same 4 k-steps of 32, so it doesn't depend on N.
- **The per-row reduction is the same code.**
    - The `transform` sum runs over the same 16 accumulators, and the same weights index and the same two `shfl_xor` steps follow.
    - Row i of a CTA occupies accumulators 16i..16i+15 with the same lane layout that a 1-row CTA uses for accumulators 0..15.
    - The scales are the same.
- **Only the out-of-range columns differ.** Columns past len_r (up to the last row's length) are written with finite values where the flattened path leaves stale memory. Top-k and the V4.1 candidate mask read only [0, len_r).

**Top-k.** The arm keeps the flattened (6, 1) lengths and next_n = 1 for top-k and the candidate mask, so top-k indices are equal whenever the logits are.

### Graph capture (SOURCE)

- **Inside FULL graphs, the indexer runs only for uniform decode.**
    - With FULL_AND_PIECEWISE, FULL graphs are dispatched for uniform decode descriptors only. Every real request then has 6 tokens, and token padding is trailing rows with length 0.
    - PIECEWISE captures break around the indexer (`@eager_break_during_capture`, attn_layer DESIGN.md §2.1), so mixed batches run it eagerly.
- **Every input of the arm has a fixed address and is refreshed outside the graph.**
    - The builder writes the next_n = 6 schedule into a persistent `(67, 2)` buffer, the same pattern as today's `scheduler_metadata_buffer`.
    - The lengths are the flattened buffer viewed as `(B, 6)`.
    - The block table is the expanded buffer with row stride 6 × width.
    - The TMA descriptors capture fixed buffer addresses, exactly as DeepGEMM's own launch does.
- **Eligibility is decided on the host, at build time:**
    - flag on, SM90, next_n = 6, FP8 cache, no varlen indices, 32 heads;
    - every real request has decode_len 6, with padding trailing;
    - the number of decode tokens divides by 6.

  Any other batch takes the flattened call unchanged.

### Implementation (step 2; default-off)

- **`superinfer/kernels/index_logits/next_n6.cu`.** A torch extension (precedent: `attn_layer/back_half.py`) that instantiates `sm90_fp8_paged_mqa_logits<6, 32, 128, BLOCK_KV, true, false, 3, 3, 256, 128, 512, 2, float>` from the image's bundled DeepGEMM headers (unchanged). It builds DeepGEMM's four TMA descriptors and launches 132 CTAs in clusters of 2.
- **Switch:** `SUPERINFER_INDEX_LOGITS_NEXT_N6=1`, off unless set (not `flag()`'s SM90 default) until the H200 gate.
- **Builder:** an extra schedule (66 tasks) for eligible batches. **Indexer:** one call site in `sparse_attn_indexer`'s decode branch.
- **Tests:** extend the existing indexer tests.
    - The eligibility rules are checked on CPU.
    - On SM90 only (skipped elsewhere), logits equal the flattened call at 6 rows, and top-k indices are equal.
    - The mutant (a shifted block table stride) must fail.

### Frozen predictions (1×H200 harness: `bench_index_logits.py` extended with arms, read flush, 200 graph replays, p50)

| ID | Prediction | Basis | Gate |
| --- | --- | --- | --- |
| X1 | (b) logits[r, :len_r] `torch.equal` to flattened, all 6 rows, both layouts, every L; top-512 indices equal | exactness argument | required |
| X2 | (b) ratio-1 per-layer time at 338K in [21.3, 26.8] µs; ratio-2 at 169K in [15.3, 18.5] µs | MODEL | band |
| X3 | Step saving 5 × (flat − b)\@338K + 3 × (flat − b)\@169K ≥ **60 µs** | MODEL [+117, +154] | **go / STOP** |
| X4 | (b) slope over 32K–400K ≤ 0.055 µs per 1K keys (ratio 1). Above 0.074 (2/3 of flattened), the ingress model is wrong | MODEL | falsifier |
| X5 | (a) 4 + 2 measured too: step saving in [−39, +83] | MODEL | reported |
| X6 | Native next_n = 4 alone, slope ≤ 0.6 × flattened (it makes 2 copies for 4 rows) | MODEL | falsifier for the copies model |

- **Falsifiers.** X1 failing stops the lever (it is not exact). X4 above 0.074 or X3 below 60 is STOP. X6 failing means ingress copies don't set the slope, and the band is withdrawn.
- **Not claimed:**
    - real-trace lengths (MODEL +20..+35 µs/step);
    - heads ≠ 32;
    - FP4 index caches;
    - SM100 (native next_n there already);
    - e2e tok/s (a serving A/B follows only after X3 passes).

### Result (run 38, 1×H200, 2026-11-02): GO. X1 exact, X3 +114.8 µs/step

Evidence: [`run38/`](../../reports/data/index-logits-next-n-2026-11-02/run38/) (`out/slice.log`, `out/grade.txt`, `out/main/points.jsonl`). It is MEASURED: p50 of 200 graph replays, read flush, NVIDIA H200 (driver 580.178.04), pack v1 (SHA256SUMS sha `63252b8a…908c`), pull sums verified.

| ID | Prediction | MEASURED | Verdict |
| --- | --- | --- | --- |
| X1 | n6 bitwise equal to flat; top-512 equal | `torch.equal` on every row's own length at all 16 points; top-512 equal; the rolled-table mutant fails | **held** |
| X2 | 338K ratio 1 in [21.3, 26.8]; 169K ratio 2 in [15.3, 18.5] µs | 25.76 (flat 44.42); 17.76 (flat 24.93) | held |
| X3 | step saving ≥ 60 µs (MODEL [+117, +154]) | **+114.8 µs/step** (5 × 18.66 + 3 × 7.17) | **GO**; the MODEL band was missed low by 2.2 |
| — | real-trace p50 (MODEL [+20, +35]) | +30.0 µs/step (5 × 4.61 + 3 × 2.34) | in band, reported |
| X4 | ratio-1 n6 slope ≤ 0.055 (stop > 0.074) | 0.0531 µs per 1K keys (flat 0.1088) | held |
| X5 | 4 + 2 in [−39, +83] | +40.1 µs/step | in band, reported |
| X6 | n4 slope ≤ 0.6 × flat | 0.0469 vs 0.0653 | held |

Fitted lines over 32K–400K (MODEL fits to MEASURED points; µs + µs per 1K keys):

| Layout | flat | n6 | n4 | n4 + n2 |
| --- | --- | --- | --- | --- |
| ratio 1 | 8.27 + 0.1088 | 7.69 + 0.0531 | 7.56 + 0.0469 | 10.61 + 0.0786 |
| ratio 2 | 9.56 + 0.0949 | 7.99 + 0.0563 | 7.88 + 0.0444 | 10.94 + 0.0750 |

- **Why X3 missed its MODEL band low.** The n6 slope is a DRAM rate of 2.94 TB/s (ratio 1) and 2.77 TB/s (ratio 2) at 156 B per key. That is below the model's [3.0, 4.04] TB/s band. Both per-layer savings sit just under their band floors: 18.66 against [19.0, 24.6], and 7.17 against [7.2, 10.4]. The intercept did not grow (7.69 against flat 8.27).
- **Two extra rows cost 13% over n4.** The n6 and n4 slopes are 0.0531 and 0.0469: K is read once per cluster, and the third row per CTA adds math and logits writes only.
- **Pack lesson.** Try 1 failed at link time with `cannot find -lcuda` (`try1/il6-dry.log`): the image has only `cuda/lib64/stubs/libcuda.so`. The coordinator reran it with `LIBRARY_PATH` set, and the pack bytes did not change. #64 now links the stub explicitly (pack v2, SHA256SUMS sha `5199b91e…2c91`). Its dry run compiles and links inside the image rootfs with only versioned driver libraries bound, which reproduces v1's failure.
- **Next.** #64 stays default-off and unmerged until a 4×H200 e2e pairing against defaults, run as a si-spec arm:
    - the synthetic long-context gate;
    - the real trace;
    - gsm8k plus the long-context accuracy check with the arm on;
    - the one-time "6-row logits in use" log line on every rank.

### Addendum 2026-11-03: e2e (run 40, 4×H200 NVL, si-spec arm)

Evidence: [`run40/`](../../reports/data/index-logits-next-n-2026-11-02/run40/) (`compare.log`, `pair.py` / `pair.txt`). It is MEASURED on one node, H200 NVL. The fused mHC all-reduce did not engage there (no NVLink multicast). Overlay: main + #60 + #64 at 7fc6d253b.

| Check | MEASURED | Verdict |
| --- | --- | --- |
| Arm live | extension mapped on 4 ranks; "6-row logits in use" exactly once on each of TP0–3, bench and prod servers; 0 "ignored" warnings | PASS |
| Synthetic gate p50 (agentx, conc 1) | 370.7 vs 368.9 tok/s (1.0048); avg 360.7 vs 359.9. Same node, sequential, not interleaved | reported |
| Same, paired per request (111 pairs, k-th occurrence of each key) | median on/off **1.0053**, CI95 [1.0035, 1.0075] | gain |
| Paired, ISL ≥ 100K (78 pairs) | **1.0073**, CI95 [1.0037, 1.0110] | gain |
| Paired, ISL < 100K (33 pairs) | 1.0006, CI95 [0.9959, 1.0054] | no change |
| gsm8k, arm on | 248/250 vs defaults 248; 0 flips | PASS |
| Long context, arm on | 383/384 vs defaults 383; 0 flips | PASS |

- **The gain scales with key length, as the mechanism says.** Short requests are flat, and requests at or above 100K gain 0.7%. A server-order offset would move every length alike, so the split argues against one. MODEL from the run 38 lines: about 62 µs on a ~7.9 ms step at 161K keys, ≈ +0.8%.
- **Not yet measured:**
    - an interleaved A/B;
    - an SXM node with the mHC path engaged;
    - the real-trace pairing, which this run did not run.
- **Cost not in the tok/s.** At first use, each rank JIT-builds the extension (about 50 s on the build box), into `SUPERINFER_INDEX_LOGITS_BUILD`.

### Addendum 2026-11-03: default-on

- **Merged default-on.** #64 merged as a97f2ce3b, on the run 38 and run 40 evidence above.
    - The switch is `flag("SUPERINFER_INDEX_LOGITS_NEXT_N6", needs_superinfer=True)`, and `=0` turns it off.
    - A header-pin mismatch, a failed build and every ineligible shape keep the flattened call.
- **Still open: the confirmation pair.** An interleaved synthetic + real-trace pair against `=0` rides on the next 4×H200 rental. A loss there reverts the default.
