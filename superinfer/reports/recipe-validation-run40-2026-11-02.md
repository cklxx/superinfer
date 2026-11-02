# Recipe validation, run 40 (4×H200 NVL, 2026-11-02)

Grades the [serving recipe](../docs/serving-recipe.md) validation pack on run 40. Every number is MEASURED unless it is labeled MODEL. Data is in [data/recipe-validation-run40-2026-11-02](data/recipe-validation-run40-2026-11-02/).

**Verdict:**

- **Accuracy passes:** gsm8k 248/250, long context 383/384. This is the first accuracy gate on the shipped runtime.
- **The recipe fails 21/23 on this node:**
    - The fused all-reduce + mHC (`SUPERINFER_MHC_SM90`) cannot engage on H200 NVL, because the node has no NVLink multicast.
    - The synthetic gate is 368.9 tok/s per user, 14.5% under the SXM reference (reported only).
- **The n6 arm passes.**
- **The temperature checks are mostly check-design failures,** listed below.

## Node and packs

- **Hardware:** Vast.ai 4×H200 NVL, Florida. Driver 580.178.04, SM max clock 1785 MHz.
    - `nvidia-smi topo -m` shows NV6 between every pair (bridges, no NVSwitch): [facts.txt](data/recipe-validation-run40-2026-11-02/rv/facts.txt).
    - The recipe's reference nodes are SXM, with NV18 through NVSwitch and 1980 MHz ([run 11 gpu.txt](data/h200-run11-2026-10-29/rs0/gpu.txt)).
- **Overlay:** ddba39bb = local merge 9cecfec20, made of:
    - main 99c5a6080;
    - amd #60 c5b937fe9 (temperature graph);
    - amd #64 7fc6d253b (`next_n = 6` index logits, default-off).
    - The runtime files it changes relative to 05f649a90 are in [RUNTIME_DELTA.txt](data/recipe-validation-run40-2026-11-02/rv/RUNTIME_DELTA.txt).
- **Executed pins:**
    - pair.sh 72ff9f1a;
    - rv pack a548fd08, inner SHA256SUMS 03c236c5;
    - si-gemm sub-pack 1470d6a9.
    - The later pair.sh 5cb30c29 only adds `env -u RV_OUT` to the two rv phases. RV_OUT was unset on the node, so the behaviour is the same.
- **Order** ([pair.log](data/recipe-validation-run40-2026-11-02/pair/pair.log)), BATCH DONE at 18:06 UTC:
    1. rv core, 16:34–17:20;
    2. si-gemm's #64893 phase, graded by si-gemm (INVALID: B could not start);
    3. rv arms, 17:40–18:06.
- **Pull:** every directory named `tmp/` was excluded, so the 12 files under `rv/temp/**/tmp/` are missing. They are gsm8k dataset downloads, not results. Everything else verifies against `PULL_SHA256SUMS`.

## Core: 21/23

From [compare.log](data/recipe-validation-run40-2026-11-02/rv/compare.log):

| Check | Result | Bound | Verdict |
| --- | --- | --- | --- |
| Overlay | ALIGN-NODE PASS, 19 vLLM files | — | PASS |
| Switches | all True, `BACK_HALF` False | — | PASS |
| Synthetic gate p50 | **368.9** (avg 359.9), −14.5% vs 431.6 | SXM ≥ 418.6; not applied on NVL | reported |
| Synthetic gate AL | 3.51 over 90 windows | 3.50–3.52 | PASS |
| Paths, bench and prod servers | DECODE_TOPK 1, draft-prep graph 4, ATTN_LAYER 4 ranks, MOE_GEMM 4 ranks | — | PASS |
| **MHC_SM90 log lines, bench and prod** | **0** | ≥ 1 | **FAIL ×2** |
| gsm8k, production server | **248/250 = 0.992**, invalid 0 | ≥ 241, invalid ≤ 2 | PASS |
| Long context, production server | **383/384 = 0.9974**, invalid 1; 96/96/96/95 | ≥ 381, ≥ 94 per length | PASS |

The accuracy rows are on DSpark k=5 with standard rejection. They are the first gate on 05f649a90's runtime plus #60 and #64 (default-off). Before this run, the recipe's accuracy references came only from branch stacks.

### Why MHC_SM90 is 0: no NVLink multicast

- `supports_mhc_all_reduce` (vllm/models/deepseek_v41/nvidia/ops/mhc.py) enables the fused kernel only when the custom all-reduce's `mnnvl_lamport_ag_multicast_ptr` is set. The Lamport mailbox needs multicast.
- On this node all four ranks log `SymmMemCommunicator: symmetric memory multicast operations are not supported.` ([serve-extracts.txt](data/recipe-validation-run40-2026-11-02/rv/serve-extracts.txt)).
- NVLink bridges have no NVSwitch, so there is no multicast. The gate works as designed: the path stays off, and serving stays correct.
- The same missing feature takes away the stock all-reduce's fast path at every other boundary: `FlashInfer mnnvl allreduce workspace unavailable (likely no NVSwitch multicast support); falling back to trtllm backend`.
- `ATTN_MHC_STATS` (#500) still engages: Q1 MARK `mhc_stats_log=1`.

### What the −14.5% is made of (MODEL)

368.9 / 431.6 = 0.855. The candidates, each from a measured input:

| Factor | Size | Basis |
| --- | --- | --- |
| SM clock 1785 vs 1980 MHz | up to −9.8% (1785/1980 = 0.902) | MEASURED max clocks. Upper bound: it assumes every step part scales with the SM clock, but HBM bandwidth is the same 4.8 TB/s on both SKUs. |
| Fused all-reduce + mHC off | −2.5% (1/1.026) | MEASURED gain on SXM, 391.3 → 401.6 (run 12, optimization log) |
| Remainder | −2.8% (0.855 / (0.902 × 0.975) = 0.972) | Unattributed: stock all-reduce on trtllm instead of mnnvl, the 600 W NVL power limit, driver 580 vs 595 |

Splitting the remainder needs a step profile, which this pack does not take. The speed number of record stays the SXM one; NVL rows are reported only.

## Temperature checks (#60): mechanism works, check design failed

The fix server is the production server; the off server runs with `SUPERINFER_DSPARK_TEMPERATURE_GRAPH=0`. Lines are from [serve-extracts.txt](data/recipe-validation-run40-2026-11-02/rv/serve-extracts.txt) and the [temp/](data/recipe-validation-run40-2026-11-02/rv/temp/) logs.

| Check | compare.py | What the logs show | Owner of the failure |
| --- | --- | --- | --- |
| S1 fix @0.6 | FAIL: logits_processing 1 | Stays at 1 from before the load through all 5 periodic lines; variant replays 0 → 915 → 5475. The delta over the load is 0. The one step is a startup warm-up step that predates #60 (run 12 s1b shows the same `'logits_processing': 1`). | check: should grade the delta, not the absolute count |
| S1 off @0.6 | FAIL: does not grow | One periodic line only: logits_processing 2073, 0 variant replays. That is the expected fallback. | check: "grows" needs two lines |
| Captures per rank | PASS (1, 1) on 4 ranks; off server 0 variants | — | — |
| Capture memory | n/a | The log reports "+-118 MiB" (neutral) and "+-5578…-6428 MiB" (variant); nvidia-smi falls 5538 MiB per GPU over the first 0.6 block. `torch.cuda.graph()` calls `empty_cache()` on entry, so the delta counted every cached block released then: the freed A/B snapshots on s2 (2 × 3.06 GB) and gsm8k / long-context leftovers on prod. | log metric; fixed in #60 head 5a90f4423, which empties the cache before reading the baseline |
| S2 / swap A/B | FAIL / INCONCLUSIVE, variants all N | The variant graph is captured 1 s **after** the A/B window ends on both servers (17:12:54 → :55, 17:15:20 → :21), so the window never sees a variant. | check, and #60's A/B budget. Capture is not deferred. `SUPERINFER_DSPARK_AB_STEPS` is one global budget, and requests before the 0.6 block used it up (load-s2.json: 51 drafts before the block). So every A/B step was a neutral-graph step on a non-0.6 request; no 0.6 step ran on N. The graph-only steps 2 and 8 are draft-chain tensors (known drafter nondeterminism, #475). #60 head 5a90f4423 re-arms the budget on every variant switch. |
| S4 / S5 / S6 / T=0.7 speed | S6 OUT: 1.0415 at T=1.0 | Fix = the warmed production server; off = a fresh server, whose first block triggered Triton JIT "compilation during inference". Per-block fix/off at T=1.0: 1.052 (first block), 1.021 (second). | check: cross-server, unwarmed. S4 1.0188 and S5 1.0120 cannot be read against a ~2–5% offset. |
| S8 gsm8k @0.6 off/on/off | no data | `q1_gsm8k.sh` refused off_a for `mhc_all_reduce_log=0` (the node property above), after off_a scored 0.988 (247/250). The on arm never ran. | gate: expects the multicast path |

So the evidence for #60 is mechanism only:

- variant replays grow;
- no stock fallback at T≠1 with the fix;
- one variant capture per rank;
- none with the flag off.

The paired accuracy (S8), the A/B across a variant switch, and an unbiased speed ratio are still open. si-moe has proposed a re-check on #60 5a90f4423 with two warmed servers and a ratio of ratios.

## Arm n6 (#64, default-off): PASS

From [rv-arms/compare.log](data/recipe-validation-run40-2026-11-02/rv-arms/compare.log):

- **Live:** 4 ranks map the library, exactly 1 log line per TP rank on both servers, 0 ignored warnings.
- **Synthetic:** 370.7 vs 368.9 = 1.0048. Same node, not interleaved, reported only. For scale: si-gemm's A2 rerun of the defaults on the same node gave 369.4 vs 368.9 (1.0014).
- **gsm8k:** 248/250, 0 flips vs defaults.
- **Long context:** 383/384, 0 flips.

## Changes this run asks for

- **Recipe:** NVL requirements and tolerances. See the "Requirements" and "Validation tolerances" sections of the recipe, updated in this PR.
- **Next pack:**
    - grade S1 as deltas over the load window;
    - run the speed checks fix/off on one warmed server pair, with a discarded warm-up block on each side;
    - make the Q1 gate and the verify count accept MHC_SM90 = 0 when the server logs the multicast-unsupported warning;
    - pull without excluding `tmp/`.
- **si-moe:** done in #60 head 5a90f4423, with the A/B budget re-armed per variant switch and capture memory measured after emptying the cache.
