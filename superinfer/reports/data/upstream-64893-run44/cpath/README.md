# Run 44 (Italy 8×H200 SXM, GPUs 0-3, pack v3r5 fc1f189e): B grade and B's critical path (si-gemm, 2026-11-03)

All numbers MEASURED in run 44 unless labelled. B = vllm#64893 tree (382b4f475) with OURS flags + standard rejection + `decode_backend=latency_specialized`, under `nsys --cuda-graph-trace=node`.

## 1. Accuracy (B vs A′ run 44 and A run 40)

| Eval | A run 40 (NVL node) | A′ run 44 | B run 44 | Q1 gate (A40, A′44, B) |
| --- | --- | --- | --- | --- |
| gsm8k 250, c8 | 0.992 | 0.980 | 0.992 | PASS: floor 3 flips; B vs A40 net 0, flips 0; B vs A′ net +3, flips 3; mutant (−13) caught |
| gsm8k 250, c9 | | | 0.980 | PASS: B-c9 vs A40 net −3, flips 3; vs A′ net 0, flips 2 |
| gsm8k 250, T 0.6 seed 42 | | | 0.992 | PASS (vs T 0.7 A, A′; C5 is report-only) |
| longctx 384 | 0.9974 (1 invalid) | skipped (557 s < 600) | 0.9948 (1 invalid) | no A′, so no floor: B vs A40 net −1, flips 1, within 2√1 = 2.0 |

- The phase's own gate printed NO DATA: it needs `a-nsys` (skipped, 1302 s < 1500), and pack v3r5 has no branch for "A′ present, A missing". Graded here by hand with run 40's A as `off_a` (unpaired across runs and nodes).
- Files: `gates.txt` (the q1 gate output), `flips.py`.
- Verdict: B is inside the A/A′ noise on gsm8k (all three runs) and on longctx (one A run only, so that one is weaker).

## 2. Speed and AL (B only; there was no A bench)

- b-nsys/bo, real160, c1, T 0.7, OURS flags, standard rejection: ITL p50 5.30 ms, p90 5.44; tok/s/user p50 522.8; AL 2.86; 160 of 160 done.
- The bench ran after the capture window, with nsys still attached.
- Not comparable to run 43's 598.8 / AL 3.511 (B, OURS flags, synthetic sampler SYN_SPEC, agentx gate): the workload and sampler differ.
- nsys steps: 286, step median 5542.4 µs, p90 7585.8; GPU busy median 5320.9.

## 3. IdxSelect2 probe v2 (si-attn's)

`IDXSELECT2 HAZARD CONFIRMED`. C0 passes at 100K/372K/1M. C3 FAILs at all three widths. C1 FAILs or CRASHes at all three (cold too). Full line: `/data/tmp/run44/pull/out/out/gemm/idxselect2.log`. si-attn grades it.

## 4. Critical path of B's target-verify graph (the request)

- **Method:** `cpath_ts.py`. The trace has no graph edges (`CUDA_GRAPH_NODE_EVENTS` holds node ids only), so I use the run 27 rule with inferred edges:
  - preds = the previous kernel on the same stream (stream order, PDL primaries) ∪ the latest-ending kernel on another stream that ended by start + 96 ns;
  - walk back from the last end;
  - credit = end − end(binding pred), split into wait (gap before) and run. Credits telescope to the span (asserted).
- **Validation** on run 27, whose topology chain is known (`r27.md` vs `/data/tmp/run27/topo-offline/CRITICAL-PATH.md`):

  | Class | Topology chain | This rule |
  | --- | --- | --- |
  | back_half | 2037.7 | 2036–2039 |
  | w13_ring | 1650.3 | 1640–1646 |
  | w2_ring | 653.9 | 652–656 |
  | humming | 341.4 | 336–338 |
  | w13_act | 284.9 | 281–289 |
  | w2_sum | 181.0 | 181 |
  | `_dsv4_topk` | 216.2 | 113–122 |

  The one miss is `_dsv4_topk`, about 100 µs moved to "other". Class error ≤ ~1.5% of the span.
- **B target-verify:** 798 kernels per replay, 299 replays per rank, span median 4503.9 µs. Means per replay, rank 0, with ranks 1–3 in brackets. Full tables: `b44-target.md` and `.csv`.

| Class | Chain credit µs | Share | Busy sum µs | Off-chain (busy − run) | Note |
| --- | ---: | ---: | ---: | ---: | --- |
| MoE LowBatchMoE | 1501.5 (1574–1603) | 32.0% | 1631.3 | 130 | 37 of 40 layers on chain |
| DenseFp8Gemm (all) | 829.8 (822–831) | 17.7% | 1866.0 | 1043 | 147 of 200 launches on chain |
| · grid 112 c8 | 231.8 | 4.9% | 304.8 | 80 | |
| · grid 128 c8 | 221.9 | 4.7% | 626.5 | 405 | |
| · grid 160 c8 | 219.7 | 4.7% | 453.7 | 234 | |
| · grid 128 c4 | 156.3 | 3.3% | 448.4 | 292 | |
| mHC Lamport AR | 503.5 (366–400) | 10.7% | 507.6 | 9 | includes cross-rank wait |
| SmallDecode (MLA) | 316.1 | 6.7% | 632.0 | 316 | half off chain |
| **IdxSelect2** | **237.2** | 5.1% | 260.1 | 23 | 1 call, on chain |
| IdxLogits | 183.5 | 3.9% | 180.7 | 0 | |
| **CombineInvRope** | **178.4** | 3.8% | 572.1 | 394 | 69% off chain |
| QuadFinalizePublish | 146.4 | 3.1% | 68.9 | 1 | 78 µs of it is wait before it |
| **LLBf16SplitK grid 1** | **138.2** | 2.9% | 199.6 | 61 | |
| **QkvNorm grid 6** | **135.6** | 2.9% | 365.1 | 230 | |
| cooperative_topk | 115.2 | 2.5% | 113.8 | 0 | |
| cuBLAS nvjet/splitK | 73.1 | 1.6% | 152.1 | 94 | |
| other | 64.3 | 1.4% | 121.6 | 65 | |
| CuPrep3 | 57.6 | 1.2% | 58.9 | 1 | |
| **QRope grid 6** | **44.0** | 0.9% | 394.3 | 350 | 89% off chain |
| **mhc_pre_big_fuse (tilelang)** | **38.1** (59–60) | 0.8% | 547.4 | 512 | off chain |
| UnionBuild | 30.2 | 0.6% | 36.4 | 9 | |
| nccl | 29.6 (42–54) | 0.6% | 50.9 | 45 | |
| **hc_prenorm tf32 (deep_gemm)** | **29.3** | 0.6% | 666.4 | 638 | off chain |
| humming | 24.7 | 0.5% | 58.9 | 35 | |
| flashinfer mnnvl AR | 11.3 (118–122) | 0.2% | 7.0 | 0 | ranks 1–3 wait on rank 0 here |

The coordinator's candidates, placed:
- **On the chain:** MoE (1501 of 1633), DenseFp8 (830 of 1866), IdxSelect2 (237 of 260), LLBf16SplitK (138 of 200).
- **Partly on:** CombineInvRope (178 of 572), QkvNorm (136 of 365).
- **Mostly off:** QRope (44 of 394), hc_prenorm (29 of 666), mhc_pre_big_fuse (38–60 of 547). These overlap the chain: cutting them saves little until the chain shrinks.

## 5. Drafter FULL graph (`b44-postfwd.md`; kexport and the file call it "post-forward", but si-spec confirms it is the drafter FULL graph. The post-forward region ran eager at T=0.7: 24 kernels, about 318 µs span, post_forward_cudagraph.py:265)

- 94 kernels; span median 598.3 µs on rank 0 (563 on ranks 1–3).
- The chain leader is cuBLAS nvjet at 213.9 µs (36%). Within it:
  - `nvjet_sm90_tst_256x8` (grid 2×64): 85.6 µs per call. Its shape is the LM head (vocab shard 32320 ÷ 256 ≈ 126 tiles).
  - It runs twice per step: once in the post-forward graph (draft) and once eagerly outside the graphs (target).
  - No FlashInfer `mm_bf16` kernel appears in the trace, so the low-batch LM head path (`lm_head.py`) did not engage. Reason UNKNOWN.
- Feeds lever 5 (plus-si-gemm.md).

## 6. Step (rank 0)

The step median is 5542 µs = target span 4504 + post-forward 598 + eager work and gaps ≈ 440. The eager work includes the target LM head, 85.6 µs.
