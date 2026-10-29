# Serving with the back-half kernel: 359 tok/s per user on 4×H200 (2026-10-29)

End-to-end batch-1 speed on the pinned InferenceX setup with `SUPERINFER_ATTN_BACK_HALF=1` (#448) and
`SUPERINFER_SHARE_MLA_PLAN=1` (#435), against the 315 tok/s baseline (`h200-baseline-2026-10-29.md`). Raw data and
scripts: `data/h200-back-half-serving-2026-10-29/`. Labels: MEASURED (with the file) or MODEL (arithmetic shown).

## Setup

- Same Vast 4×H200 SXM host (Texas) as the baseline, pinned image, `run-ix.sh` server command plus the two flags,
  main 1c70f0c2b overlaid with `pack_overlay.sh` and `PYTHONPATH` on the checkout (run 10, job 6b).
- agentx-harness 1.0.12, `semianalysisai/cc-traces-weka-062126` @ 23f152f6, concurrency 1, 900 s.
- DSpark k=5 with `rejection_sample_method: synthetic`, acceptance length 3.51: the server log shows 3.49
  (`j6b-spec.txt`), the baseline's 3.46 to 3.52. So the speed is at a fixed acceptance length.
- The kernel extension was mapped in all four TP workers. That was checked on the node by the run's operator;
  it is not in the pulled files. `j6b-serve.log` has no Traceback.

## Result: +13.9% tok/s per user, ITL −12%, TTFT +10%

MEASURED, `cmp.py baseline-315-profile_export_aiperf.json j6b-profile_export_aiperf.json` (`cmp.txt`):

| metric | stat | baseline (315) | flags on |
| --- | --- | --- | --- |
| output tok/s per user | avg | 308.3 | 349.9 |
| output tok/s per user | p50 | **315.2** | **359.1** |
| output tok/s per user | p90 | 322.8 | 367.8 |
| inter-token latency, ms | avg | 3.263 | 2.883 |
| inter-token latency, ms | p50 | 3.173 | 2.785 |
| inter-token latency, ms | p90 | 3.468 | 3.038 |
| time to first token, ms | avg | 387.5 | 448.3 |
| time to first token, ms | p50 | 265.4 | 291.7 |
| time to first token, ms | p90 | 503.7 | 547.3 |
| output tok/s (total) | avg | 107.8 | 113.5 |
| requests completed | | 107 | 112 |
| benchmark duration, s | | 891.2 | 914.2 |

**This is one run each, so the run-to-run variance is not measured.** The per-request view below is the stronger
evidence on ITL.

Per request: the trace replays the same requests in the same order, so the 107 baseline requests are all in the
flags-on run. MEASURED, `match_requests.py` (`match_requests.txt`):

- ITL, ours / baseline per request: p10 0.872, p50 0.878, p90 0.900 (106 requests). Every decile is 10 to 13%
  faster, so this is not one lucky slice.
- TTFT, ours / baseline per request: p10 0.982, p50 1.077, p90 1.291 (107 requests). On the 38 requests whose
  prompt length is identical in both runs (the others differ by 1 to 3 tokens): p50 1.120 (233 → 273 ms).

## The TTFT regression is prefill, and its cause is not found

From the server's own counters (`*-server_metrics_export.csv`, MEASURED):

| | baseline | flags on |
| --- | --- | --- |
| prefix-cache hit rate (hits / queries) | 96.8% | 96.5% |
| prompt tokens computed (not cached) | 643,666 | 727,403 |
| prefill time, s (sum over requests) | 36.12 | 44.61 |
| computed tokens per prefill second | 17,820 | 16,310 (−8.5%) |
| KV cache, tokens (serve log) | 20,532,688 | 20,029,714 |

The prefix cache behaves the same in both runs, so prefill itself is about 8 to 12% slower with the flags.

What the flags change in a prefill step:

- `forward_mqa` takes the fallback: vLLM's FlashMLA prefill and `deep_gemm_fp8_o_proj`, the same kernels as stock,
  then one `copy_` of the [T, 5120] bf16 partial. `_o_proj` then all-reduces that partial instead of `wo_b`'s
  output.
- MODEL for the copy: at T = 4096 it is 2 × 42 MB per layer, about 21 µs at 4 TB/s, so 0.84 ms over 40 layers.
  Against MEASURED 56 µs of prefill per computed token (36.12 s / 643,666), about 230 ms per 4096-token chunk,
  the copy is 0.4%. It does not explain 8%.
- Plan sharing only touches the decode tile-scheduler plans.
- Not excluded:
    - the all-reduce now takes a view of the attention buffer, which could change how vLLM's compiled graph fuses
    or copies it in prefill;
    - the back half's packed weights: available KV memory went from 39.39 to 38.43 GiB per rank and the cache is
    2.4% smaller, but the hit rate did not move, so this is unlikely.

Next measurement, flags on vs off on the same host:

- a prefill-only A/B (`vllm bench latency` at a fixed 4096-token prompt and output length 1);
- nsys on one prefill step.

## Not verified

- Run-to-run variance of either configuration: one 900 s run each.
- Output quality: synthetic acceptance fixes the speculative acceptance, so this run measures speed only. The
  per-layer correctness of the flagged path is #448's harness result (40 layers × 4 ranks within vLLM's noise).
- The cause of the prefill slowdown (above).
