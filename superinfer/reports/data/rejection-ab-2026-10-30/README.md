# Rejection A/B, run 15 (2026-10-30)

4xH200 TP4, DeepSeek-V4.1-Flash, b1 DSpark k5, the default serving stack after #485. Real rejection had looked about 1.15 ms/step slower than synthetic: 367.0 vs 413.2 per-user tok/s p50 at AL 3.537 vs 3.51. Both numbers are MEASURED; the per-step figure was a MODEL that this run withdraws.

## Per-step GPU time is the same

MEASURED with `h200_rejection_ab.sh` under nsys (`synthetic/`, `standard/`). `timeline.txt` is `step_timeline.py --graph-kernels` with the target graph's table included; the node reran it after the anchor fix.

| | synthetic | standard |
| --- | --- | --- |
| AL in the profiled window | 3.520 (298 drafts) | 2.990 (299 drafts) |
| step median | 9074.1 us | 9108.9 us |
| target graph1178 span | 7631.6 us | 7712.3 us |
| draft graph137 span | 834.5 us | 866.9 us |
| GPU idle | 564.8 us | 517.3 us |

## The gap is per-request AL variance

MEASURED from `profile_export_aiperf.json` of run 15's synthetic e2e (dfo) and real-AL side A (#484). Both runs had the same 113 requests and total_osl 110631. Pooled rate = (avg OSL - 1) / (avg latency - avg TTFT).

| run | pooled decode tok/s | decode_duration avg | per-user p50 | per-user avg |
| --- | --- | --- | --- | --- |
| synthetic AL 3.51 | 401.7 | 2434.5 ms | 413.2 | 402.2 |
| standard rejection | 398.3 | 2455.3 ms | 367.0 | 371.1 |

Median per-user tok/s by output-length quartile, from `osl_quartiles.py` run on the node over each run's `profile_export.jsonl`:

| OSL quartile | standard | synthetic |
| --- | --- | --- |
| 9-117 | 331.0 | 395.5 |
| 117-345 | 361.9 | 412.1 |
| 364-1217 | 370.7 | 422.8 |
| 1267-6903 | 414.8 | 418.7 |

What this shows:

- Synthetic forces the same acceptance on every request.
- Real acceptance varies with content, and short requests accept less.
- The draft-weighted AL (3.537) is dominated by long requests, so the median request runs below it.
- Total decode time differs by 0.85%.
