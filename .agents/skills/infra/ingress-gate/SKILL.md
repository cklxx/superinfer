---
name: ingress-gate
description: "Use when a rented run must download weights or a snapshot before it can measure anything. Decides whether the host can feed the disk fast enough to make the rental worth starting."
version: 1.0.0
---

# The download, not the GPU price, decides whether the run happens

an offer's bandwidth field is a claim → one 8xH200 node advertised **7.5 Gbps** and delivered ~**121 MB/s** aggregate even with 16 range streams ← MEASURED
476 GiB snapshot: **539 s** on a France host, never finished on a Qatar NVSwitch host at 121 MB/s (~65 min, stopped at 23 GB, budget spent) ← MEASURED
that run produced an alpha and a selftest and no bench → pick the host by download rate, not by GPU price

## The arithmetic, written into the plan before renting

`minutes = 476 x 1024 / rate_MBps / 60` ← MODEL

| aggregate rate | download | fits an 85-min cap? |
|---|---|---|
| 900 MB/s | ~9 min | yes, with setup plus a 20-min bench |
| 540 MB/s | ~15 min | at the edge |
| 300 MB/s | ~27 min | only with no compile and no second attempt |
| 121 MB/s | ~65 min | no — the bench does not happen |

refuse threshold **300 MB/s** inside the instruction, plus a byte or minute cap after which the download aborts and the instance is destroyed

## Depth

the three-region probe, stream counts, and the per-box 30-second check:
`references/probing-a-host-before-the-big-rental.md`
