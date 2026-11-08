---
name: ingress-gate
description: "Use when a rented run must download weights or a snapshot before it can measure anything. Decides whether the host can feed the disk fast enough to make the rental worth starting."
version: 1.0.0
---

# Look at the host's measured download rate: below **300 MB/s** a 476 GiB snapshot cannot land inside an 85-min cap, and no GPU price rescues it ← MEASURED

An offer's bandwidth field is a claim → one 8xH200 advertised **7.5 Gbps** and delivered ~**121 MB/s** aggregate even with 16 range streams ← MEASURED.
476 GiB snapshot → **539 s** on a France host; never finished on a Qatar NVSwitch host at 121 MB/s (~65 min, stopped at 23 GB, budget spent) ← MEASURED.
That run produced an alpha and a selftest and no bench → pick the host by measured rate, not by GPU price.

`minutes = 476 x 1024 / rate_MBps / 60` ← MODEL

| aggregate rate | download | fits an 85-min cap? |
|---|---|---|
| 900 MB/s | ~9 min | yes, with setup plus a 20-min bench |
| 300 MB/s | ~27 min | only with no compile and no second attempt |
| 121 MB/s | ~65 min | no — the bench does not happen |

## Trap

The listing's bandwidth number looks like the rate → 7.5 Gbps reads as ~940 MB/s; the measured aggregate was 121 MB/s ← MEASURED.
A single stream looks fine while the aggregate collapses → measure 1 stream, then 8–16 range streams.
Discovering the rate at T+60 → the bench cannot fit; gate the download as its own step so the abort fires while the download is young.

## Boundary

Refuse threshold **300 MB/s**, written into the instruction before renting; with a byte or minute cap after which the download aborts and the instance is destroyed.
On the box, 30 s settles it: `curl -o /dev/null -w '%{speed_download}\n' <a real weight URL>`.
CN-side hosts → the GitHub release CDN stalls; fetch on a relay and `scp`, or avoid the host when choosing the offer ← MEASURED.

## Depth

the three-region probe, stream counts, and the per-box 30-second check: `references/probing-a-host-before-the-big-rental.md`
