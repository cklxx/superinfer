# Timing a collective so the host is not in the number

## Measuring so the host is not in the number

per-call `synchronize()` inside the loop → measures Python and dispatch, not the fabric
K back-to-back collectives, one sync per batch, CUDA events → µs per collective
a latency flat from 2.5 KB to 40 KB → a finding, not a failed measurement: the cost is per-collective overhead, so the lever is the count, not the bytes ← MEASURED
batched and host-synced agreeing within a few µs (34.7 vs 37.3) → the floor is real; wild disagreement → the host was the measurement ← MEASURED
small-size collectives do not get faster with fewer ranks → do not extrapolate a 2-GPU number to one card, or a one-node number to multi-node

quote the shape with the number: "34.68 µs per 10,240 B, 8 x H200 on one host, NV18, K=500 back-to-back, CUDA events"
a bare number → invites a re-derivation on the next box, which costs another rental
keep the harness → re-running it on the node you buy is minutes
