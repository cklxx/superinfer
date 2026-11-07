# Why a MODEL misses on H200

Source: superinfer/docs/model-vs-measured.md (Missed table). One line per class.

cache state → warm harness hid weight fetch → harness-conditions
co-residency → register/smem arithmetic wrong twice → moe-co-residency
latency not bandwidth → V4.1 TP4 bytes floor 2.61 ms vs 8.2 ms step ← MODEL vs MEASURED(run 24); pipelined MoE kernel → moe-levers
workload mix → in-launch indexer flat e2e 401.2 vs 401.6 (loses below 262K ISL) ← MEASURED(run 12); real 367 vs synthetic 413 tok/s at equal step ← MEASURED(superinfer/docs/model-vs-measured.md 10-30)
proxy hardware → 4070 ratio 1.56 vs H200 1.59, ranking inverted ← MEASURED(superinfer/docs/model-vs-measured.md 10-29); indexer select fix saves 9–16 µs on 4070, +7 µs slower on H200 ← MEASURED(superinfer/docs/model-vs-measured.md 10-30)
tool bug → "host 6–8 ms ahead" withdrawn (cross-process correlation join) ← MEASURED(amd #18); TB/s 1.11× low (double pad discount) ← MEASURED(10-30)
wrong inputs → C1i scoring MODEL ~180 vs 17.6 µs/step ← MEASURED(run 25)
missing sanity check → 6× K reads would need 7.31 TB/s > 4.8 TB/s peak ← MODEL
bytes assumption → Humming W13 runs at ~0.34 TB/s warm or cold, so L2 prefetch saved nothing ← MEASURED(run 39)
