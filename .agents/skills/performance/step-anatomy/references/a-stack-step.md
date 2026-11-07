# A stack step (frozen 11-03)

Source: superinfer/docs/optimization-log.md "Old stack"; superinfer/reports/decode-bottlenecks-2026-11-01.md §1/§3.

step p50 → 8196.1 µs; verify graph 7086.1 (86%); draft graph incl. draft prep 1077.3; outside both graphs 22.3 ← MEASURED(run 24)
step for drafter break-even → 8215 µs = verify 7094 + post-forward 1077 + 44; drafting 874 of the post-forward graph ← MEASURED(run 24)
verify rows µs/step → MoE ring + shared 2700.6, regular attention 1800.4, exposed dense 745.0, indexer kernels 602.7, indexer-layer attention 323.7, all-reduce + mHC 380.3, idle 208.8, router 184.1, glue 162.5 ← MEASURED(run 24 node trace)
critical path chain credit → back_half 2038 (30.0%), w13_ring 1650 (24.3%), w2_ring 654 (9.6%) of target span 6788 ← MEASURED(run 27)
verify share of step → 7187.5 of 8503.0 µs (85%) ← MEASURED(run 15)
boundary poll wait → 207.8 µs/step, CI [204.4, 211.2]; jitter, no named change ← MEASURED(run 26)
