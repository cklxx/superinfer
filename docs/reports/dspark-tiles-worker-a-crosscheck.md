# DSpark worker A: post-commit reconciliation

Worker A committed its independent report and arithmetic as
`9c10abb11485aa79f44148b3b8d63bdfe4619cc5` before reading worker B. I then read worker B's
`CX4/docs/reports/dspark-tiles-worker-b.md` and its reproducer. At that time those files were uncommitted.
The accompanying JSON records their source hashes, the numeric reference snapshot, and the initial A values.
It is a comparison of that snapshot, not an assertion that B has finalized or committed its report. The
original independent A commit remains available unchanged in Git.

Reproduce every comparison and run the corrected acceptance checks:

```bash
export TMPDIR=/data/tmp
/home/ckl/projects/superinfer/.venv/bin/python the tile derivation (kept outside the repo, /home/ckl/agents/analysis/) --crosscheck-snapshot docs/reports/dspark-tiles-worker-a-crosscheck.json
```

```bash
export TMPDIR=/data/tmp
OPENBLAS_NUM_THREADS=1 /home/ckl/projects/superinfer/.venv/bin/python -m pytest -q tests/mpk/test_dspark_tiles_worker_a.py tests/mpk/test_v41_moe_plan.py tests/mpk/test_moe_grid.py tests/mpk/test_tma_align.py
```

For the immutable initial A source and numbers:

```bash
export TMPDIR=/data/tmp
git show 9c10abb:the tile derivation (kept outside the repo, /home/ckl/agents/analysis/)
```

The two analyses agree on expert/token counts, both uniform-routing expectations, per-card union bytes,
complete expert size, current adaptive packed grids, and the prospective tile recommendation. Both identify
that none of the requested grouped shapes is selectable in the current packed path, that exact target routes
arrive per layer, and that prefetch/grid changes alone do not implement weight reuse. Both favor replicated
routing under the supplied latency model and find no justified numeric hardware crossover.

**Correction to A's initial ledger:** I counted one extra hidden-vector read in the shared branch. The correct
shared-path coefficient is `10H+12I`, not the initially printed `12H+12I`. The initial A component boundary
also started at normalized input, while B included MoE normalization. The corrected report includes norm
weight, input/output traffic, and the norm tasks. Finally, A now counts the routing map and mask at each of
their logical producer/consumer boundaries: one write and both expert-GEMM reads. This fixes the original
single-read metadata approximation. The new CPU check enumerates actual builder stage inputs and outputs,
with routed input reads counted per expert/token pair, so this reconciliation is checked against the plan.

**The remaining byte difference is defined scope:** B explicitly excludes routing map/mask traffic. Corrected
A includes that metadata. Subtract A's generated metadata column and both ledgers agree exactly, including
per-pair weight-request accounting. Their default task counts now agree as well. The independent weight,
occupancy and tile calculations were not changed in response to B.

**Resource bounds:** B prints the staged data/barrier lower bound; A adds structure tail alignment and base
alignment headroom. Both classify only the smallest candidate as fitting the unchanged staging budget, and
neither claims compilation or occupancy proof. This difference is an accounting bound, not a shape disagreement.

**Communication:** B's basic A2A table counts vectors only, returning routed results to a home rank. A's
pair-only table additionally counts token/slot metadata. A's main comparison also includes all sharded shared
partials in the return, plus restoring the combined output to every TP rank. B also notes that restoration
requires another phase. Its pair-only table must not be treated as a complete shared-plus-routed MoE exchange.
Both ring-traffic columns are reference accounting, not measurements of NVLS fabric bytes. B attributes alpha
to NCCL; the measured-alpha document is absent from A's checkout, so A retains the supplied alpha without
independently endorsing that attribution. An AR latency is not an A2A latency measurement.

**Block policy:** B reserves a maximum-length slab for each potentially touched expert; A instead refills
contiguous expert spans inside a shared CSR arena bounded by total routed pairs. Both handle repeated routes
and an all-local owner safely. They are distinct allocation policies: A's total pair bound avoids reserving
maximum rows independently for every possible active expert. B's record also stores a route weight; A keeps
that weight in the existing top-k buffer and stages only token/slot IDs. The table reports both record and
pool sizes, including B's slab alignment. A's arrays are SoA: a row-prefix index locates each expert span
within each activation array. Its cumulative byte-accounting offset is not an input tensor pointer.

The correction changes small activation terms and normalization counts. It does not change the dominant
expert traffic, the missing runtime capabilities, or the recommendation. No worker B files were edited.

## Generated comparison

| k | initial A B/layer | corrected A B/layer | B B/layer | A metadata B/layer | initial A tasks | corrected A tasks | B tasks |
|---|---|---|---|---|---|---|---|
| 1 | 153690168.000 | 153713724.000 | 153704496.000 | 9228 | 651 | 652 | 652 |
| 2 | 265185640.000 | 265220972.000 | 265207136.000 | 13836 | 721 | 723 | 723 |
| 3 | 374946092.000 | 374993200.000 | 374974756.000 | 18444 | 761 | 764 | 764 |
| 4 | 482998633.688 | 483057517.688 | 483034465.688 | 23052 | 849 | 853 | 853 |
| 5 | 589369951.161 | 589440611.161 | 589412951.161 | 27660 | 943 | 948 | 948 |
| 6 | 694086313.549 | 694168749.549 | 694136481.549 | 32268 | 953 | 959 | 959 |
| 7 | 797173579.525 | 797267791.525 | 797230915.525 | 36876 | 1053 | 1060 | 1060 |
| 8 | 898657203.720 | 898763191.720 | 898721707.720 | 41484 | 1105 | 1113 | 1113 |

| quantity | A | B |
|---|---|---|
| stage metadata fields | token, slot | token, slot, route weight |
| staging bytes per pair | 34312 | 34316 |
| maximum per-expert capacity B | 274496 | 274560 |
| per-rank worst-case arena capacity B | 1646976 | 13178880 |
| pair A2A metadata beyond B, B per k | 84 | 0 |
