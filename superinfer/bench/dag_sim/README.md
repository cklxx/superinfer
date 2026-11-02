# What-if replay of the verify and post-forward graphs

This tool replays run 27's measured graph traces through the captured CUDA-graph
DAG, so we can rank prototypes before building them. It answers: "if kernel X
gets s% (or X µs) faster, how much shorter does the step get?" Work that is off
the critical path is re-timed through the DAG, so a branch that becomes critical
caps the gain. All inputs are MEASURED (run 27 node trace and topology, 4xH200,
TP4, one request, probes off). Every output is a MODEL built on those inputs.

## Files

| File | Purpose |
| --- | --- |
| `extract.py` | run 27 `capture.sqlite` + topology + join bundle → `data/run27-<role>.npz` |
| `extract_run24.py` | run 24 node trace (`sbdn.sqlite`) laid onto run 27's topology → `data/run24-<role>.npz` |
| `sim.py` | the model (`load`, `Graph.replay`, `match`, `scaler`) |
| `validate.py` | checks V0–V3 below |
| `curves.py` | step delta vs speedup for back_half, w13_ring, w2_ring, humming → `curves.csv`, `curves.svg` |
| `validate.txt`, `curves.txt` | output of `validate.py` and `curves.py` on the committed data |
| `run29a_whatif.py`, `.txt` | run 29a back_half stage and ring-fit what-ifs (section below) |
| `pipeline_whatif.py`, `.txt` | one pipelined MoE kernel per layer: merged routed chain, shared fold, R1 sensitivity (`kernels/moe_gemm/PIPELINE.md` §3) |
| `data/` | the four extracted npz files (1.9 MB), so the replay needs no pull |

Regenerating `data/` needs the run 27 pull and si-spec's join bundle
(`join_trace.py`, not in this tree); the replay itself needs only numpy.

```sh
export TMPDIR=/data/tmp; P=/data/tmp/si-gemm-run/imgpy
$P -I extract.py /data/tmp/run27/topo-offline/capture.sqlite \
    /data/tmp/run27/pull/final/out/topology-r26c /data/tmp/si-spec-critical-path \
    data/run27.npz
for r in target_verify_b1_k5 draft_post_forward; do
  $P -I extract_run24.py /data/tmp/budget-run24-raw-vf_0_om9/sbdn.sqlite \
      data/run27-$r.npz data/run24-$r.npz; done
$P -I validate.py
$P -I curves.py
```

To evaluate a what-if from Python:

```python
import numpy as np, sim
g = sim.load("data/run27-target_verify_b1_k5.npz")   # launch 0 dropped
_, base = g.replay()                                  # [rank, launch] spans, ns
_, new = g.replay(sim.scaler(g, r"^back_half_kernel$", factor=0.8))
print(np.median(new - base) / 1e3, "us")
```

`f(node, work) -> work` can do anything per node. Use `factor=0` to remove a node.
To merge A into B, give B the work A + B and A zero.

## Model

The replay runs on all 4 ranks together, in topological order:

- `base` = the latest end among the node's predecessors. Untraced event nodes
  pass this through with zero duration.
- `lambda` = start − base: the launch latency. It is negative for a PDL early
  start.
- `work` = end − max(start, base).
- A plain node ends at `base' + max(lambda, 0) + f(work)`.
- A collective node ends at `T' + f(end − T)`, where T is the latest arrival,
  max(start, base), over all ranks. The latest rank releases every rank.
  Collectives are the Lamport mHC collector (`kernel_cutlass_kernel_vllmmode_25`),
  the one-shot all-reduce and NCCL kernels.

The unmodified replay reproduces every node end exactly.

Run 27 has 26 usable launches per rank. Launch 0 is dropped; it follows
cudaProfilerStart, and rank 3 starts it 3.5 ms late. Each graph's node trace
(target verify: 883 nodes, 1104 edges; post-forward: 193 nodes, 198 edges)
matches the captured topology on every rank.

## Validation (all MEASURED inputs)

No before/after trace of a code change exists for this graph. Draft-prep, ring PR #481
and mHC-in-attention were all measured end to end only, without a node trace
and topology on both sides. Only run 27 has a topology, and only run 24
has a node trace of the same 871/174-kernel graph.

So the "predict a measured change" check is replaced by two out-of-sample
predictions:

- **V2:** each run 27 launch's own kernel times, predicting that launch's span.
- **V3:** run 24's kernel times on run 27's topology, predicting run 24's spans.
  Run 24's spans are 372 µs longer in median, and the prediction is made without
  seeing them.

In V2 and V3, launch latencies are fixed at run 27's per-node medians, so only
the kernel times carry information. Two baselines are compared:

- **chain-linear:** the median span plus the work change of the nodes on the
  median launch's binding chain;
- **median only:** no model.

Run 24's kernel order was matched to run 27's topology: only 4 of 114,460 edge
instances violate it, by at most −768 ns.

Spans in µs, per rank-launch:

| Graph | Check | n | Measured median | DAG replay \|err\| median (bias, p90, max) | Chain-linear | Median only |
| --- | --- | --- | --- | --- | --- | --- |
| target verify | V0 identity, run 27 / run 24 | 104 / 236 | 6787.6 / 7159.7 | 0 ns | | |
| target verify | V1 one typical launch | | 6787.6 | 6625.8 (−161.8) | | |
| target verify | V2 run 27 launches | 104 | 6787.6 | 19.1 (−19.1, 26.3, 55.7) | 89.2 (+89.2) | 48.0 (p90 99.4, max 292.6) |
| target verify | V3 run 24 spans | 236 | 7159.7 | 17.4 (−17.4, 25.3, 41.1) | 90.1 (+90.1) | 372.1 |
| post-forward | V0 identity | 104 / 236 | 1116.0 / 1122.1 | 0 ns | | |
| post-forward | V1 one typical launch | | 1116.0 | 1099.3 (−16.7) | | |
| post-forward | V2 run 27 launches | 104 | 1116.0 | 5.9 (−5.7) | 8.0 | 5.0 |
| post-forward | V3 run 24 spans | 236 | 1122.1 | 7.5 | 6.4 | 6.5 |

How to read the table:

- **Target verify graph.** The DAG replay predicts within 19 µs median (0.3%).
  The error is a −17 to −19 µs bias, which comes from fixing launch latencies at
  their medians. The chain-linear method is off by 90 µs: it misses
  rank-to-rank waits at the collectives. V3 is the strongest check, because it
  predicts a different run's 372 µs-longer spans to 17 µs.
- **V1.** One "typical" launch built from per-node medians comes out 162 µs
  short (2.4%). This is because the max over ranks of medians is less than the
  median of maxima, i.e. rank jitter. So do not build a median launch; replay
  all launches and take the median of the deltas, as `curves.py` does.
- **Post-forward graph.** The graph is short and almost serial. All three
  predictors are within 5–8 µs, and the DAG adds nothing there.

## Curves: step delta vs kernel speedup

`curves.py` scales the matched kernels' work by (1 − s) on every rank, in both
graphs where the kernel appears:

- back_half: 40 in verify, 3 in post-forward;
- w13_ring and w2_ring: 40 each, verify only;
- humming: 106 in verify, 10 in post-forward.

Step delta = Δverify + Δpost-forward per rank-launch, giving the median over 104
rank-launches. Baseline: the verify + post-forward spans sum to 7903.0 µs
(run 27 median).

Per-step work, MEASURED from run 27 medians:

| Kernel | Work per step | On the binding chain |
| --- | --- | --- |
| back_half | 2231.1 µs | 2177.3 µs |
| w13_ring | 1632.2 µs | 1629.9 µs |
| w2_ring | 654.8 µs | 654.8 µs |
| humming | 1529.4 µs | 386.2 µs |

![curves](curves.svg)

All values below are MODEL step deltas in µs. They are the median over
rank-launches, with p10/p90 in `curves.csv`. "Chain-linear" means s × the
on-chain work.

| Speedup | back_half | w13_ring (chain-linear) | w2_ring (chain-linear) | humming |
| --- | --- | --- | --- | --- |
| 5% | −110.1 | −81.6 (−81.5) | −33.1 (−32.7) | −19.6 |
| 10% | −220.2 | −160.6 (−163.0) | −65.9 (−65.5) | −39.0 |
| 20% | −440.2 | −300.5 (−326.0) | −130.8 (−131.0) | −78.0 |
| 30% | −660.1 | −431.6 (−489.0) | −190.6 (−196.4) | −116.6 |
| 50% | −1099.2 | −682.8 (−815.0) | −298.3 (−327.4) | −188.5 |
| Needed for −170 µs (2% start bar) | 7.7% | 10.7% | 26.4% | 44.5% |
| Removing the kernel entirely | −2176.1 | −1024.6 | −556.7 | |

For a fixed saving per instance (µs per instance → µs per step):

| Saving per instance | back_half | w13_ring | w2_ring | humming |
| --- | --- | --- | --- | --- |
| 1 µs | −42.0 | −40.0 | −40.0 | −28.2 |
| 2 µs | −84.0 | −79.4 | −79.4 | −56.2 |
| 5 µs | −210.0 | −192.5 | −192.5 | −140.2 |
| 10 µs | −420.0 | −358.3 | −358.3 | −246.6 |

What the DAG adds over chain-linear:

- **back_half is fully on the chain.** It is linear: about 22 µs per step per 1%
  speedup, or 42 µs per step per µs saved per instance (40 in verify, plus 2 of
  the 3 in post-forward).
- **The routed MoE path is capped by the shared-expert branch.** Once the
  routed path (w13_ring, w13_act, w2_ring, w2_sum, plus the router and top-k)
  gets shorter, the parallel shared-expert branch (humming → act_and_mul →
  humming) becomes the binding chain, layer by layer. At w13_ring ×0.5, about 3
  of 40 layers per launch have switched.
    - The full routed path is worth at most −1024.6 µs per step. That is the same
    figure whether w13_ring alone, both rings, or all four routed kernels go to
    zero.
    - w13_ring and w2_ring give the same per-µs gain. The marginal gain falls
    slowly as more layers switch (w13_ring, µs per step per µs saved per
    instance): 39.7 at 2 µs, 37.8 at 6, 35.8 at 10, 33.3 at 20, 31.4 at 30.
    The cap, 1024.6 µs per step, is 25.6 µs per layer on average.
    - Chain-linear overstates w13_ring at 50% by 132 µs, and w2_ring by 29 µs.
    - A prototype that shortens the routed path by more than a few µs per layer
    loses 10–20% of its chain-linear gain to the shared-expert branch, and
    cannot pass 25.6 µs per layer without a shared-expert change.
- **humming is mostly off the chain.** Of 1529 µs of work, 386 µs is on the
  chain. Its gain is close to linear on that on-chain part. At large speedups,
  other branches take over: splitKreduce, the nvjet GEMMs and
  `_fused_save_compress_norm`.

## Run 29a what-ifs: back_half stages and ring fits

`run29a_whatif.py` feeds MEASURED run 29a inputs into this replay. The inputs
are si-attn's stage medians (ratio 2, 32K and 136K) and si-moe's recorded-route
fits. Every delta below is a MODEL in µs per step.

**back_half bar.** A 1 µs cut per launch is worth 34.0 µs per step on the 32
regular verify launches plus the 3 draft launches. So clearing 170 needs 5.00 µs
a launch. It is 42.0 µs (bar 4.05 µs) if the 8 indexer-layer launches share the
stage, which has not been checked.

| Stage | Run 29a µs (32K / 136K) | Stage removed | Cut for 170 | Verdict |
| --- | --- | --- | --- | --- |
| front | 18.94 / 18.43 | −644 / −627 | 26% / 27% | PROTOTYPE-ONLY |
| MLA | 12.29 / 13.82 | −418 / −470 | 41% / 36% | STOP |
| combine | 4.86 / 4.61 | −165 / −157 | over 100% | STOP |
| wo_a | 5.63 / 5.89 | −191 / −200 | 89% / 85% | STOP |
| wo_b | 6.91 / 7.17 | −235 / −244 | 72% / 70% | STOP |

Why each verdict:

- **front.** Nothing faster has been demonstrated (attn_layer LATENCY.md §5
  row A).
    - Its weights are about 19.4 MB (MODEL: 38.6 − 19.2 MB of wo copies), so it
      runs at 1.0 TB/s, 3.9× its bytes floor.
    - The chunked F1 MODEL (−4.5 µs a launch) gives −153, or −189 across all 43
      launches.
- **MLA.** The late gather is a harness effect: serving lands it by Q-ready
  (row C). The gap to demonstrated is 2.3 µs, giving 78 µs.
- **combine.** Even removing the stage gives less than 170.
- **wo_a and wo_b.** Even at the DRAM floor the bound is 118 and 147. L2
  prefetch and issue order are closed.

The marks cover 48.6–50.2 µs of the 54.5 µs serving launch. The other 4.3–5.9
µs a launch (146–200 µs per step) is unattributed and gets no verdict.

**Ring**, at D̄ 22.48 per layer (run 26):

| What-if | Per layer | Step delta | Verdict |
| --- | --- | --- | --- |
| w13_ring fixed cost −25% / −50% / removed | −5.38 / −10.77 / −21.53 µs | −206 / −382 / −711 | PROTOTYPE-ONLY |
| w2_ring per expert at w13_ring's 3.32 TB/s | −4.08 µs | −159 | STOP |
| one fewer distinct expert per layer | −0.94 − 0.65 µs | −64 | STOP (routing, not a kernel) |

- **w13_ring fixed cost.** Removing it is capped by the shared-expert branch.
  Clearing 170 needs −4.4 µs per layer.
    - w13_ring's per-expert cost already streams at 3.32 TB/s, 82% of 4.04.
    - The intercept (21.53 µs segment, 19.27 µs kernel) is half of w13_ring at
      serving D.
- **Inputs from the D sweep.** Only the per-expert slopes and the w13_ring
  segment intercept are used. The sweep's D=22 control missed by
  +5.8 µs/layer (`docs/model-vs-measured.md`). That miss sits outside the ring
  chain and is the same at every D, so the graph intercept is not used.

## Limits

- **No SM co-residency, cache or bandwidth model.** A node's time changes only
  by its own f. Making a kernel faster never slows a concurrent branch, and
  removing a co-runner never speeds one up. Example: run 18 measured the shared
  expert slowing w13_ring by +8.25 µs, which this model cannot capture.
- **PDL edges are full dependencies**, with the measured early-start offset
  kept fixed. The early part counts as waiting, not work. A faster primary
  therefore always moves its PDL dependent by the full amount. If the
  dependent's prologue overlapped the primary, the real gain is up to that
  overlap smaller. Not bounded here.
- **Collectives sync on arrival only.** After the latest rank arrives, each
  rank's post-arrival time is as measured. Collective cost does not depend on
  how spread out the arrivals were.
- **Fixed launch latencies and topology.** Launch gaps and the graph topology
  are run 27's. Untraced event nodes take zero time. Changes that add nodes or
  change edges must be written as edits to `preds` / `order`.
- **Node-trace inflation.** Run 24 measured graph-level spans against node-trace
  spans on different samples:
    - target verify: 7087.3 vs 7154.3 µs median (node trace +0.9%);
    - post-forward: 1076.2 vs 1122.0 µs (+4.3%).
  Absolute deltas may therefore be 1–4% high.
- **One workload.** One request, b1, k5, acceptance length 3.02, temperature 0,
  probes off, run 27's context lengths. Long-context indexer work changes with
  context length; this replay does not.
- **Step delta only.** The conversion to tok/s per user is step-proportional at
  fixed acceptance: tok/s ≈ 431.6 × 7903 / (7903 + Δ), using run 27 defaults.
  That conversion is a MODEL, not an end-to-end measurement.

## Ranking prototypes

1. Write the change as `f` (scale, subtract, zero), or as an edit to the graph.
2. Read off the median step delta. It must be ≤ −170 µs to start (2% start
   bar), and the upper bound must hold under the limits above. Check especially
   whether the change adds SM contention against a concurrent branch, which this
   model would not see.
3. Before claiming anything, cross-check with the shared-expert cap, and with
   `curves.csv` p10/p90.
