# Adaptive verification on the B base: an offline cost model, 2026-11-07

`ADAPTIVE-VERIFY-B: MODEL ceiling +151 µs/step [53, 229] against a 99 µs bar and a mechanism
measured at ~1000 µs/step on A. NOGO. One measurement would settle it: the verify graph's µs/step
on B at 5 versus 6 verify rows with drafting held at k=5.`

No device time was used. Every number is labelled MEASURED (run and source) or MODEL (formula).
Nothing here is an end-to-end claim.

## 1. Why this report exists

The optimization log has exactly one row for adaptive verification (10-30): *"about +1 ms per
step"*, on stack A at defaults 413.2 (run 15). On B there is nothing. B is a different machine
shape — the step is 4961 µs against A's ~8200 — so neither the cost nor the benefit carries over,
and the 2% bar moves with it.

**The 2% bar on B is 99 µs/step**, not the 170 µs in
[optimization-rules.md](../../superinfer/docs/optimization-rules.md) §3. That 170 is 2% of A's ~8.5 ms step; B's
step at K=5 is 4961 µs (run 58 rk5, MEASURED), so 2% is 99.2 µs.

## 2. What adaptive verification changes in the graph

Today the verify width is fixed: DSpark k=5 drafts and the target verifies **M = 6 rows** at c1
(CLAIMS.md). Adaptive verification makes the width data-dependent — verify fewer rows when the
draft is unlikely to survive. So the model is:

```
benefit = (verify rows saved) x (marginal cost of a verify row)
cost    = extra launches + one host readback per step, on the critical path
```

The token count is *not* on the benefit side. Dropping a row the draft would have passed loses that
token, so a correct scheme only drops rows that were going to be rejected anyway. That makes the
benefit a pure time saving and puts the entire risk in the predictor's accuracy.

## 3. The marginal cost of a row: MEASURED, and it is the wrong 178 µs

Run 58's K sweep is the only direct measurement of verify width on B (MEASURED, 80 requests per
arm, unpaired; [b-base-ks1-2026-11-07.md](../../superinfer/reports/b-base-ks1-2026-11-07.md)):

| arm | K | verify rows | AL | ITL p50 µs | Δ vs previous |
| --- | ---: | ---: | ---: | ---: | ---: |
| rk5 | 5 | 6 | 3.065 | 4961 | |
| rk6 | 6 | 7 | 2.869 | 5139 | +178 |
| rk7 | 7 | 8 | 3.177 | 5317 | +178 |

**+178 µs per K increment, and the two increments agree to 1 µs.** But that is *not* the marginal
cost of a verify row, and using it as one is the mistake this report exists to prevent. Raising K
grows two things at once — the report says so directly: *"The verify step grows to 7 and 8 rows,
and the drafter does more positions."* So

```
178 µs = c_v (one more verify row) + c_d (one more drafter position)       MEASURED sum
```

and adaptive verification buys only `c_v`. The drafter still runs k=5 positions; only the target's
width moves.

**Decomposing it, MODEL.** On B the non-verify graphs are 812 µs/step (run 56: n94 583, n24 181,
n49 48). On A the draft graph's 1122 node-µs splits 874 drafting / 141 target head and rejection /
108 prep (run 24), so drafting is 77.9% of it. Carrying that share to B gives 632 µs of drafting
over 5 positions, `c_d ≈ 127` µs/position, hence `c_v ≈ 51` µs/row:

| `c_d` assumed (µs/position) | `c_v` implied (µs/row) |
| ---: | ---: |
| 100 | 78 |
| **127** (A's drafting share) | **51** |
| 160 | 18 |

A low `c_v` is what the rest of the evidence predicts, because **the verify graph is weight-bound
at batch 1, so its cost is nearly flat in rows**:

- Dense GEMM, MEASURED: *"Pinned cost at 7–8 rows ≈ 6 rows"* (log 11-06, dt3r2, 1×H200).
- MoE is 34.8% of the B verify chain (run 56) and reads the same expert weights however many rows
  there are; at batch 1 there are no padding experts (run 26).
- SmallDecode MLA is 10.1% of the chain and scales with context length, not row count.

## 4. The break-even

Throughput is AL / step. Under a **perfect oracle** that knows in advance how many draft tokens
will be accepted, the width needed is `1 + n` rows, so

```
E[rows verified] = 1 + E[accepted] = AL = 3.065   (run 58 rk5, MEASURED)
rows saved       = 6 - 3.065 = 2.935
ceiling          = 2.935 x c_v
```

| `c_v` | Oracle ceiling µs/step | As % of the 4961 µs step | Clears the 99 µs bar? |
| ---: | ---: | ---: | --- |
| 18 | 53 | 1.06% | no |
| **51** | **151** | **3.05%** | yes, by 1.5× |
| 78 | 229 | 4.61% | yes, by 2.3× |

**The break-even is `c_v = 33.8 µs/row`** (99.22 / 2.935). Below that, adaptive verification cannot
clear the 2% bar on B even with a perfect predictor and a free mechanism.

Three things then eat the headroom above it:

1. **The predictor is not an oracle.** Realised benefit is `f x 2.935 x c_v` for some `f < 1`. At
   the central `c_v = 51`, `f` must exceed 0.66 just to reach the bar.
2. **The mechanism is not free.** The only measurement of it is A's ~1000 µs/step (log 10-30).
   Against the central ceiling of 151 µs that loses by **6.6×**, and against the optimistic 229 µs
   by 4.4×. The mechanism would have to get an order of magnitude cheaper before the benefit
   matters. A host readback also breaks the post-forward graph, which is the thing the draft-prep
   graph was built to avoid (log 11-01).
3. **The cheap version of the scheme is hopeless.** Dropping only the last row when position 5
   looks dead saves `0.784 x c_v` = 40 µs/step at the central `c_v` (position 5 is accepted on
   21.6% of steps, run 58 rk5). Its own break-even is `c_v = 127` µs/row, which exceeds the
   *entire* measured 178 µs per K. So only the full variable-width scheme is even arguable, and
   that is the one that needs a per-step host decision.

**Verdict: NOGO on B by model.** Consistent with K=6 and K=7 already being CLOSED (run 58) — the
sweep showed that moving the verify width in the *other* direction loses too, which is what a
near-flat `c_v` with a real `c_d` implies.

## 5. The one measurement that would settle it

**The verify graph's µs/step on B at 5 versus 6 verify rows, with drafting held at k=5, at the
served mix.** That is `c_v` directly, and it is the only quantity in §4 that is modelled rather
than measured. Everything else — the step, AL, per-position acceptance, the 178 µs sum — is
already MEASURED on B.

- If `c_v < 34 µs/row`: closed outright, no predictor can clear the bar.
- If `c_v > 34`: still needs a predictor with `f > 99.22 / (2.935 c_v)` *and* a mechanism an order
  of magnitude cheaper than A's 1000 µs/step. Measure the mechanism before building the predictor.

How to get it without a new lever: the width is already separable in a trace. Capture the verify
graph alone at two widths at the same drafting setting and difference the graph spans — run 56's
`cpath_ts.py` on `laneA/p1on2` already produces exactly this span (4287 µs per replay of the
6-row graph). One nsys window per width is enough; no serving A/B is needed, because the quantity
is a graph span, not a throughput delta.

## 6. Caveats on the inputs

- The K sweep arms are **unpaired**, on separate servers with different sampled outputs; the report
  flags this itself. AL moved non-monotonically across them (3.065 → 2.869 → 3.177), which shows
  the arms differ in load mix. The exact agreement of the two +178 µs increments is therefore
  better than the underlying data deserves, and `c_v + c_d` should be read as ±tens of µs.
- `c_d` is carried from A's draft-graph split (run 24). B's drafter graphs total 812 µs against A's
  1122, so the share may not transfer. This is the single assumption §5's measurement removes.
- Run 56's step (5211 µs) is at ~136K context with nsys overhead; run 58's 4961 µs is the
  unprofiled real160 figure used here. Using 5211 instead would raise the bar to 104 µs and the
  ceiling proportionally, changing no verdict.
