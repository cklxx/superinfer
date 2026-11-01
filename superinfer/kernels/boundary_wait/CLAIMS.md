# Boundary wait: CLAIMS

Owner: si-gemm. Probe of how long the early ranks wait at the Lamport mHC
all-reduce boundaries, turning run 24's rank entry spread into measured
wait. Rules: `docs/verification-protocol.md`,
`docs/optimization-rules.md` §3.6.

## Record 1: per-step poll wait at the Lamport collector (frozen 2026-11-01)

Frozen before any H200 stamp data.

**Quantity.** Every decode step, the 77 Lamport collector boundaries are
summed. At each boundary, take the max over the 4 ranks of the rank's own
poll wait:

- poll wait = the last CTA's release − the first CTA's first poll;
- release = every thread has seen all 4 ranks' fragments;
- each rank is read on its own `%globaltimer`, so no cross-GPU alignment is
  needed.

The result is the mean over the serving load's decode steps, with a 95% t
interval over 10 contiguous blocks of steps. Source:
`SUPERINFER_MHC_STAMPS` and `parse_stamps.py`.

**MODEL [L, U] = [150, 330] µs/step, central ≈ 230.**

Input (MEASURED; si-spec run 24 Nsight timeline,
`/data/tmp/run24-rank-skew.csv`, 59 decode steps):

| Collector durations summed per step | µs/step |
| --- | ---: |
| On the earliest-entering rank | 460.0 |
| On the minimum-duration rank | 268.2 |
| Difference | 191.8 |

Arithmetic:

- Central: 191.8 + 77 × 0.5 µs = 230. The 0.5 µs is one poll pass on the
  last rank (local 16-byte volatile loads), MODEL.
- U: 460.0 − 77 × 1.7 µs = 329 → 330. The 1.7 µs is the non-wait work:
  mHC post, block and cluster sums, norm stores, sentinel restore. MODEL,
  ≥ half of the minimum rank's 3.48 µs per boundary.
- L: 191.8 / 1.3 = 148 → 150. Node tracing may inflate rank skew by up to
  30% (MODEL).

**Gate.**

- The 95% CI half-width must be ≤ 85.
- The CI must meet [120, 396].
- Decision (§3.6, bar 170 µs/step = 2% of the 8.5 ms step):
    - CI lower bound ≥ 170: CONTINUE candidate for boundaries.
    - CI upper bound < 170: STOP for boundary wait. One-shot adds ≤ 74.4 (see
      below).
    - Otherwise it straddles the bar: report it and add the one-shot probe.

**Wait is not removable time.** It is the early ranks' idle time; the step's
critical path runs through the late rank. Recovering it means shortening the
late rank's preceding segment. The parser reports the late-rank share per
boundary ordinal to size that next.

**Reported, not gated:**

- entry wait = release − entry; it includes the collector's PDL wait for its
  own publisher;
- floor = min-rank poll wait;
- excess = max − min;
- the per-ordinal pattern.

### Harness link (`stamp_check.py`, 4×H200, no weights)

Two `AllReduceMHC` instances, stock and stamped.

- **Outputs:** stamped and stock outputs are bitwise equal.
- **Known answer:** in graphs of 16 boundaries at 6 rows, rank 3 sleeps D µs
  before each publish. For D = 5 and D = 20:
    - the median of the max-rank poll wait must lie within
      [D_meas − 2, D_meas + 3] µs;
    - rank 3 must be the late rank in ≥ 90% of boundaries.
- **Trigger path:** ARM → DUMP files parse, and the clock-offset bounds are
  consistent.
- **Overhead:** stock vs stamped, recording on and off, in µs per boundary.
  Reported, not gated.

### Default build

`compile_check.py` (local, sm_90a; shared-only publisher, finalize publisher
and collector): with stamps off, PTX and SASS are identical to main. With
stamps on, the SASS differs, with 3 / 3 / 5 `%globaltimer` reads. Result:
STAMPS-OFF IDENTICAL, 2026-11-01.

### One-shot all-reduce (FlashInfer): deferred

Upper bound on its wait, using release − entry ≤ kernel duration (MEASURED,
same run 24 CSV): the earliest-entering rank's one-shot durations sum to
39.0 (verify) + 35.4 (post-forward) = 74.4 µs/step.

It can change the verdict only if record 1's CI falls within [96, 170).
Instrumenting it means patching the image's FlashInfer header and forcing a
JIT build past the AOT cache.

### Results

#### Harness link: run 26, 4×H200 (MEASURED)

`stamp_check.py` passed on 4×H200 (STAMP-CHECK PASS). Source:
`/data/tmp/run26/pull/out/out/shared-probes/boundary-check/stamp_check.log`.

- **Outputs:** stamped and stock outputs are bitwise identical.
- **Known answer:**

  | Injected D | Sleep as timed | Max-rank poll wait, median | Rank 3 late |
  | --- | ---: | ---: | ---: |
  | 5 µs | 5.68 µs | 7.01 µs | 100% |
  | 20 µs | 20.69 µs | 21.98 µs | 100% |

  The floor (min-rank poll wait) is 0.58 µs.
- **Overhead:** stamped minus stock is +0.58 µs per boundary. Run 25 measured
  −0.18.
- **Globaltimers:**
    - The four timers sit 0.4–2.9 s apart, drift −0.9 to +4.3 ppm against each
    other, and step in 32 ns.
    - Offsets are consistent in every 20 ms window, with widths of about
    2.4 µs.
    - Run 25's first check used one interval over about 1 s, which this drift
    empties; offsets are now bounded per window.

#### Serving: run 26, probes-on graph (MEASURED)

The route and length probe kernels were in the graph, so these are
diagnostic numbers, not speed. Source:
`/data/tmp/run26/pull/out/out/shared-probes/boundary/parse.log`, plus
`segments.py` output in `/data/tmp/si-gemm-bw/run26-segments.txt`.

Coverage: 424 decode steps of 77 collector boundaries, 32768 common launches,
0 dropped groups.

| Per-step quantity | Mean | 95% CI | p50 | p90 |
| --- | ---: | ---: | ---: | ---: |
| Poll wait (record 1) | 207.8 µs | [204.4, 211.2] | 207.7 | 227.6 |
| Entry wait | 260.2 µs | | | |
| Floor (min-rank poll) | 57.9 µs | | | |
| Excess (max − min) | 150.0 µs | | | |

**Gate: PASS.** The CI meets [120, 396], and the half-width is 3.4 ≤ 85.
Record 1's MODEL held: it lies between L and the central 230.

**What the wait is made of** (per-rank segment = own-clock time from release
at k − 1 to stores issued at k):

- **Wait tracks the per-rank spread of the segment before the boundary,**
  boundary by boundary. Ordinals alternate:
    - ~58 µs segments (odd ordinals) have a spread of 1.5–1.6 µs and a wait of
    about 1.8 µs;
    - 76–91 µs segments have a spread of 2.6–3.3 µs and a wait of 2.3–3.1 µs;
    - long segments have a larger spread and wait (195 µs at ordinals 54, 62,
    70: spread 5.0–6.9 µs).
    - Across these the spread is about 3% of the segment.
- **Outliers:** ordinals 2 and 39 have ordinary 91 / 87 µs segments but a
  6.4 µs spread, about twice their peers'. That is a per-rank-variable
  source in those two segments.
    - Mapping ordinals to layers and sublayers needs the graph's layer-id map,
    which I have not done.
    - MODEL guess: odd ordinals match the MoE ring (55.4 µs per layer, run 12).
- **It is jitter, not a slow rank:**
    - Late-rank shares are 0.258 / 0.253 / 0.293 / 0.196.
    - The late rank repeats from one boundary to the next 0.349 of the time
    (0.25 if random).
    - Systematic imbalance (sum over ordinals of the largest per-rank mean
    segment deviation) is 18.6 µs/step.
    - Rank 2 is late 62% of the time at ordinal 42; no ordinal shows a larger
    systematic pull.

#### Sizing the CONTINUE candidate (MODEL; optimization-rules §3.6)

Wait is the early ranks' idle time. The step follows the late rank, so only
work on the late rank's path shortens it. Removable parts:

| Part | µs/step | Named change | Bound | Best demonstrated |
| --- | ---: | --- | ---: | --- |
| Systematic rank imbalance | 18.6 | rebalance per-rank work in the ordinals where one rank is consistently late (e.g. ordinal 42, rank 2) | ≤ 18.6 | none |
| Random per-rank duration jitter, about 3% of each segment | 150 − 18.6 = 131.4 | none identified. Locking clocks would target DVFS, but no slow rank shows, so DVFS is not indicated | ≤ 0.5 × 212.0 = 106 | none on this hardware |
| Floor: the last rank's own poll pass, 0.75 µs per boundary | 57.9 | a lower-latency collector poll | ≤ 57.9 | FlashInfer's Lamport one-shot runs 2.6–3.1 µs per epoch for the whole collective (run 8b). It is the same protocol, so nothing shows a faster poll |

- The jitter bound uses E[max − mean] ≈ 0.5 × E[max − min] for 4 independent
  ranks (MODEL). If every rank ran at the mean duration, the step would save
  about half the summed spread.
- Sum of the named-change bounds: 18.6 + 57.9 = 76.5 µs.
- Every bound together, including removing all jitter with no named change:
  18.6 + 106 + 57.9 ≈ 183 µs.
- Removing the whole excess plus the floor would recover 207.8 µs. That
  would require identical per-rank durations and a zero-cost poll, which no
  change provides.

**Verdict: STOP for boundary wait as a lever.**

- The named changes bound at 76.5 µs/step, under the 170 µs bar.
- The one part that could cross the bar, jitter, has no named change and no
  demonstrated reference.
- The per-step 207.8 µs is MEASURED. Its 2% bar crossing describes idle time
  on the early ranks, not removable step time.
- To reopen, a candidate would need to show either a jitter source that one
  change removes, or a collector poll faster than 0.75 µs.
