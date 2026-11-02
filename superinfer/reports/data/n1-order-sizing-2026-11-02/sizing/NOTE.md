# N1 sized as a scheduling change (si-moe, 2026-11-02, CPU only)

**Question.** Shared W13 (Humming) takes about 10 µs alone but 19.9 µs in serving. If it were issued before the router, or the router ordered after it, could it finish inside the pre-routes window, and what would the router lose? No new kernel.

**Inputs (MEASURED).** Serving node traces from run 24 (`sbdn.sqlite`) and run 27 (`capture.sqlite`): 4×H200, TP4, b1 verify, 4 ranks. That gives 13,801 MoE layers, 40 per step. Times are µs from the end of the MoE input, i.e. the `LamportMHC` all-reduce + mHC kernel. Outputs are labelled MODEL where they are.

| File | Purpose |
| --- | --- |
| `window.py` | prints one layer's kernel timeline |
| `order.py` → `order.json` | per-layer timings for the router, shared W13, mHC prenorm, ring, routed end |
| `modes.py` → `modes.json` | medians by observed kernel order |
| `paired.py` → `paired.json` | each reordered layer against normal-order instances of the same layer index on the same rank |
| `dag_n1.py` → `dag_n1.txt` | µs/layer → µs/step on the run 27 DAG |

All scripts run as `python3.12 -I -B <script> …` on the image interpreter.

## Findings

1. **The router is not what slows shared W13.** The router is GateLinear, one CTA of ~4.8 µs, plus top-k, six CTAs of ~4.1 µs. In 96% of layers the FFN's mHC coefficient GEMM runs beside the shared W13. That GEMM is `tf32_hc_prenorm_gemm` on `mhc_stream` (`mhc_pre_delayed_overlap`, model.py, joined after `self.ffn`): 16 CTAs × 232,448 B, 8.4 µs, launched 0.16 µs before Humming. Humming ends 11.65 µs after that GEMM ends (median; p10–p90 9.95–13.95). The coupling looks like SM residency: neither CTA fits beside the other (MODEL).
2. **Shared W13 is already issued before the router's top-k.** Humming starts 1.5 µs after the input is ready; top-k starts at about 5. Reordering against the router changes nothing. The order that matters is against the mHC prenorm GEMM and the ring.
3. **It cannot finish inside the pre-routes window by scheduling alone.** Routes are ready at 9.15 µs. Humming alone runs 9.6–10.6 µs from a start ≥ 1.5, so it ends at 12.4–12.9, about 3.3–3.7 µs after routes even when it runs unimpeded (MEASURED, modes A/B below). The earlier N1 U of 10.6 µs assumed it finishes inside the window. That is out of reach without a faster kernel.
4. **Natural experiment.** About 4% of layers run in a different order. Medians for runs 24 / 27:

| Order | n | Humming µs | Top-k µs | Routes ready | Ring end vs same-layer normal | Routed end vs same-layer normal |
| --- | --- | --- | --- | --- | --- | --- |
| Normal: prenorm beside Humming | 8968 / 4043 | 19.9 / 19.9 | 4.1 / 4.1 | 9.15 / 9.15 | — | — |
| A: prenorm, Humming alone, then top-k | 187 / 76 | 9.8 / 9.6 | **12.1 / 11.4** | **17.3 / 16.4** | −2.0 / −4.1 | **−8.1 / −10.9** |
| B: Humming alone, prenorm after (20 µs, beside the ring) | 240 / 108 | 10.5 / 10.6 | 4.3 / 3.9 | 8.6 / 8.2 | +1.1 / −0.2 | −1.3 / −3.6 |

   - **What the router loses in order A:** top-k is starved until Humming ends, so routes arrive 7.3–8.2 µs later. The layer still ends 8–11 µs earlier.
   - **Most of A's gain is after the ring** (routed end −8 to −11 against ring end −2 to −4). The candidate mechanism is that the shared act/W2 (W2: 132 CTAs × 45,056 B) and `mhc_pre_big_fuse` no longer overlap `w2_ring`. This is a hypothesis, not attributed.
   - **This is not an experiment:** the reordered layers are self-selected. Same-layer pairing removes layer identity, but not per-step conditions such as routes and D. The spread is wide: A's p90 is +0.7 / +0.9 µs.
5. **DAG** (run 27 replay, 40 target w13_ring launches; MODEL): −1 / −4.4 / −8.1 / −10.9 µs per layer → −40 / −171 / −298 / −386 µs/step.

## Frozen bounds (µs/layer saved, serving; MODEL from MEASURED natural orders)

| ID | Change (scheduling only) | L | U | Verdict |
| --- | --- | --- | --- | --- |
| N1-A | Force order A: the mHC prenorm GEMM first, then shared W13 to completion, with ring launch (or top-k) held until shared W13 ends | −1.1 | +10.9 | PROTOTYPE-ONLY (U clears 4.4; L does not; mid ≈ 8, the same-layer median) |
| N1-B | Force order B: `mhc_stream` waits on the shared W13 end event | −1.1 | +3.6 | STOP: U < 4.4 |
| N1-R | Router after shared W13 (the request as posed) | 0 | 0 | already the case (finding 2) |

- L for N1-A is taken from B's worst ring-end median (+1.1 µs). U is A's best same-layer routed-end median. Step equivalents (DAG, MODEL): N1-A [+44, −386] µs/step; the bar is −170.
- These are not additive with N2/N3. N1-A removes the same wait A2 describes in `CLAIMS.md` §2, through ordering rather than residency.

## Does it need a serving-shaped proxy?

**Yes.** The effect lives in four co-running kernels and the post-ring contention:
- the mHC prenorm GEMM (16 × 232 KB);
- `mhc_pre_big_fuse`;
- the router and top-k;
- the shared W13 → act → W2 chain against `w13_ring` / `w2_ring`.

The run 34 proxy has none of the mHC kernels, and its baseline W13 ran alone (10.1 µs), so it cannot show the normal order at all.

A serving-shaped proxy needs:
- the `mhc_stream` fork, running the real prenorm GEMM and `mhc_pre_big_fuse` on the same input;
- the real router;
- the shared chain;
- the rings;
- the join;
- a fixed stand-in for the TP4 `LamportMHC` boundary.

Its control gate: reproduce the normal order (Humming 19.9 ± 2 µs, routes at 9.15 ± 1) before any forced order is timed.

The alternative is a serving b1 A/B with order A forced by graph edges, which is a small `model.py` change. That tests the gate that matters (e2e b1), but it needs 4×H200 and an order-frequency check in a CUPTI trace.
