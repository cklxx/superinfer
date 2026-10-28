# The step-time model (MODEL, not a measurement)

`r6sim.py` prices every task of one rank's MPK task graph and schedules it on 128 workers, the way the persistent
kernel's static queues do. Every number it prints is MODEL; a measurement replaces it as soon as one exists.

    scripts/model/graphs.sh OUT      # OUT/r1, OUT/r6: register-only graphs, world 4, oneshot, TP, seq 2048
    scripts/model/pic.sh OUT         # the R1 / R6 step at F = 1..4 -> OUT/sim-<g>-f<F>.txt
    scripts/model/calib.sh RUN [--dspark]   # the model beside a node-profile.sh run of the same graph (H200)

- `graph_only.py` writes a register-only build's `task_graph_rank0.json` without nvcc (wire's CLI, stopped at the
  nvcc call).
- `prices.sh` holds the price set (pic.sh and calib.sh source it). Each `--set` price and each factor names its
  measurement on the line above it (docs/core-standards.md C10).
- `calib.sh` / `calib.py`: r6sim prices the node's own task graph (raw-rank0 of a node-profile.sh run: R1, or
  `--dspark` the DSpark step graph at 6 / 5 rows) and writes each task's price (`r6sim.py --dump`); calib.py reads the
  device profile of that graph and prints, per kind and for the path and work/128, the MODEL beside the MEASURED.
  `CALIB: PASS` means the comparison ran; the count of kinds off by more than 25% is the result.
- `tables/h200-run3-r1.tsv`: run 3's H200 in-graph per-kind medians, the base prices. MEASURED on 4xH200 NVL,
  fdebdb2, rank 0, R1, 95 iterations, prompt 64 + 32 tokens. That is a short context, not C9's 2048.
- `tables/sm89-cold-r{1,2,3,4,5,6,8}.tsv`: per-task us at 1..6 and 8 rows. The prices are mixed: mostly sm_89 cold-L2
  measurements, plus MODEL proxies (the allreduce rows, interpolated rows, derived rows) and ESTIMATEs. Each row's
  `source` column says which it is, and names the measurement where there is one. The nine linear / embedding /
  MoE rows of all seven tables come from one session (si-manifest, 2026-10-28, /data/tmp/si-manifest-rmatched-o3,
  the historical kernels at their original nvcc flags), so R - R1 compares like with like. Those historical kernels
  run a 1-row task on SIMT and a >1-row task on the mma, and several R2-R4 linear rows sit below R1 (q_b R1 9.72 /
  R2 7.33 us); the cause is not isolated.
- `tables/assumed-zero.tsv`: kinds priced 0 us on purpose (single bookkeeping tasks), each with its reason.
- `r6sim.py` FAILs on a `--set` key that names no kind of the graph, on a kind with no price (it was silently 0),
  and on row counts the tables lack, so none of these can pass silently. `--selftest` checks the path walk.
- PATH: the critical path is exec + hops. A task that waited for its worker steps back to the task that held the
  worker, which shows on the path as a queue blocker; the old walk booked that wait as "holding" on the waiter and
  dropped the blocker.

## Direct H200 table set (optional; step times are still MODEL)

    H200_TABLES=/path/to/run/tables bash scripts/model/pic.sh GRAPHS OUT
    H200_TABLES=/path/to/run/tables bash scripts/model/calib.sh RUN --dspark OUT
    python scripts/model/r6sim.py GRAPH/task_graph_rank0.json --h200-tables /path/to/run/tables ...

The directory holds `h200-r<R>.tsv` for any measured R in 1..8 (phase 1: 1, 5, 6). Header:
`key<TAB>us<TAB>source` plus optional `part` (0 target, 1 front, 2 draft, 3 Markov). Without `part`, rows apply
**only to part 0**; they never leak target top6/E384 prices into draft top3/E128, or target q_a_kv into the front's
smaller projection. Emit separate part rows for these shapes. `key` is `task_type/variant/output`, like the sm89
tables. `us` is the **MEASURED H200
per-task retained sample mean** (clock64 / measured SM MHz), not the full-grid cudaEvent wall time. Keep those
wall samples separately with their scope labelled. `source` identifies the kernel commit, GPU, measured clock,
compiler command, sample count, route/shape and raw timing evidence. Blank provenance, duplicate exact keys,
negative/nonfinite prices and an empty/missing table set FAIL. No measured table is shipped with this change.
The runner, not this partial-table consumer, requires every declared phase-1 kind to be measured before PASS.

- Lookup is by part, normalized output kind and the task's live row count: target/front R, draft
  `--draft-rows`, Markov R1; `--r1` still forces a kind to R1. Multiple variants of a kind within the same part use
  the maximum measured mean. This reduction is labelled **MODEL using MEASURED H200 inputs**, not an exact
  task-shape measurement; the selected row and its source are recorded. Missing part/kind/R pairs retain the **legacy MODEL**,
  explicitly listed in `R6SIM: NOTE PRICE` and dump `price_sources`; no interpolation of H200 rows. R7 has no
  legacy table, so an uncovered non-bookkeeping/non-AR task at R7 requires an explicit price or FAILs.
- A measured kind uses its H200 microseconds directly: **no x1.333, no R-minus-R1 delta/ratio, no historical
  `prices.sh` correction, no W13 busy/idle blend**. W13 measurements must therefore represent the requested layout
  and routing. A per-kind table cannot predict idle-expert probabilities for a different route.
- Existing allreduce task prices (including fused hc_post), AR skew/post, event hops, and assumed-zero bookkeeping
  remain unchanged, labelled MODEL/ASSUMED. A local HC timing must not replace the multi-PE fused AR cost. Legacy
  in-graph prices/proxies remain on uncovered kinds; no extra inferred launch or graph overhead is added to a
  measured kernel price. Source assumptions remain in `prices.sh` below.
- `--fallback-set` applies historical corrections only without a direct measurement. Explicit `--set` overrides
  either price set and takes precedence over a same-kind fallback; use it for sensitivity, not historical factors.
  `pic.sh` F=1 is today's price; F=2..4 divides W13/combine by F as a labelled MODEL assumption, including on H200.
  `CALIB_SET` is likewise explicit; it can override a measurement and is labelled in its price source.
- Without `H200_TABLES`, existing legacy summaries are unchanged. With it, `pic.sh` prints adjacent legacy/H200-backed
  step summaries and per-kind old/new mean/task and sum prices for F1 (each F has its own JSON/text dump).
  Files are `sim-<g>-f<F>.{txt,json}` and `sim-<g>-f<F>-h200.{txt,json}`.
- `calib.sh` preserves `model.{txt,json}` / `calib.txt`, adds `model-h200.{txt,json}` / `calib-h200.txt` and
  `prices.txt`: both models versus the same measured profile, plus old/new per-kind prices. `price_compare.py`
  compares the two dumps. The H200-backed step is still MODEL, not a measured end-to-end step.

## Open factors: ASSUMED, no measurement on file

| factor | where | value |
|---|---|---|
| 4070 cold -> H200 per task | r6sim.py `SM89_TO_H200` | x1.333 |
| router_gate 4070 -> H200 | pic.sh | x1.6 (2.8 -> 4.5 us) |
| 0044's norm task | pic.sh | 3.5 us |
| DSpark Markov head / embed | pic.sh | 6 / 2 us |
| AR skew per call | pic.sh `--ar` | 6 us |
| a TP W13 task = run 3's EP busy task | pic.sh `--w13` | 22.3 us |
| the MoE speed-up F | pic.sh | 1..4 |
| lm_head / linear_swapAB on sm_89 | tables | 70 / 4.0 us estimates (wgmma) |
| DSpark main proj | pic.sh | 83.2 us: run 3's o_proj rate x its bytes (MODEL proxy) |
| DSpark front / accept bookkeeping | tables/assumed-zero.tsv | 0 us |

Removed 2026-10-28: the R6 W13 x0.70 credit. It came from a probe at hidden 7168, not the release's 5120.

## Last run (2026-10-28, main d6adc0cc graphs; path / work per worker, ms)

| R | F 1 | F 2 | F 3 | F 4 |
|---|---|---|---|---|
| 1 | 6.29 / 3.69 | 5.50 / 2.97 | 5.24 / 2.73 | 5.11 / 2.61 |
| 6 | 11.62 / 8.19 | 9.22 / 6.00 | 8.42 / 5.27 | 8.01 / 4.90 |

R6 was 11.50 before the DSpark front kinds were priced (they were silently 0), and 11.58 before the matched-session
tables. The R6 F1 path: exec 11.08, of which 2.18 held a queued task's worker (q_b 0.64, hc_prenorm 0.40, shared_w13
0.35, wv 0.23, hc_split 0.22), + hops 0.54.

Calibration: at run 3's raw prices, today's R1 graph models 8.16 ms. Run 3 measured 10.77 ms, on an older graph.
Read the model as up to ~25% low.
