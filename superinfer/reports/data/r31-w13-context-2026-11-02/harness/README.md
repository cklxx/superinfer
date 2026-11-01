# Run31 W13 graph-context diagnostics — frozen before GPU

Two CPU-authored diagnostics; no kernel optimization and no e2e speed claim.
Read `SHARED-SPEC.md` (immutable si-moe v1, SHA256
`b5319e85ad881bcc593ffd8476fd239a2d230ca569aafcb83f19b75eeaf4f2f2`).

## Execution contract

```bash
bash run.sh --dry-run  # CPU only, no torch import/GPU use
bash run.sh            # one idle GPU0, private runtime, fresh output/work dirs
```

`R31_PY` selects the pinned image interpreter. Output defaults to
`/workspace/out/r31`; private work to `/workspace/r31-work`.
`R31_OUT`, `R31_WORK`, `R31_GPU`, `R31_VLLM`, `R31_VLLM_DIST` override these paths.
No global site-packages writes. Alignment checks the private pristine copy before
applying the bundled overlay. Refuse an already occupied GPU or existing dirs.
No rentals, instance control, or machine-wide process cleanup. Only subprocess
groups created by this launcher are eligible for timeout cleanup.

One monotonic deadline starts on launcher entry: part A including all setup/build
<=180 seconds; entire pack <=300 seconds. Part B must finish by total deadline−3s
for final hashes. No retries extend these deadlines and missing samples are
INVALID, never silently reduced. Partial logs/traces are retained on failure.
`PULL_SHA256SUMS` is written after the final DONE line and all child processes exit.
The final hashing pass is not a subprocess; it is given a 3-second reserve rather
than assumed to have zero cost. A node with slower build/I/O can time out.

MODEL budget: setup/build up to90s, A fixture/capture/80 same-replay samples
up to80s, B40-layer fixture/capture/60 samples up to120s, hashes/exit up to10s.
These are planning estimates, not H200 measurements. They do not relax A's180s or
total300s deadlines. One stamped extension build is shared across both parts.

The local4070 uses explicitly local `R31_LOCAL_PLUMBING=1`, stages5/5 and optional
`R31_ALLOW_BUSY=1` (only for known local resident desktop process). Local output
cannot pass the H200 admission rule. Node knobs/skip-alignment overrides are
refused. GPU clocks/driver/device are recorded, not changed.

## Part A: repaired shared-arm test

Exact frozen spec in `SHARED-SPEC.md`: input-ready fork before route producers;
ring depends on routes-ready, not shared completion; join after ring. The paired
arms reuse identical fixtures, and all paths warm before capture. One graph replay
per retained profiler session with its own raw warp stamps. Planned20 pairs each
D1/top1 and D22/top6, order alternated. Ring outputs finite and bitwise equal.

Mandatory VALID: complete samples/raw artifacts/resources, unambiguous same-replay
mapping, intended H200 launch resources, and shared W13 live at routes-ready in
>=18/20 planned shared samples for that D. Unknown resources or missing rows:
INVALID. Never shrink the denominator. Resource proof comes from lossless exported
Chrome/CUPTI kernel args (grid/block/register/shared memory); an unavailable field
must not be replaced by a guess. Ring87 allocated registers round to88; both are
recorded explicitly rather than equated silently.

Frozen MODEL paired `(edge+wave)_shared − (edge+wave)_alone` **[7,11] µs**.
D22 is primary; D1 diagnostic. >=7 plus VALID admits the family for further work;
>11 misses the upper prediction despite meeting the admission threshold. A valid
negative/small value misses the prediction; INVALID cannot falsify the mechanism.
Neither admission nor the diagnostic interval is saved time.

## Part B: locate unmatched graph context at D22

Three settings, 20 complete triplets, cyclic/reversed order:

1. `standalone`: a one-layer graph (same route-copy producers and routed chain).
   Graph mode removes Python enqueue gaps. It is not a repeat of run30 eager timing.
2. `graph_no_shared`:40 layers, recorded D22/top6 route patterns, routed chain only.
3. `graph_shared`:same40 layers, full shared W13/activation/W2 branch forked after
   route copies as in the old D-sweep, joined after routed chain, shared sum retained.

`routes-d22.json` freezes the first40 D22 patterns from run26's recorded route file,
with original row indices and IDs. Each is deterministically relabelled into E64,
preserving token/expert multiplicities. Routing weights are seeded synthetic
normalized values (no recorded weights exist); this is a recorded-pattern harness,
not real-model numerics. Distinct independently seeded weights for all40 layers.

**Last-layer caveat:** the existing global SI_STAMPS banks overwrite each layer;
there is no per-launch gate. No CUDA/kernel argument changes are included. All40
CUPTI W13 durations are retained, but raw warp phases refer to layer39 only. Its
input is clamped to a shared preallocated fixture in all arms, with the same final
weights/routes; preceding39 layers still execute and stream ordering is retained.
This introduces no copy/marker kernels into the timed graph. It removes final
input-value mismatch, but is not faithful final dataflow. Graph tail has no next
layer launch/pressure and may differ from a middle layer. VERDICT text preserves
this limitation. A found split is a diagnostic, not a serving causal estimate.

### Frozen predictions and classifications

Motivation (MODEL from run30 vs29a): the old large-D kernel fit and D22-alone
point leave8.996µs unmatched context. Predict total paired last-layer
`duration(graph_shared) − duration(standalone)` in **[7,11]µs**.
This is a transfer prediction being tested, not a correction fitted after results.

For each triplet retain:

- `P = duration(graph_no_shared) − duration(standalone)`;
- `C = duration(graph_shared) − duration(graph_no_shared)`;
- `T = duration(graph_shared) − duration(standalone)`;
- paired differences of edge, wave, prologue; all raw event/stamp rows.

Grade the medians with frozen2µs resolution tolerance and70% dominance rule:

- **PREDECESSOR/LAUNCH EDGE:** T in[7,11], P>=0.70T, |C|<=2, and the paired
  predecessor `(edge+wave)` increase is at least P−2. Otherwise setup/prologue
  changes are reported but not mislabeled launch edge.
- **CO-RUNNING WORK:** T in[7,11], C>=0.70T, |P|<=2, and final shared W13 is live
  at ring CUPTI start in>=18/20 shared samples. This is part B's old after-routes
  fork opportunity check, distinct from part A's routes-ready gate.
- **UNEXPLAINED:** all evidence valid but neither rule holds, total does not
  reproduce[7,11], or shared opportunity is insufficient. Report P,C,T and phases,
  including signs; do not force a majority label or hide mixed contributions.
- **INVALID:** missing/malformed/ambiguous raw samples or failed matched-input
  output equality. Local hardware is PLUMBING ONLY, never an H200 classification.

These categories identify which controlled harness setting changed duration;
none proves all of the delta removable. `edge+wave` is a startup diagnostic, not
an additive sum with median-based prologue/streaming/tail. Event duration and warp
span must come from the same replay. Absolute CUPTI and globaltimer clocks are
never subtracted. No confidence claim from min/max or20 medians.

## Raw evidence and validation

Retain lossless profiler traces, every CUDA kernel row (name, absolute start/end,
stream, process/run/sample-qualified correlation IDs and original args), both full
warp-stamp banks per replay, sample identity/metadata, output-equality results,
per-pair deltas, counts and resource evidence. Unknown fields are null+reason.
Source/archive hashes and environment/device evidence accompany results.

CPU acceptance: all seven SHARED-SPEC rubric items; partB grade synthetic
predecessor/co-run/mixed/missing/duplicate cases; recorded route multiplicities;
deadline/owned-child cleanup; partial-output manifest hashes and syntax.
Local4070 plumbing outcome and immutable archive hash are supplied separately at
handoff, not used to edit the frozen H200 intervals.
