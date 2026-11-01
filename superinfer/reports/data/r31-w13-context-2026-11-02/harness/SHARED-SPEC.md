# Repaired shared-W13 overlap diagnostic — frozen spec v1

Owner: si-moe (spec), si-gemm (implementation). Date: 2026-11-02.
Status: DESIGN ONLY; implementation, CPU validation and GPU run are not yet done.
No rental authorization is conveyed by this document. Target: next coordinator-approved single-H200 run.

## Question and frozen prediction

Does a graph-replayed shared W13 that is demonstrably still live at routes-ready delay routed W13 startup/progress, unlike run30's unvalidated eager arm?

- Primary comparison: shared minus alone at D=22, six tokens, top-k=6. Diagnostic comparison: D=1, six tokens, top-k=1. D=1 is not a normal serving top-k workload.
- Freeze MODEL prediction **[L,U]=[7,11] µs** for the paired change in `edge + wave` at D22. This reuses record 2 S7, not a revised fit to run30. D1 has the same exploratory predicted range, but never substitutes for the primary D22 gate.
- These are bounds on a diagnostic timing difference, NOT saved time, optimization gain or a confidence interval. N1–N3 optimization lower bounds remain zero.
- Reopen admission requires a VALID D22 arm and median paired growth >=7 µs. Report whether the median also lies inside [7,11]; a value above 11 misses the upper prediction even if the admission threshold is met. Negative/near-zero VALID results miss the prediction. INVALID or missing data cannot reopen or falsify the family.
- Retain prior run30 grading: S7 numerical MISS, co-run UNVERIFIED; S1 MISS. Do not rewrite history after this repair.

## Hard rules

- No rental, vastai commands, global GPU cleanup, pattern kills, or settings changes by this task. Only the coordinator launches a node job after accepting the spec and pack. Cleanup only processes started by this job.
- Run from the assigned worktree, shell starts `export TMPDIR=/data/tmp`; artifacts under /data locally. Local Python through repo .venv or uv. Remote image runtime follows the approved adapter contract.
- Fresh private aligned runtime and extension cache. Never repair global site-packages to satisfy an alignment mismatch. Refuse mismatched inputs before GPU build.
- One owned GPU job. Total node budget <=180 s including setup/build/warmup/collection/report/manifest. Every subprocess cap clipped to the same monotonic deadline; retain partial artifacts and exit nonzero when exhausted. No silent smaller sample fallback that receives VALID.
- New artifact directory/version for implementation or spec revisions. Do not edit run30 source/archive or earlier frozen claims.
- Every result labelled MEASURED with source, every estimate MODEL with formula. Unknown is null+reason, never zero. No e2e or speed claim from this instrumented diagnostic.

## Fixture and ordering

Use the existing ring and shared dense-W13 implementation/shape from the matched graph harness, not a new optimization. Same H200 launch parameters, weights, dtype, inputs, scratch and deterministic routes for each alone/shared pair. D1 must reuse the same IDs across arms, unlike the advancing-generator run30 fixture. Shared output must remain live through the join. Report the selected shared kernel and resource attributes; matching Python shapes alone is insufficient.

Build separate CUDA graphs with these dependencies:

1. Common input-ready fork: the shared side branch launches W13; the main branch launches routes-producing work.
2. The main branch produces persistent top-k IDs/weights, then launches routed ring. Ring eligibility depends only on routes-ready, never on shared completion.
3. Join the shared branch after the routed chain. Never put a side completion wait before the ring.
4. Alone uses identical main-branch producers and ring launch; shared work is omitted. Retain the same input/state restoration and cold-weight preparation.

For this <=180 s harness, use the graph-proxy route-write kernels as the explicit producer (both IDs and weights; routes-ready is the end of the last producer). This is a **graph concurrency harness**, not full serving: it omits router GEMM/top-k/hc_prenorm co-running. It tests a necessary residency mechanism, not transfer of the serving 10.6 µs MODEL. A later serving-equivalent test must substitute actual serving producers; it cannot inherit a serving label from this harness.

Warm all shared/routed/producer paths and extension/autotuning/workspaces before capture and collection. Stabilize clocks within the bounded warmup. Read-flush weights before each replay, outside the graph under study, identically for both arms. Capture removes eager Python enqueue gaps; it does not guarantee ordering across sibling graph nodes. The validity gate below establishes the required opportunity. Do not add a synthetic spinner or an after-Humming-completion event to make the check pass.

## Samples, correctness and timing

- Planned sample count: 20 paired blocks per D, alternating alone/shared order (40 replay samples per D, 80 total). This is a configuration requirement, not measured runtime. All samples instrumented; one graph replay per sample followed by synchronization and stamp extraction outside the captured graph.
- One profiler session per bounded case/block arrangement may capture multiple samples, but EVERY kernel must map unambiguously to D, arm, pair/block, replay and stream. Use host/NVTX identifiers plus graph/replay identities. Do not pair by global correlationId alone or rely on a drifting substring match.
- Record CUPTI and warp stamps for the SAME replay. Synchronize/read each replay before the next overwrites scratch. Keep unprofiled plumbing runs explicitly separate if used; never subtract their stamp medians from separately profiled duration medians.
- Ring output must be finite and bitwise equal between alone/shared for identical routes/weights (shared W13 does not alter ring inputs/output). Require this before interpreting timing. If deterministic equality is not possible, STOP and amend the spec before timing, not post-hoc tolerate differences.
- Raw stamps retain every warp's start, stream-start, end, SM ID and item count. Check expected row count, start<=stream<=end and finite nonnegative durations; fail malformed samples.
- Per replay, define span=max(end)-min(start), wave=max(start)-min(start), prologue=p50(stream)-p50(start), streaming=p50(end)-p50(stream), tail=max(end)-p50(end), edge=CUPTI ring duration-span. Units µs.
- Pair the same-replay metrics by block: delta=(edge+wave)_shared-(edge+wave)_alone. Report raw per-pair deltas, median, p10/p90, mean and uncertainty calculation if supplied. No confidence claim without its formula. Wave is not an additive partition with the listed median-based phases.
- CUPTI time and globaltimer may have different epoch origins. Compare Humming/routes/ring absolute intervals only within CUPTI; use stamp differences for span/wave. Do not directly subtract absolute CUPTI and stamp clocks without recorded calibration.

## Mandatory overlap validity gate

For every shared replay, identify the shared W13 kernel, last routes producer and ring kernel in the SAME CUPTI timeline:

`shared_live_at_routes_ready = Humming_start <= routes_ready < Humming_end`.

- Primary D22 arm is VALID only if at least 18 of the planned 20 shared replays satisfy this predicate (>=90%), all required rows/attributes/correctness checks exist, all paired samples completed, and kernel resources match the documented intended configuration. Grade D1 validity independently by the same rule.
- Missing/ambiguous event matches, unknown attributes, dropped samples, deadline truncation or no raw evidence => INVALID, not zero time and not a prediction miss.
- Report the gate fraction using ALL planned shared replays as denominator, not only retained successful events. Do not discard failed-overlap samples and report a gate on the remainder. Report all paired deltas; mark the overlap-valid subset separately without replacing the primary population.
- Save per replay: Humming start/end relative to routes-ready; ring CUPTI start/end relative to routes-ready; Humming-ring interval overlap `max(0,min(H_end,R_end)-max(H_start,R_start))`; plus stamp wave/edge separately. Zero resident overlap does not itself invalidate: ring warps may wait until Humming retires. Shared ending BEFORE routes-ready/ring eligibility is the invalid setup this gate targets.
- Classify separately: VALID+gate met; VALID+prediction miss; INVALID(reason). Do not call an INVALID arm a serving falsification or an optimization success.

## Required artifacts

- Immutable config/source/pack hashes; device name, UUID, clocks if available, driver/runtime, exact env and compile flags; alignment result.
- `kernel_events.jsonl`: every relevant CUDA event with sample identity, complete kernel name, device, stream, start/end/duration, correlation/process and graph/replay identities when exposed. Include producers, shared W13, ring and join, not only filtered ring durations.
- A retained profiler trace per capture session (or equivalent lossless CUPTI export). If the chosen profiler cannot export grid/block/register/static+dynamic shared attributes, use an approved launch-info source and retain its exact evidence; missing intended-resource proof => INVALID, not invented defaults.
- `warp_stamps.jsonl`: complete raw rows keyed to the SAME replay identity; do not save only median parts.
- `overlap.jsonl`: per-replay interval mapping, calculated gate predicate and matching reason; absent fields null+reason.
- `result.json` and concise log: counts/validity fractions, correctness, per-pair diagnostic deltas, summary, frozen [L,U] grade and no-speed disclaimer.
- `SHA256SUMS` created after all producers stop; verify checksums on the host after pull. Pullable output even on failure.

## Budget and CPU acceptance before handoff

MODEL allocation (caps, not observed timings): setup/build <=60 s + fixture/warm/capture <=50 s + collect <=40 s + report/hash/cleanup <=20 s + reserve 10 s =180 s. Fail closed if build or collection cannot fit; do not rent additional time or run a hidden retry. A fresh build may exceed this estimate: report CPU/prebuilt readiness and the uncertainty before node admission.

Before node handoff, CPU checks must cover:

1. Dependencies: fork before producer, ring not waiting on shared completion, join after; explicit graph mode and same routes in paired arms.
2. Parser rejects ambiguous/missing Humming or routes events; process/replay-qualified matching, no cross-replay event reuse.
3. Validity threshold synthetic cases: 18/20 passes, 17/20 fails; missing samples never shrink the denominator; H_end==routes_ready fails live predicate.
4. Positive/zero/negative interval overlap formulas; delayed first ring warp can coexist with valid live-at-routes-ready.
5. Same-replay CUPTI/stamp association and raw row retention; unknown resources => INVALID; malformed stamps rejected.
6. Deadline/partial-output handling and checksums; no GPU/server work merely from sourcing the entry point.
7. Grading [7,11] separately from >=7 admission and from validity; no available-data subset upgrading INVALID to PASS.

Handoff must list each rubric item met/unmet, actual CPU command/result, immutable bundle hash, estimated node timing, and explicitly state GPU work not yet run. If required launch attributes cannot be obtained with the chosen tool/budget, return BLOCKED with that reason before packing; do not relax the rule after results arrive.
