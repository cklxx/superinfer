# Optimization verification protocol

Use this protocol before crediting a SuperInfer optimization or enabling it by
default. A faster isolated kernel is evidence for one link, not a serving gain.
A missing link is **unknown**, not zero. Stop at the first failed link, explain
it, and rerun that link before spending on the next one.

## 1. Freeze the claim and experiment

Before implementing or renting, record:

- Question, owner, baseline/candidate commits and the one changed switch.
- Image digest, checkpoint/tokenizer revisions, weight layout, GPU SKU/topology,
  TP size, library/compiler versions, flags, and hashes of scripts/parsers.
- Exact workload revision, ordered request keys, prompts, generation limits,
  sampling semantics, concurrency, context distribution and completion count.
- Timing boundary, population, warmup/exclusions, correctness contract and
  numerical tolerances. Allocate, compile and tune both arms before timing.
- A **MODEL** interval in microseconds per complete step, with formulas, inputs,
  expected eligible-path frequency and overlap assumptions. Price unchanged
  work too. Use demonstrated same-work hardware results for attainable targets;
  label rooflines and unmeasured assumptions separately.
- Minimum worthwhile gain, replication budget, uncertainty method and stage
  tolerances. These are **experiment policy**, not measured facts.

Use the smallest existing black-box harness that can falsify the claim. The
correctness reference is the stock vLLM module on the same inputs and real
checkpoint weights where layout, scale or routing matters. Do not import a
stand-in's behavior into the reference contract.

Synthetic acceptance benchmarks measure speed under that acceptance schedule.
They do not validate speculative probabilities, model accuracy or real acceptance.
Recorded trajectory replay is not live traffic or a task-success evaluation.

## 2. Require the complete evidence chain

**MODEL → harness → serving marks → matched step delta → end-to-end A/B.**

For each link, retain an expected interval `[L, U]`, the observed estimate and
its uncertainty interval, the population, and a source artifact. Propagate
uncertainty and measured execution frequency; never silently replace the prior
prediction with the observed result.

The following defaults are **policy thresholds**, not empirical accuracy
claims. Tighten them before the experiment when a small expected gain requires
it. A change after seeing results creates a new experiment, not a passing result.

| Link | Observable contract | Default tolerance / stop condition |
| --- | --- | --- |
| MODEL → harness | Same operation, weights, shapes, output contract, hardware and wrapper boundary | Observed saving must be positive and its uncertainty interval must intersect `[0.8L, 1.2U]`. Otherwise stop and revise the implementation or assumptions. |
| Harness → serving marks | Repeated eligible executions with matched layer/shape/context; co-running work included | Build a serving expectation from measured residency/co-run conditions. Require the same interval test. An isolated-only forecast is insufficient; stop until a co-run control explains the difference. |
| Serving marks → matched step delta | Complete step intervals, target and draft included, all streams and required communication covered | Predict critical-path saving, not summed kernel-time saving. Require the same interval test and account for every step/class used in the estimate. Unknown overlap or denominator means no pass. |
| Matched step → e2e | Same ordered completed requests, acceptance/output work and unprofiled stack | Require a compatible predicted request metric and the same interval test. The confidence interval for improvement must exclude zero and its lower bound must exceed the predeclared minimum worthwhile gain. |

Here `L > 0`. At every timed link, require a 95% interval half-width no larger
than half the predeclared minimum worthwhile saving in that link's units;
a broad interval overlapping the forecast is not a pass. If a forecast includes
no improvement or the setup cannot resolve it, stop at sizing rather than
building a nominal percentage claim. A justified
revision records the failed forecast and the cause; it does not erase the miss.

Measure total wrapper latency, including required resets, copies, routing and
joins. Keep kernel-only ablations separately labelled. Subtracting an empty
proxy is a MODEL of incremental work, not the complete serving operation.
For distributed operations, collect every rank and summarize per-sample maxima;
one fast rank is not the distributed critical path.

### Timing and counter reconciliation

Measure step periods from consistent GPU target-start boundaries, or equivalent
validated device events. Retain every interval and exclusion reason. Compute
paired differences on matched work or stratify by context/shape/route count;
do not subtract unrelated medians or mix kernel sums with wall spans.

Counters must reconcile the exact finite window: start/end draft calls,
accepted draft tokens, target tokens, request identities and scheduler steps.
Detect resets, missing endpoints and asynchronous report lag. Distinguish
prefill, first decode, steady decode, terminal steps and abandoned requests.
Different counts for target and draft graphs are not automatically fallbacks.

`decode wall / draft calls` is a **wall-time-per-draft proxy**, not GPU step
latency. `1 + accepted drafts / draft calls` is pooled acceptance for that
counter window, not the acceptance of a median-throughput request. Never divide
pooled acceptance by request tok/s p50 to manufacture a GPU step measurement.
Use counters to reconcile a traced window; without device timing, the step link
remains unknown. Counter/report tools such as [ab_real.py](../bench/ab_real.py)
need these scope checks even when their output calls a proxy “step time.”

## 3. Prove execution, not initialization

For the measured window, retain per-step counters, device marks or repeated
trace nodes, joined to request and execution descriptors. Report:

- Eligible steps, actual fast-path executions, refusals by reason, and missing
  or unclassified steps. Include preparation absent at the start of a request.
- FULL, PIECEWISE and eager modes separately for prefill/chunks and decode.
- Actual and padded token counts, draft count, layer identity, route-slot and
  distinct-expert counts, context length, KV-layout and block-update events.
- Graph and stream identities, target/draft role and the denominator for every
  reported frequency. Captured shapes do not prove all-step execution.

An import, extension build, `info_once` message, capture-time Python counter or
successful request is not a replay-frequency proof. An NCCL kernel is not by
itself evidence of collective fallback: identify the specific operation.
Do not call shared/dense Humming operations routed-expert fallback.

For a performance pass, reconcile all steps in the selected measurement window
or explicitly narrow the claim to a fully accounted subset. For a universal
path claim, require complete coverage; sampled steady graphs cannot prove it.

## 4. Validate the measurement tool before the candidate

Preserve raw SQLite or lossless interval exports before destroying a node.
Text-only category summaries cannot repair an association bug later. Save
parser hashes, schema versions, SQL/filter parameters and association coverage.

- Runtime correlation IDs are process-local. Join with process identity and
  group launches with context/device as required by the export schema. For the
  audited Nsight schema, `globalTid >> 24` matches `globalPid >> 24`; verify that
  mapping for each schema, never assume a bare correlation ID is global.
- Validate target/draft graph selection against shapes and repeated nodes.
  Node-count or largest-busy selection is a heuristic. Keep other graph classes
  and unmatched activities in accounting; never drop them into “idle.”
- Clip each interval to its measurement window, then union overlapping spans.
  Include all processes/streams relevant to that device. Kernel-free time can
  contain memcpy/memset work and is not necessarily device inactivity.
- Classify exact kernel families before broad keys such as `topk`. Retain
  unclassified kernels. A category moving between reports is not saved time.
- Check invariants per interval, not sums of category medians: exclusive wall
  plus uncovered time equals the clipped window; nothing is counted twice.
- Retain per-step output. Check an independent interval-union oracle and a
  small black-box fixture with overlapping kernels, boundary-crossing memory
  operations, another graph class, and colliding correlation IDs in different
  processes. A deliberately broken join/union must fail.

When a parser defect is found, mark every dependent population and derived
number provisional. Reparse retained raw inputs; otherwise withdraw the
claim. Unaffected request exports or direct CTA marks need not be discarded,
but their own limitations still apply. Never extrapolate a correction factor
from another trace.

## 5. Match harness and serving conditions

Use cold-L2 CUDA-graph timing by default, with a documented eviction method.
A memset immediately before launch and a read-eviction predecessor need not
leave identical machine state. Rotate buffers when appropriate and record
clock/thermal state, warmup and whether allocations or resets are included.
Never report local development-GPU timings as deployment-GPU measurements.

Reproduce the serving co-run schedule: shared experts, mHC coefficients,
collectives, cluster admission and PDL edges. Count late CTA starts and inspect
consumer readiness before blaming a stream wait. A necessary dependency is
not an avoidable stall. Removing contention can expose more serialized work
than it saves; compare the full graph, not the accelerated phase alone.

Separate diagnostics from speed runs. Capture/node tracing, stamps, checksum
reductions, sync checks and host tensor reads can perturb timing. Compare an
uninstrumented control; do not subtract a universal profiler-overhead constant.
CPU synchronization API duration is not exposed GPU idle if work overlaps it.
Use `VLLM_GPU_SYNC_CHECK=error` in the relevant correctness arm for suspected
host synchronization, not as evidence that an unmeasured speed arm is clean.

## 6. Test correctness where the decision changes

Before timing, exercise the changed operation against stock vLLM with a
predeclared tolerance and a measured repeated-reference noise floor where
needed. Include actual capture/replay and fallback boundaries, not only eager
single calls. Preserve the same sampling distribution and RNG key semantics.

Use serving inputs that make the new decision nontrivial:

- Top-k: candidate count greater than selected count, serving-width heavy ties,
  duplicate-index checks, tails and boundary widths. A short context where all
  candidates are selected cannot validate a selection optimization.
- Context-dependent paths: below/at/above the threshold, prefill-to-decode,
  block allocation/copy, graph-shape changes and request turnover.
- Speculation: real rejection/probabilities, accepted and rejected drafts, and
  a nonzero exercised acceptance population. Synthetic acceptance is speed-only.

Run the existing model accuracy gate and an operating-length gate when the
change affects long-context decisions. A saturated retrieval test only proves
that easy cases still work: use distractors/positions/difficulty where baseline
quality has headroom, keep a held-out set, and make a targeted mutant fail.
Report changed-path execution in the gate. Passing short-context gsm8k does not
validate a long-context indexer. Any correctness failure stops speed credit.

## 7. Power the A/B and pair the right requests

Use unprofiled repeated A/B runs on the same machine and pinned workload.
Alternate order (for example AB then BA), warm both arms equally and retain
failed/incomplete runs as failures, not conveniently excluded slow samples.
Pair requests by start-order position and verify identity and workload fields;
keys can repeat. Do not join by a dictionary that collapses repeated keys.

For exact-kernel comparisons require identical inputs/shapes. For serving
comparisons whose generated histories drift, predeclare the allowable drift,
report its distribution and do not call the workload token-identical. Reject
key/order mismatches; a partial common prefix is a separately labelled study,
not a successful full-run benchmark.

**Policy:** use at least three independent paired run blocks as a pilot. Use
run-block variation, not hundreds of correlated requests as independent runs.
Report paired request ratios within each block and a run-block confidence
interval for the primary metric. Fix the final sample count before the
confirmatory A/B; do not repeatedly test and stop on a favorable result.

A historical “0.4% spread” is not a standard deviation or a power calculation.
For a predeclared mean-log-ratio estimator, a planning **MODEL** is
`n ≈ ((1.96 + 0.84) × s / delta)^2` paired blocks, using pilot run-block standard
deviation `s` and minimum log-gain `delta` (normal approximation, two-sided 5%
level, 80% power). This is a planning approximation, especially weak for small
pilots. Re-estimate conservatively; for a median estimator use a suitable
run-level bootstrap/power simulation instead. Never substitute request-level
variance for run-level variance.

Require the final 95% interval half-width to be at most half the predeclared
minimum worthwhile gain, in addition to the chain's pass criteria. If the
budget cannot resolve the effect, report **inconclusive**. Do not turn a flat
result into a win by changing metrics or dropping difficult requests.

## 8. Dry-run batch control before renting

Run the actual batch entrypoint with stub executables ahead of real tools on
`PATH`, in a new temporary workspace with no GPU/cloud credentials available.
Inspect commands before execution; a syntax check alone is insufficient.
Record command/exit assertions and the batch hash. Exercise:

- Setup success and setup failure; server ready, early exit and never-ready.
- Benchmark success, nonzero exit, incomplete outputs and timeout.
- Pull/export failure and cleanup on both normal completion and signals.
- Empty/zero/unset child PID, stale PID and an unrelated live process. A stub
  must reject PID zero and unowned kills: `kill -0 0` tests a process group,
  not a finished setup child. Do not test it with real process-group signals.
- A targeted broken readiness/exit-status mutant that the dry run rejects.

Every phase has a deadline and propagates failure. Only terminate owned PIDs
or explicitly owned process groups; never pattern-kill on the shared host.
Never run downloaded scripts from an artifact directory. Use the established
uv-managed Python environment and keep heavy artifacts under `/data`.

Before release of a rental, pull raw evidence, verify checksums/completeness,
and record what could not be retained. A probe budget on an already-ready
server must not pretend to include a fresh model startup. Obtain GPU time
through the current coordinator/authorization process; this document grants
no rental or publication authority.

## 9. Close with a falsifiable record

Use one row per lever with MODEL, harness, serving, matched step and e2e results;
record the first failed/missing transition. Only compute a recovery ratio when
numerator/denominator share work, units, population and timing contract.
Otherwise write **unknown**. Keep conditional normalization labelled MODEL.

The handoff contains: What changed / switch / evidence and commands / mutant /
not verified, plus artifact hashes, tolerances, uncertainty, path coverage,
accuracy results and cost. Distinguish measured gains, stopped experiments and
held ideas. Preserve withdrawals and parser-version changes so an old theory
cannot silently return as a new optimization.
