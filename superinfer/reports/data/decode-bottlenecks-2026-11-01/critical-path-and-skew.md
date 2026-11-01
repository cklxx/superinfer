# Decode collective arrival skew and critical-path observability

2026-11-01. Run24 retained-data measurement; run25 capture preparation. No new GPU execution or rental. Prefill excluded.

## Run24 result: arrival skew measured; causal waiting remains unknown

**MEASURED, profiler timestamp domain:** across 59 complete decode periods, the sum of first-to-last kernel-entry spreads over the 88 all-reduce/mHC collector boundaries is **304.437492 µs/step mean**, **299.459 µs p50**, **330.8546 µs p90**. This is **not 304 µs of measured polling, device idle, removable latency, or a critical-path gain**. Sum and interval union happen to coincide because these entry intervals do not overlap; that does not establish causality or prevent repeatedly counting propagated skew.

| Boundary family | Boundaries/step | Samples | Entry spread mean µs | p50 µs | p90 µs | p99 µs | max µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target Lamport/mHC collector | 77 | 4543 | 3.412031 | 2.576 | 7.2942 | 10.72304 | 16.992 |
| Target one-shot all-reduce | 4 | 236 | 6.549352 | 4.315 | 9.2035 | 26.39125 | 349.643 |
| Post-forward one-shot all-reduce | 7 | 413 | 2.216245 | 1.781 | 4.2072 | 6.90024 | 7.652 |
| Target shared-output publisher (diagnostic; excluded from total) | 77 | 4543 | 3.410406 | 2.583 | 7.303 | 10.77432 | 16.608 |

Mean total decomposes additively on the same periods into **288.923780 µs target + 15.513712 µs post-forward**. First period is retained, not silently trimmed: 630.970 µs sum, including a 349.643 µs initial target one-shot entry spread. **Sensitivity only**, omitting that entire first period: 58-period mean **298.807621 µs**, p50 **299.3645 µs**, range **261.453–350.974 µs**. No claim that omitting it estimates an unbiased steady-state distribution.

Every per-boundary ordinal has its own distribution in JSON `per_boundary`; raw four-rank starts/ends and per-step totals are in CSV. Ordinals are family-local execution order, not asserted layer numbers. Largest collector mean is ordinal2 at 7.548068 µs (p50 7.656, max16.992); post-forward first one-shot mean4.873169 µs (p505.084). Do not sum boundary medians.

### Population and identity checks

Source: `/data/tmp/run24/pull/out/out/sbd/sbdn.sqlite.gz`, SHA256 `216ba4c867252c31fdcab960639576007c38ce88bf91fba1054da942fcf35c2b`.

Read-only extracted database: `/data/tmp/budget-run24-raw-vf_0_om9/sbdn.sqlite`. All four devices contain 60 target graphs of871kernels and60 post-forward graphs of174kernels. Distributions use the first59 matched pairs, each with the following target-start boundary available; the final pair remains in raw CSV and causality checks, not primary summaries. Target and post-forward graphs are disjoint and ordered on each rank. Each family is temporally non-overlapping within a rank, although CUDA graph scheduling assigns multiple streams.

Runtime joins are **process-qualified**: `(globalTid >> 24, correlationId)` versus `(globalPid >> 24, correlationId)`, then context/device/graph-qualified grouping. Graph node sets, full names, dimensions and streams are stable over every replay per rank. Matched boundary ordinals additionally require equal `graphNodeId`, full name and launch shape across all four ranks; this is not name-only matching. A count, node-order, identity, causality or completeness mismatch fails closed.

Reproduce from `/data/tmp/wt-si-spec`:

```bash
export TMPDIR=/data/tmp
.venv/bin/python -I /data/tmp/run24-rank-skew.py \
  /data/tmp/budget-run24-raw-vf_0_om9/sbdn.sqlite \
  /data/tmp/run24-rank-skew
```

Artifacts:
- `/data/tmp/run24-rank-skew.py` SHA256 `ed5682736e9fc97e9c87b8f0596edb59486422b9e34391bd478b6a1a33f4374d`.
- `/data/tmp/run24-rank-skew.json` includes database hash, clock checks, distributions and limitations.
- `/data/tmp/run24-rank-skew.csv`: all60pairs, four-rank timestamps per boundary.
- `/data/tmp/run24-rank-skew-steps.csv`:59matched full-period summaries.
- `/data/tmp/run24-rank-skew-validation.py`: CPU-only in-memory SQLite mutants both rejected: rank3 clock shifted +1000 µs fails collective causality; one collector node identity altered fails stable-node validation. Retained database is never modified. Successful baseline and rejected mutants are parser checks, not independent physical-clock calibration.

### Clock alignment checked, precision not independently calibrated

All4H200s share one Nsight session/VM timeline (`vmId=281474976710656`), one session start (`2026-10-31T16:54:36UTC`; system-clock start775298252957764ns), and capture metadata `DISABLE_TIME_SYNC=false`. Export is Nsight Systems2026.3.2.476/schema3.28.0; diagnostics identify CUPTI13.4 and legacy software-instrumented tracing, not CUDA hardware tracing. CUPTI's `cuptiGetTimestamp` contract in `/opt/cuda/targets/x86_64-linux/include/cupti_activity.h:11386–11418` says timestamps are normalized to the activity-record start/end domain and reported in nanoseconds; this supports the units, not an error bound on this capture.

Every grouped GPU kernel starts after its process-qualified CPU launch API entry. For all **660matched one-shot boundaries** across60pairs, no rank completes before the latest peer enters; minimum margin is **2.492 µs**. This is a necessary collective-causality sanity check: a one-shot rank must publish from this invocation before peers can consume it. It supports the normalized common timeline and rejects gross offsets/mismatching, but does **not** independently measure clock calibration error or validate sub-microsecond differences. µs values above are explicitly profiler-domain observations, not a claim of nanosecond physical accuracy.

Capture diagnostics report102incomplete CUPTI events dropped at stop on one rank and generic buffer/completeness warnings. The selected 60+60 graphs have complete identical kernel-node sets on every rank, and primary summaries exclude the terminal pair; this avoids claiming the entire trace is lossless. Instrumented node-trace execution is not interchangeable with uninstrumented graph timing.

### Why “the wait it causes” is not identifiable here

- Kernel start records the first CTA's execution, not all CTA arrivals, entry into the spin loop or remote payload readiness.
- `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py:625–695` loads local state and performs PDL synchronization before fragment polling. The collector waits for **producer mailbox publications**, not for peer collectors to enter. The shared-output producer and fused MoE publisher have their own work/release points. Peer collector-entry skew alone is not a causal barrier-wait measurement.
- Pinned FlashInfer `trtllm_mnnvl_allreduce.cuh:916` starts with `cudaGridDependencySynchronize`, then local loads/publication, CTA coordination, remote polling, reduction and generation cleanup. Its kernel duration combines all these. Earlier entry creates a possible residence interval before the last rank enters, but that interval can contain useful work or a PDL dependency wait rather than remote spin.
- A diagnostic sums `max(0,min(end_r,last_entry)-start_r)` over ranks and boundaries: **645.062034 rank-µs/step mean**. This is **pre-last-entry kernel residency**, not polling time; rank-µs must not be added to step wall µs. No polling wait number is reported.
- The recorded `qmdBulkReleaseDone` fields are absent, and no internal publish/poll stamps are retained. Even a perfectly aligned clock cannot recover missing internal events.

**Actual remote-wait time and causal removable step cost: unknown, not zero.** To measure them, a future diagnostic needs same-domain per-CTA publication-ready/poll-enter/poll-exit and PDL-release stamps (with overhead control), plus matching message generation and producer/consumer identity. Topology alone cannot manufacture these events.

## Run25 topology block — delivered, NOT GPU VALIDATED

Frozen bundle: `/data/tmp/si-spec-critical-path/`.

- Source-able entry: `capture-block.sh`; SHA256 `b8b49512213d627c545299e3e6b8381cb42f17685f6298fe1969ca17b5a89d3b`.
- Full bundle manifest: `SHA256SUMS`; manifest SHA256 **`15c4daf900cf2c36665a151b81e8dde3c6c3c141ee5cf54993cca8714aa0110e`**. The entry script checks every listed file before setup.
- Integration contract: `CONTRACT.json`; pinned-source evidence: `API-EVIDENCE.json`.
- Capture: `capture_hook.py`, `run_capture.py`, `capture-body.sh`.
- Offline join/parser: `join_trace.py`; CPU validation: `test_cpu.py`.

### Coordinator invocation

Run inside the already-aligned pinned serving image with cached checkpoint/extensions and four idle H200s. No package installation, serving-source overwrite, rental, credential handling or overlay packing occurs in this block. Existing alignment must apply to the exact stack being probed. Source paths below are coordinator-provided inputs, not generated workload substitutes:

```bash
export TMPDIR=/data/tmp
export CP_BUNDLE=/absolute/path/to/si-spec-critical-path
export CP_OUT=/absolute/new/output/directory
export CP_SERVER_ARGS=/absolute/run25-serving-argv.json
export CP_REQUEST=/absolute/run25-real-prompt-completion.json
export CP_KERNEL_ROOT=/absolute/aligned/kernel/source
export CP_ALIGNMENT_LOG=/absolute/alignment-pass.log
export CP_IMAGE_DIGEST=sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34
# CAP_END must already be the coordinator's safety deadline in epoch seconds.
# At least600s must remain; do not extend the rental cap to satisfy this check.
source "$CP_BUNDLE/capture-block.sh"
critical_path_capture
```

Sourcing alone does not execute. `CP_SERVER_ARGS` is a JSON string array after `serve`, with pinned revision, explicit `--tensor-parallel-size 4`, `--port 8000`, and fixed DSpark k5/standard rejection/adaptive=false. The block owns profiler configuration. `CP_REQUEST` is one coordinator-supplied real completion body, a string prompt, nonstreaming,128–512max_tokens. It issues warmup then profiled requests; this is topology evidence, not a speed or accuracy benchmark. Full required arguments and restrictions are in `CONTRACT.json`.

**Budget:** preflight query≤4s and health≤1s; setup/start/load/requests/stop/export share an outer580s timeout plus5s kill grace. Thus the planned block fits a600s allocation; it does **not** guarantee a successful cold model load/capture/export within that budget. It creates a private `.venv` using pinned image system packages and preserves owner files/caller environment. Cleanup tracks only sessions it creates, their process birth identities, and signals revalidated members through pidfds. SIGKILL/host failure or cleanup exceeding the grace can still prevent cleanup or complete artifact hashing. A partial manifest is not completeness proof; inspect owned sessions and pull artifacts before releasing the node. The active `job.log` is deliberately outside the artifact manifest.

### Captured evidence and parser contract

The hook retains the actual serving target-verification and draft/post-forward graphs using `keep_graph=True`, preserving the original default instantiation boundary explicitly. It calls CUDA driver `cuGraphGetNodes`, `cuGraphGetEdges_v2` with full edge metadata (`type`, `from_port`, `to_port`, reserved bytes), and verbose DOT output. The already-loaded CUPTI library supplies graph-node and executable-graph IDs. It does not load a second CUPTI subscriber. Pinned torch `get_graph_data` is unsuitable as the sole source because it requires newer tools-ID support and discards edge data.

The parser **does not join by kernel order alone**: repeated kernels make that ambiguous. It requires the same-run process identity, explicit device/context/launch correlation, executable graph ID and exact node identity resolved through process-qualified clone ancestry. Example, after selecting one complete launch and its actual topology file:

```bash
.venv/bin/python -I /absolute/bundle/join_trace.py \
  /absolute/capture.sqlite /absolute/topology/PID-SEQ.json \
  --global-pid GLOBALPID --device DEVICE --context CONTEXT \
  --correlation CORRELATION > /absolute/join.json
```

Run separately for each required target/post-forward launch and rank. Run24 IDs cannot be reused to join a run25 topology. Preserve raw Nsight report, exported SQLite, topology JSON/DOT and provenance together. Capture coverage requires both graph roles in all four processes; **CAPTURE PASS is not replay reconciliation or a critical-path PASS**.

Kernel, memcpy and memset nodes retain measured times/streams; ambiguous identities, duplicate activity, invalid clone ancestry and violated ordinary completion edges fail closed. Top-level child/conditional/event/host nodes are retained as unsupported rather than assigned zero time; nested graph-body flattening is not implemented. Typed PDL edges are never changed into predecessor-end dependencies. Unsupported/untraced nodes or PDL release uncertainty block the dependency-only MODEL.

**Requested true critical path and per-node true slack remain unavailable.** Both fields are always `null`: even a complete CUDA graph DAG lacks cross-rank mailbox dependencies and resource/launch scheduling constraints, and run24 lacks validated PDL release timing. For a fully traced ordinary completion-edge DAG only, the parser may emit a clearly labelled duration-weighted dependency-only longest-path/slack MODEL, excluding those constraints. It is not the true serving critical path or recoverable time. In particular, this block alone cannot causally attribute the previously reported kernel-free221µs or decide all overlap questions. Internal release/consume instrumentation described above remains necessary.

### Validation and remaining runtime uncertainty

Parent independently reran the frozen bundle: `.venv/bin/python -I /data/tmp/si-spec-critical-path/test_cpu.py` — **9test methods PASS**, including identity/clone mutants, PDL rejection from the completion-only MODEL, missing-node handling, actual source-able entry with stubbed runtime success/failure cases, and real CPU-only orphan-descendant cleanup. Review caught and corrected the earlier exited-leader cleanup hole; the new test confirms the owned child is stopped while an unrelated live process survives and stale-birth ownership is refused. Earlier pre-freeze matrix failure was stale SHA checks during edits; the final manifest matches and the frozen rerun passes. Agent also reports Ruff and Bash syntax PASS. No repository files changed.

**NOT GPU VALIDATED:** actual CUDA/CUPTI ID correspondence, edge API availability, hook propagation into serving workers, same-run clone coverage, capture-role selection, live GPU cleanup and cache/startup budget. Failure remains BLOCKED; no silent name/order fallback and no invented critical-path result.
