# Testing policy — black box only (owner decision 2026-10-25)

Directive: 「测试太多了 全改成黑盒测试 大幅度减少数量 尽可能只测模块对接对外的 api，内部的以端到端中间测量看是否符合预期就行」

This file overrides every earlier testing rule in this repo, including the interface census test and the per-role
white-box numerics suites. Where an older document disagrees, this one wins.

## What a test may do

A test may only:

1. Call a public entry point and assert on its output. Entry points are: the 8 HTTP routes, the engine contract
   (`tests/server/engine_contract.py` behaviours), the kernel table reader, the kernel probe CLI, the `lab/`
   CLI trio (`run`, `compare`, `report`), and the V4.1 plan builders' public functions.
2. Check a module boundary: what crosses from one component to another, in what shape, and with what failure mode.
3. Measure end to end: a fixed load in, four numbers out (TTFT, p50/p95 inter-token latency, tokens/s, peak HBM),
   compared against a stated expectation.

## What a test may not do

1. Import a private helper (`_name`) to test it.
2. Assert on internal call order, internal counters, docstrings, file headers, or the number of lines in a file.
3. Snapshot a symbol list, an import graph, or a document's wording.
4. Mock more than one collaborator. A test that needs three mocks is testing the design, not the behaviour.
5. Pin a count that a table already states, unless the table is the contract under test.

## The budget

| Boundary | Tests allowed |
|---|---|
| 8 HTTP routes, success and one failure each | 16 |
| Engine contract behaviours | 8 |
| Kernel table + probe CLI | 4 |
| `lab/` CLI: run, compare, report | 6 |
| V4.1 builders: graph plan, MoE plan, attention reference | 6 |
| Server wired to an engine, 8 routes answer | 4 |
| Doc numbers vs probe output, one check | 1 |
| **Total** | **45** |

Anything above 60 means the suite drifted back to white box.

## How internals are judged instead

Run these three fixed-load smoke commands from the repo root. `scripts/gate.sh` runs them after the complete
`tests/` suite:

```sh
.venv/bin/python scripts/black_box_smoke.py serve
.venv/bin/python scripts/black_box_smoke.py short
.venv/bin/python scripts/black_box_smoke.py speculation
```

Each command runs the public `lab/run.py` CLI with `--dry-run --allow-dirty`, reads its output artifacts from a
temporary directory, and prints JSON with TTFT, p50/p95 inter-token latency, accepted tokens/s, and peak HBM bytes.
These are four metric families (five scalar fields). They are explicitly **synthetic** measurements of the harness;
they establish no GPU correctness, latency, throughput, or physical HBM result. Device visibility is disabled.
The artifacts are temporary and removed on exit; save stdout when comparing runs.

The fixed loads are the shipped S3 config (2,048 input / 256 output tokens, five repetitions), a short S3 variant
(128 input / 32 output tokens, five repetitions), and the shipped speculation config (2,048 / 256, ten repetitions
per draft length 0/1/3/5). The speculation output keeps draft lengths separate. Values are medians across records,
except peak HBM, which is the maximum. A nonzero lab exit fails the smoke.
The artifact check requires each prescribed combination of batch/input/output length, seed, repetition and draft
length exactly once, with completed and planned measurement totals matching the fixed load. Missing, duplicate or substituted
requests fail even if the summary agrees with the records that remain.

Stated expectations for every synthetic record: TTFT in (20, 60) ms; p50 ITL in (0.5, 10) ms; p95 ITL in (0.5, 12) ms
and at least p50; accepted throughput in (100, 1,500) tokens/s; peak HBM in (0, 119.8 GB), using decimal GB.
All values must be finite, and the run must complete without errors. These ranges describe these fixed synthetic
loads, not a device performance target. Changed numbers are visible in the output; investigate and record the run
before changing an expectation. Kernel microbenchmarks such as M2 do not supply serving TTFT/ITL, so they cannot
replace these four-metric smoke commands.

The gate no longer runs import/symbol censuses, the per-role kernel test map, or vocabulary/document checks.
The obsolete `scripts/check_test_uniqueness.py` and `scripts/kernel-numerics-report.sh` commands are retired
with the white-box suites they consumed. The sole documentation test compares quoted kernel/probe totals in
the current kernel, OKR, readiness, architecture and vocabulary documents with current probe CLI output.

## Deleting

Deleting a white-box test is not a loss of coverage if the black-box test above it exercises the same path. Delete
freely, and record in `docs/testing-policy.md` (bottom section) the count removed per directory, so the reduction is
auditable. Do not delete a test that is the only thing exercising a public failure mode.

## Reduction inventory (recorded before deletion, 2026-10-25)

This inventory describes this worktree before removal. `pytest --collect-only -q tests` collected 1,643 cases and reported 11 import errors in the native/GPU suites (missing torch/deep_ep). Thus collected counts are a lower bound, not an invented pass baseline. Static definitions include uncollected native tests; generated/parametrized cases differ from definitions. The brief's older 1,646 server / 97 MPK baseline is not this checkout: `tests/mpk` and the V4.1 graph/MoE/attention plan APIs are absent.

No old test file is kept unchanged. Rewrite means replace its public behavior in the small boundary suite, even when the replacement has a new filename. Delete means remove the old file outright. The table covers every `test_*.py` under `tests/`; support modules/fixtures are not collected tests. Obsolete support files are removed with their consumers; the checkpoint JSON used by lab configs remains.

| Directory | Test files | Definitions | Collected cases | Keep | Rewrite | Delete |
|---|---:|---:|---:|---:|---:|---:|
| `tests` | 1 | 7 | 0 | 0 | 0 | 1 |
| `tests/distributed` | 2 | 4 | 0 | 0 | 0 | 2 |
| `tests/engine` | 3 | 22 | 0 | 0 | 0 | 3 |
| `tests/models` | 7 | 11 | 5 | 0 | 0 | 7 |
| `tests/server` | 15 | 68 | 120 | 0 | 6 | 9 |
| `tests/server/adapter` | 5 | 49 | 84 | 0 | 0 | 5 |
| `tests/server/balance` | 1 | 6 | 15 | 0 | 0 | 1 |
| `tests/server/bench` | 5 | 41 | 51 | 0 | 0 | 5 |
| `tests/server/cache` | 1 | 12 | 25 | 0 | 0 | 1 |
| `tests/server/disagg` | 3 | 41 | 99 | 0 | 0 | 3 |
| `tests/server/http` | 6 | 53 | 209 | 0 | 4 | 2 |
| `tests/server/kernels` | 12 | 110 | 344 | 0 | 2 | 10 |
| `tests/server/kernels/numerics` | 19 | 36 | 99 | 0 | 0 | 19 |
| `tests/server/lab` | 9 | 82 | 156 | 0 | 2 | 7 |
| `tests/server/models` | 7 | 29 | 69 | 0 | 0 | 7 |
| `tests/server/observability` | 2 | 15 | 28 | 0 | 0 | 2 |
| `tests/server/ortho` | 2 | 28 | 69 | 0 | 0 | 2 |
| `tests/server/router` | 3 | 21 | 39 | 0 | 0 | 3 |
| `tests/server/sm90` | 9 | 66 | 137 | 0 | 0 | 9 |
| `tests/server/text` | 5 | 38 | 94 | 0 | 0 | 5 |
| `tests/ve` | 1 | 10 | 0 | 0 | 0 | 1 |
| `tests/worker` | 2 | 21 | 0 | 0 | 0 | 2 |
| **Total** | **120** | **770** | **1643** | **0** | **14** | **106** |

### Per-file decisions

| Original test file | Decision | Collected cases | Policy reason / replacement |
|---|---|---:|---|
| `tests/distributed/test_expert_shuffle.py` | delete | 0 | Native transport/worker internals; rules 1/2 and outside approved entry points |
| `tests/distributed/test_shm_broadcast.py` | delete | 0 | Native transport/worker internals; rules 1/2 and outside approved entry points |
| `tests/engine/test_flops_estimator.py` | delete | 0 | Native sequence/metadata/FLOPs internals; rules 1/2 and outside engine contract |
| `tests/engine/test_mm_overwrite_prompt.py` | delete | 0 | Native sequence/metadata/FLOPs internals; rules 1/2 and outside engine contract |
| `tests/engine/test_sequence.py` | delete | 0 | Native sequence/metadata/FLOPs internals; rules 1/2 and outside engine contract |
| `tests/models/test_batch_invariant.py` | delete | 1 | Native offline/GPU runners and routing internals; outside approved entry points; rules 1/2 |
| `tests/models/test_eplb_policy.py` | delete | 0 | Native offline/GPU runners and routing internals; outside approved entry points; rules 1/2 |
| `tests/models/test_kl.py` | delete | 1 | Native offline/GPU runners and routing internals; outside approved entry points; rules 1/2 |
| `tests/models/test_offline_inference.py` | delete | 1 | Native offline/GPU runners and routing internals; outside approved entry points; rules 1/2 |
| `tests/models/test_offline_inference_long.py` | delete | 1 | Native offline/GPU runners and routing internals; outside approved entry points; rules 1/2 |
| `tests/models/test_sampler.py` | delete | 1 | Native offline/GPU runners and routing internals; outside approved entry points; rules 1/2 |
| `tests/models/test_ve_batch_invariant.py` | delete | 0 | Native offline/GPU runners and routing internals; outside approved entry points; rules 1/2 |
| `tests/server/adapter/test_conversions.py` | delete | 23 | Adapter conversion/runtime internals, mock worker wiring; rules 1/2/4; migrate public failures to engine/wiring |
| `tests/server/adapter/test_deepseek_unified.py` | delete | 3 | Adapter conversion/runtime internals, mock worker wiring; rules 1/2/4; migrate public failures to engine/wiring |
| `tests/server/adapter/test_engine_fake_worker.py` | delete | 17 | Adapter conversion/runtime internals, mock worker wiring; rules 1/2/4; migrate public failures to engine/wiring |
| `tests/server/adapter/test_runtime.py` | delete | 39 | Adapter conversion/runtime internals, mock worker wiring; rules 1/2/4; migrate public failures to engine/wiring |
| `tests/server/adapter/test_speculation_gpu.py` | delete | 2 | Adapter conversion/runtime internals, mock worker wiring; rules 1/2/4; migrate public failures to engine/wiring |
| `tests/server/balance/test_policy.py` | delete | 15 | Scheduling internals; rules 2/5; serving behavior covered at engine boundary |
| `tests/server/bench/test_kernels.py` | delete | 14 | Private arithmetic/source checks and non-allowlisted benchmark APIs; rules 1/2/3; replace with smoke output |
| `tests/server/bench/test_serve.py` | delete | 12 | Private arithmetic/source checks and non-allowlisted benchmark APIs; rules 1/2/3; replace with smoke output |
| `tests/server/bench/test_shapes.py` | delete | 4 | Private arithmetic/source checks and non-allowlisted benchmark APIs; rules 1/2/3; replace with smoke output |
| `tests/server/bench/test_small.py` | delete | 1 | Private arithmetic/source checks and non-allowlisted benchmark APIs; rules 1/2/3; replace with smoke output |
| `tests/server/bench/test_toxicity.py` | delete | 20 | Private arithmetic/source checks and non-allowlisted benchmark APIs; rules 1/2/3; replace with smoke output |
| `tests/server/cache/test_prefix_index.py` | delete | 25 | Cache bookkeeping and internal counters; rules 2/5; flush remains engine contract |
| `tests/server/disagg/test_failures.py` | delete | 11 | Private orchestration/transfer state and counters; rules 1/2/4; failures belong at engine/HTTP boundary |
| `tests/server/disagg/test_loopback.py` | delete | 62 | Private orchestration/transfer state and counters; rules 1/2/4; failures belong at engine/HTTP boundary |
| `tests/server/disagg/test_orchestrate.py` | delete | 26 | Private orchestration/transfer state and counters; rules 1/2/4; failures belong at engine/HTTP boundary |
| `tests/server/http/test_conformance.py` | rewrite | 4 | Drive public entry point; retain output shape and failure in consolidated HTTP/engine, table/probe or lab CLI tests. Remove internal assertions under rules 1–5. |
| `tests/server/http/test_native_routes.py` | rewrite | 13 | Drive public entry point; retain output shape and failure in consolidated HTTP/engine, table/probe or lab CLI tests. Remove internal assertions under rules 1–5. |
| `tests/server/http/test_openai_routes.py` | rewrite | 27 | Drive public entry point; retain output shape and failure in consolidated HTTP/engine, table/probe or lab CLI tests. Remove internal assertions under rules 1–5. |
| `tests/server/http/test_openapi_served.py` | delete | 43 | Protocol internals or documentation snapshots; rules 1/3 |
| `tests/server/http/test_protocol.py` | delete | 30 | Protocol internals or documentation snapshots; rules 1/3 |
| `tests/server/http/test_speculation.py` | rewrite | 92 | Drive public entry point; retain output shape and failure in consolidated HTTP/engine, table/probe or lab CLI tests. Remove internal assertions under rules 1–5. |
| `tests/server/kernels/numerics/test_attention.py` | delete | 2 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_attn_dsv4.py` | delete | 12 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_attn_glm53.py` | delete | 0 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_attn_k3.py` | delete | 0 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_cache_dsv4.py` | delete | 10 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_gate.py` | delete | 2 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_glue_cache.py` | delete | 24 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_glue_sample.py` | delete | 13 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_index.py` | delete | 13 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_index_dsv4.py` | delete | 6 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_index_glm53.py` | delete | 0 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_mhc.py` | delete | 3 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_moe.py` | delete | 2 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_moe_dsv4.py` | delete | 4 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_moe_glm53.py` | delete | 0 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_moe_k3.py` | delete | 0 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_small_dsv4.py` | delete | 8 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_small_glm53.py` | delete | 0 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/numerics/test_small_k3.py` | delete | 0 | Per-role numerics/private fixture extraction and internal dispatch; rules 1/2/4 |
| `tests/server/kernels/test_candidate_resolution.py` | delete | 6 | Private capability/selection/backend internals, snapshots or excessive mocks; rules 1/2/3/4/5; retain table/probe and engine failures |
| `tests/server/kernels/test_fused_small.py` | delete | 45 | Private capability/selection/backend internals, snapshots or excessive mocks; rules 1/2/3/4/5; retain table/probe and engine failures |
| `tests/server/kernels/test_indexer_decode.py` | delete | 5 | Private capability/selection/backend internals, snapshots or excessive mocks; rules 1/2/3/4/5; retain table/probe and engine failures |
| `tests/server/kernels/test_indexer_triton.py` | delete | 6 | Private capability/selection/backend internals, snapshots or excessive mocks; rules 1/2/3/4/5; retain table/probe and engine failures |
| `tests/server/kernels/test_k1_capabilities.py` | delete | 1 | Private capability/selection/backend internals, snapshots or excessive mocks; rules 1/2/3/4/5; retain table/probe and engine failures |
| `tests/server/kernels/test_launch.py` | delete | 13 | Private capability/selection/backend internals, snapshots or excessive mocks; rules 1/2/3/4/5; retain table/probe and engine failures |
| `tests/server/kernels/test_mpk.py` | delete | 46 | Private capability/selection/backend internals, snapshots or excessive mocks; rules 1/2/3/4/5; retain table/probe and engine failures |
| `tests/server/kernels/test_probe.py` | rewrite | 45 | Drive public entry point; retain output shape and failure in consolidated HTTP/engine, table/probe or lab CLI tests. Remove internal assertions under rules 1–5. |
| `tests/server/kernels/test_ranking.py` | delete | 8 | Private capability/selection/backend internals, snapshots or excessive mocks; rules 1/2/3/4/5; retain table/probe and engine failures |
| `tests/server/kernels/test_registry.py` | delete | 66 | Private capability/selection/backend internals, snapshots or excessive mocks; rules 1/2/3/4/5; retain table/probe and engine failures |
| `tests/server/kernels/test_selection.py` | delete | 93 | Private capability/selection/backend internals, snapshots or excessive mocks; rules 1/2/3/4/5; retain table/probe and engine failures |
| `tests/server/kernels/test_table.py` | rewrite | 10 | Drive public entry point; retain output shape and failure in consolidated HTTP/engine, table/probe or lab CLI tests. Remove internal assertions under rules 1–5. |
| `tests/server/lab/test_ablations.py` | delete | 19 | Config/rule/estimate internals, source/doc snapshots; rules 1/2/3/5; failures move to CLI |
| `tests/server/lab/test_compare_report.py` | rewrite | 9 | Drive public entry point; retain output shape and failure in consolidated HTTP/engine, table/probe or lab CLI tests. Remove internal assertions under rules 1–5. |
| `tests/server/lab/test_config.py` | delete | 45 | Config/rule/estimate internals, source/doc snapshots; rules 1/2/3/5; failures move to CLI |
| `tests/server/lab/test_draft_sweep.py` | delete | 17 | Config/rule/estimate internals, source/doc snapshots; rules 1/2/3/5; failures move to CLI |
| `tests/server/lab/test_estimate.py` | delete | 11 | Config/rule/estimate internals, source/doc snapshots; rules 1/2/3/5; failures move to CLI |
| `tests/server/lab/test_experiments.py` | delete | 12 | Config/rule/estimate internals, source/doc snapshots; rules 1/2/3/5; failures move to CLI |
| `tests/server/lab/test_no_kernel_literals.py` | delete | 2 | Config/rule/estimate internals, source/doc snapshots; rules 1/2/3/5; failures move to CLI |
| `tests/server/lab/test_rules.py` | delete | 11 | Config/rule/estimate internals, source/doc snapshots; rules 1/2/3/5; failures move to CLI |
| `tests/server/lab/test_run.py` | rewrite | 30 | Drive public entry point; retain output shape and failure in consolidated HTTP/engine, table/probe or lab CLI tests. Remove internal assertions under rules 1–5. |
| `tests/server/models/test_glm53.py` | delete | 5 | Port/registry internals and import/symbol/doc snapshots; rules 1/2/3/5; failures move to server wiring |
| `tests/server/models/test_h200_profiles.py` | delete | 15 | Port/registry internals and import/symbol/doc snapshots; rules 1/2/3/5; failures move to server wiring |
| `tests/server/models/test_import_boundary.py` | delete | 7 | Port/registry internals and import/symbol/doc snapshots; rules 1/2/3/5; failures move to server wiring |
| `tests/server/models/test_kimi_k3.py` | delete | 6 | Port/registry internals and import/symbol/doc snapshots; rules 1/2/3/5; failures move to server wiring |
| `tests/server/models/test_plans.py` | delete | 20 | Port/registry internals and import/symbol/doc snapshots; rules 1/2/3/5; failures move to server wiring |
| `tests/server/models/test_registry.py` | delete | 14 | Port/registry internals and import/symbol/doc snapshots; rules 1/2/3/5; failures move to server wiring |
| `tests/server/models/test_worker.py` | delete | 2 | Port/registry internals and import/symbol/doc snapshots; rules 1/2/3/5; failures move to server wiring |
| `tests/server/observability/test_config.py` | delete | 4 | Internal telemetry/counters and log configuration outside approved entry points; rules 2/3 |
| `tests/server/observability/test_logging.py` | delete | 24 | Internal telemetry/counters and log configuration outside approved entry points; rules 2/3 |
| `tests/server/ortho/test_axes.py` | delete | 66 | Internal profile/capability selectors, frozen fields and pinned counts; rules 1/2/5 |
| `tests/server/ortho/test_selectors.py` | delete | 3 | Internal profile/capability selectors, frozen fields and pinned counts; rules 1/2/5 |
| `tests/server/router/test_client.py` | delete | 16 | Private router builders/process/pool internals; rules 1/2/4; external failures move to engine/wiring |
| `tests/server/router/test_engine.py` | delete | 18 | Private router builders/process/pool internals; rules 1/2/4; external failures move to engine/wiring |
| `tests/server/router/test_processes.py` | delete | 5 | Private router builders/process/pool internals; rules 1/2/4; external failures move to engine/wiring |
| `tests/server/sm90/test_attention.py` | delete | 7 | Extracted private helpers, source snapshots, per-role numerics and internal dispatch; rules 1/2/3/4/5 |
| `tests/server/sm90/test_engram.py` | delete | 11 | Extracted private helpers, source snapshots, per-role numerics and internal dispatch; rules 1/2/3/4/5 |
| `tests/server/sm90/test_flashinfer_attention.py` | delete | 12 | Extracted private helpers, source snapshots, per-role numerics and internal dispatch; rules 1/2/3/4/5 |
| `tests/server/sm90/test_flashinfer_graph.py` | delete | 13 | Extracted private helpers, source snapshots, per-role numerics and internal dispatch; rules 1/2/3/4/5 |
| `tests/server/sm90/test_flashinfer_h200.py` | delete | 2 | Extracted private helpers, source snapshots, per-role numerics and internal dispatch; rules 1/2/3/4/5 |
| `tests/server/sm90/test_indexer.py` | delete | 16 | Extracted private helpers, source snapshots, per-role numerics and internal dispatch; rules 1/2/3/4/5 |
| `tests/server/sm90/test_profile.py` | delete | 31 | Extracted private helpers, source snapshots, per-role numerics and internal dispatch; rules 1/2/3/4/5 |
| `tests/server/sm90/test_selectors.py` | delete | 25 | Extracted private helpers, source snapshots, per-role numerics and internal dispatch; rules 1/2/3/4/5 |
| `tests/server/sm90/test_weights.py` | delete | 20 | Extracted private helpers, source snapshots, per-role numerics and internal dispatch; rules 1/2/3/4/5 |
| `tests/server/test_boot_check.py` | delete | 2 | Census, source/document assertions or internal startup checks; rules 1/2/3/5 |
| `tests/server/test_boot_plan.py` | delete | 3 | Census, source/document assertions or internal startup checks; rules 1/2/3/5 |
| `tests/server/test_cli.py` | rewrite | 13 | Drive public entry point; retain output shape and failure in consolidated HTTP/engine, table/probe or lab CLI tests. Remove internal assertions under rules 1–5. |
| `tests/server/test_contract.py` | delete | 20 | Census, source/document assertions or internal startup checks; rules 1/2/3/5 |
| `tests/server/test_dry_run.py` | rewrite | 13 | Drive public entry point; retain output shape and failure in consolidated HTTP/engine, table/probe or lab CLI tests. Remove internal assertions under rules 1–5. |
| `tests/server/test_engine_seam.py` | delete | 4 | Census, source/document assertions or internal startup checks; rules 1/2/3/5 |
| `tests/server/test_engine_status.py` | rewrite | 5 | Drive public entry point; retain output shape and failure in consolidated HTTP/engine, table/probe or lab CLI tests. Remove internal assertions under rules 1–5. |
| `tests/server/test_group_tags.py` | delete | 1 | Census, source/document assertions or internal startup checks; rules 1/2/3/5 |
| `tests/server/test_info_routes.py` | rewrite | 5 | Drive public entry point; retain output shape and failure in consolidated HTTP/engine, table/probe or lab CLI tests. Remove internal assertions under rules 1–5. |
| `tests/server/test_interface_freeze.py` | delete | 11 | Census, source/document assertions or internal startup checks; rules 1/2/3/5 |
| `tests/server/test_node_clean_check.py` | delete | 2 | Census, source/document assertions or internal startup checks; rules 1/2/3/5 |
| `tests/server/test_probe_gate.py` | delete | 3 | Census, source/document assertions or internal startup checks; rules 1/2/3/5 |
| `tests/server/test_skeleton_routes.py` | rewrite | 28 | Drive public entry point; retain output shape and failure in consolidated HTTP/engine, table/probe or lab CLI tests. Remove internal assertions under rules 1–5. |
| `tests/server/test_stub_engine.py` | rewrite | 7 | Drive public entry point; retain output shape and failure in consolidated HTTP/engine, table/probe or lab CLI tests. Remove internal assertions under rules 1–5. |
| `tests/server/test_verdicts.py` | delete | 3 | Census, source/document assertions or internal startup checks; rules 1/2/3/5 |
| `tests/server/text/test_chat_deepseek.py` | delete | 12 | Tokenizer/parser internals and fixture snapshots; rules 1/2/3; text crosses public HTTP boundary |
| `tests/server/text/test_chat_glm_kimi.py` | delete | 8 | Tokenizer/parser internals and fixture snapshots; rules 1/2/3; text crosses public HTTP boundary |
| `tests/server/text/test_detokenizer.py` | delete | 12 | Tokenizer/parser internals and fixture snapshots; rules 1/2/3; text crosses public HTTP boundary |
| `tests/server/text/test_parsers.py` | delete | 35 | Tokenizer/parser internals and fixture snapshots; rules 1/2/3; text crosses public HTTP boundary |
| `tests/server/text/test_tokenizer_manager.py` | delete | 27 | Tokenizer/parser internals and fixture snapshots; rules 1/2/3; text crosses public HTTP boundary |
| `tests/test_cuda_sync_guards.py` | delete | 0 | CUDA synchronization internals; rules 1/2 and outside approved entry points |
| `tests/ve/test_chunk_mm_metadata.py` | delete | 0 | Private multimodal metadata helpers; rules 1/2 |
| `tests/worker/test_state_cache_ops.py` | delete | 0 | Private buffer/cache internals, lifecycle counters and layout checks; rules 1/2/4 |
| `tests/worker/test_userbuffer.py` | delete | 0 | Private buffer/cache internals, lifecycle counters and layout checks; rules 1/2/4 |

### Public failures retained during consolidation

Missing checkpoints and invalid configuration remain at the server-to-engine construction boundary. Request validation/error statuses, engine-not-ready, cancellation/abort, and stream failures remain at engine/HTTP boundaries. Lab invalid-config and incompatible-run comparison refusals remain CLI checks; comparison refusal is the repository's existing refusal to combine runs. Missing/invalid kernel tables and invalid probe arguments remain table/CLI checks. No old internal-only failure is promoted to a new public API.

The six V4.1 graph/MoE/attention-reference slots are reserved until those public APIs exist in this checkout; see `docs/CHANGE-REQUESTS.md`. Do not replace them with private native builders or tests that silently skip.

### Completed reduction by directory

Counts below are collected cases, including parametrized cases. A zero old count for a native directory means collection failed before its cases could be counted; those static definitions are accounted for in the inventory above.

| Directory | Before | After | Removed |
|---|---:|---:|---:|
| `tests` | 0 | 0 | 0 |
| `tests/distributed` | 0 | 0 | 0 |
| `tests/engine` | 0 | 0 | 0 |
| `tests/models` | 5 | 0 | 5 |
| `tests/server` | 120 | 8 | 112 |
| `tests/server/adapter` | 84 | 0 | 84 |
| `tests/server/balance` | 15 | 0 | 15 |
| `tests/server/bench` | 51 | 0 | 51 |
| `tests/server/cache` | 25 | 0 | 25 |
| `tests/server/disagg` | 99 | 0 | 99 |
| `tests/server/http` | 209 | 20 | 189 |
| `tests/server/kernels` | 344 | 5 | 339 |
| `tests/server/kernels/numerics` | 99 | 0 | 99 |
| `tests/server/lab` | 156 | 6 | 150 |
| `tests/server/models` | 69 | 0 | 69 |
| `tests/server/observability` | 28 | 0 | 28 |
| `tests/server/ortho` | 69 | 0 | 69 |
| `tests/server/router` | 39 | 0 | 39 |
| `tests/server/sm90` | 137 | 0 | 137 |
| `tests/server/text` | 94 | 0 | 94 |
| `tests/ve` | 0 | 0 | 0 |
| `tests/worker` | 0 | 0 | 0 |
| **Total** | **1,643** | **39** | **1,604** |

The suite now has seven test files (120 before), with no device skips or missing-dependency collection errors. The 39 cases use the available boundary budgets: 16 routes, eight engine behaviours, four server/engine integration, four kernel table/probe, six lab CLI, and one documentation-number check. The six absent V4.1 API cases remain the explicit change request above, not counted as passes.

Obsolete helpers and fixtures were deleted with their consumers in adapter, disaggregation, SM90, text, native model runners, numerics and lab suites. Model/checkpoint JSON still used by public lab and server setup is retained. The offline PPL refresh example imported measurement helpers from a deleted test; those helpers moved to `examples/_offline_ppl.py` so the example remains usable without retaining its old pytest suite. `tests/models/offline_decode_ppl.json` remains its data file. The indexer benchmark's input generator likewise moved from its deleted test into `bench/indexer_idxc.py`. Both moves preserve the measurement code; no device measurement was run. The uncollected public `tests/server/engine_contract.py` helper remains for the existing vLLM prototype's consumer outside `tests/`. The shared environment fixture no longer resets private native environment descriptors.

Review retained the public readiness and pre-/post-first-output HTTP errors, chat JSON/stream content agreement,
lab comparison refusals for incomplete or incompatible inputs, and run exit codes for failed thresholds and
aborted measurements. These scenarios share the existing boundary cases; they do not add private assertions,
extra test cases, or mocks beyond one collaborator per test.

A follow-up audit preserved engine-side request rejection as HTTP 400 and overlong native prompt rejection
within the existing HTTP cases. It also tightened smoke artifact checks to reject incomplete or substituted
fixed loads. All three normal smoke commands still pass with the metrics below. Eight temporary artifact
mutations were refused: a missing draft arm, truncated records, duplicate measurement identities, wrong input
length, wrong batch size, wrong seed, wrong draft length, and an incorrect planned count. Count-changing
mutations also changed the summary to agree with the remaining rows; the independent fixed-load check still
rejected them. These checks added no pytest cases or production behavior changes.

The final boundary review also retained empty and unterminated engine streams in the existing HTTP error
case. Both OpenAI generation routes return HTTP 500 with `server_error` for these nonstreaming requests;
the request is released and cache flush succeeds afterward. The check substitutes only the engine, using
the real tokenizer, manager and HTTP serialization, and keeps the suite at 39 tests.

Acceptance uses the full `tests/` tree, not just `tests/server`. The gate runs the same suite followed by all three smoke commands above.

Reverified on 2026-10-25 against the reduced suite. A fresh independent HTTP/engine and CLI/smoke review
strengthened two existing boundary cases, removing zero tests: disconnect cleanup now uses a 1,000-token
request (about 20 seconds at the fixture's delay), so natural completion cannot satisfy the three-second cleanup
deadline; the native generation response must report positive drafted tokens and accepted tokens within the
drafted total. A temporary in-memory mutation that discards the requested speculation policy passed the old
case and fails the strengthened assertion. No production source was changed for that check.
The inventory was checked against policy baseline `f49a309`: all 120 original
test files have exactly one decision (14 rewrite, 106 delete), leaving seven test files. There are no changes
under `deepinfer/**` or `superinfer/**` from that baseline. The V4.1 APIs remain absent as recorded in
`CR-BBTESTS-1`.

```text
.venv/bin/python -m pytest -q tests 2>&1 | tail -1
39 passed, 1 warning in 4.10s
bash scripts/gate.sh
39 passed, 1 warning in 4.06s
serve / short / speculation: all smoke expectations PASS
```

The fixed synthetic outputs from that gate run were:

| Scenario | Draft tokens | Records | TTFT ms | p50 ITL ms | p95 ITL ms | Accepted tokens/s | Peak HBM bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| serve | 0 | 5 | 45.5881 | 4.3842 | 5.1735 | 222.6002 | 84650000000 |
| short | 0 | 5 | 26.2911 | 4.4618 | 5.1896 | 221.7692 | 84650000000 |
| speculation | 0 | 10 | 45.3877 | 4.3717 | 5.1140 | 225.8822 | 84650000000 |
| speculation | 1 | 10 | 45.5951 | 2.6843 | 3.1128 | 367.1939 | 84650000000 |
| speculation | 3 | 10 | 45.6234 | 1.7117 | 2.0157 | 574.0414 | 84650000000 |
| speculation | 5 | 10 | 45.3554 | 1.3865 | 1.6274 | 711.0137 | 84650000000 |

Compatibility check: `.venv/bin/python -m pytest -q docs/prototypes` passed all five existing prototype cases.
The moved PPL/indexer functions were syntax-checked and compared to their original ASTs (adjusting the PPL
helper's repository-root path). These checks did not execute device workloads.

The warning is Starlette's upstream AnyIO `BlockingPortal` deprecation. The local `.venv` is an ignored symlink
to the existing repository environment; no dependencies were installed. `deepinfer/**` and `superinfer/**`
behavior is unchanged.

## Removals log

- 2026-10-25 `tests/server/test_interface_freeze.py` — symbol and import snapshot, banned by rule "may not snapshot a
  symbol list". Its only live value was catching undeclared public names; the black-box route and engine contract tests
  catch the same break at a real entry point.
- 2026-10-25 `tests/server/test_group_tags.py` — asserted the presence of a tag string in source, not a behaviour.

## Post-V4.1 consolidation (BBSHRINK, 2026-10-25)

The starting `bb-shrink` revision (`8d7f2f3`) did not have a passing 176-case baseline.
Full collection found **142 cases and one import error**: `test_compare_rows.py` still
imported the deleted `tests.server.lab._support` module. Its 19 test definitions expand
statically to 36 cases, giving **178 intended cases**, which also matches the sum of the
brief's per-file rows. The two GPU-only cases in that inventory were skip/xfail checks,
not verified device results.

The new suite consolidates those families into **53 collected cases**, with named loop
cases to identify failures. No helper module was added. The lab tests use the existing
CLI fixtures and local artifact setup, removing the stale helper dependency. The
builder-to-vendor contract is exactly one test, iterating every emitted operation for
both normal and MTP plans and checking the task type, implementation header and runtime
registration. Unresolved operations must still explain their missing runtime.

| Directory | Before (intended cases) | After | Removed |
|---|---:|---:|---:|
| `tests/mpk` | 97 | 11 | 86 |
| `tests/server/engine` | 6 | 2 | 4 |
| `tests/server/lab` | 42 | 7 | 35 |
| `tests/server/http` | 20 | 20 | 0 |
| `tests/server/kernels` | 5 | 5 | 0 |
| `tests/server` (direct tests) | 8 | 8 | 0 |
| **Total** | **178** | **53** | **125** |

| Changed file | Before | After | Removed |
|---|---:|---:|---:|
| `tests/server/lab/test_compare_rows.py` | 36 | 3 | 33 |
| `tests/server/lab/test_compare_report.py` | 4 | 2 | 2 |
| `tests/mpk/test_v41_kernel_names.py` | 33 | 1 | 32 |
| `tests/mpk/test_v41_attention_equiv.py` | 26 | 2 | 24 |
| `tests/mpk/test_v41_builder.py` | 15 | 2 | 13 |
| `tests/mpk/test_v41_attention_ref.py` | 12 | 2 | 10 |
| `tests/mpk/test_missing_checkpoint.py` | 7 | 2 | 5 |
| `tests/mpk/test_serve_path.py` | 4 | 2 | 2 |
| `tests/server/engine/test_mpk_batch_contract.py` | 6 | 2 | 4 |

Public failure coverage retains bad requests, unknown models, refusal to compare runs
with mismatched loads, missing checkpoint files, absent builders, and GraphPlans without
a runtime. MPK batching retains malformed backend rows, abort isolation, duplicate
request IDs and the shared engine contract. The existing `tests/conftest.py` now rejects
duplicate test definitions before Python can silently shadow them, plus test function
names repeated across files or classes. This covers direct pytest and the gate without
adding a collected case or reviving the retired census.

Policy cleanup accompanies consolidation: attention reference checks go through public
entry points, private LSE assertions are removed, and import-graph/callback-order checks
become plan-output or collaborator-boundary checks. The previous device-only attention
xfail is represented by the public executor's explicit missing-SM90-task refusal on CPU;
the vendor header contract covers the old device-only missing-task check. Neither change
establishes device correctness or performance. HTTP, engine, kernel table/probe, and lab
run tests retain their existing counts.

The serving integration uses a real tokenizer built from local fixture data, so the
builder/runtime is its sole fake collaborator. It still exercises `build_runtime`,
environment-controlled batching, checkpoint payloads and the emitted load report,
all eight routes, stopping behavior and empty-prompt rejection. The concurrent request
case requires two aligned rows to cross the decoder boundary together.

Acceptance verified on 2026-10-25 after the boundary review:

```text
.venv/bin/python -m pytest -q tests 2>&1 | tail -1
53 passed, 1 warning in 9.72s
bash scripts/gate.sh
53 passed, 1 warning in 9.74s
serve / short / speculation: all smoke expectations PASS
```

All three smoke scenarios printed their synthetic measurements, matching the fixed
outputs recorded above (including all four speculation draft lengths). The warning
remains Starlette's upstream AnyIO `BlockingPortal` deprecation. These CPU/synthetic
checks make no device correctness or performance claim.

Temporary collection probes rejected five duplicate-definition cases: module functions,
async functions, class methods, classes, and functions repeated across files. Each
exited 4 with the duplicate-name diagnostic; distinct parametrized cases still collected
successfully. The probes were removed and add no permanent pytest cases. `git diff
--check` also passed.

### MPKCOPY boundary updates (2026-10-25)

No refusal case was removed. The MPK batch limit, worker profile/prefix-cache/startup
failures, and logging/CLI settings use explicit arguments. The V4.1 kernel-resource
case now checks the public plan against installed runtime resources instead of parsing
private registration code. One transfer-boundary case covers explicit room/lease
limits and timeout failures. The suite has 60 cases.
