# Reports index

Snapshot at main `bd062cd` (2026-10-27): **66 report/artifact files** (64 Markdown, 2 JSON), plus this index = 67 files before archival. Twenty inactive historical reports with no pre-index repository references are now under `archive/`; their links are updated below. Nested evidence stays under `artifacts/`.

Archive check: `git grep -l -F <report-basename> -- .` plus a tracked/untracked (non-ignored) file scan, excluding the report itself and this new index. Referenced reports and active-owner files stay put. Relative artifact links inside moved reports keep pointing to the original evidence; no artifact is moved.

`current` means a maintained reference for its stated scope, not device acceptance. `historical record` preserves evidence at the revision named inside the report. `superseded by` identifies the later status/implementation report; the original measurements remain historical evidence. Active `dspark-*`, `engram-*` and `test-reduction.md` files are not moved by this cleanup.

Last commit date is the committer date from `git log -1 --format=%cs -- <path>`, captured when an entry is added. Classification does not rewrite report content. Report additions since the previous index are found with `git log --diff-filter=A --name-only <last-index-commit>..main -- docs/reports`; PRs #94/#96 add the multi-row design below (67 report/artifact entries now).

| Report | One-line topic | State | Last commit date |
|---|---|---|---|
| [8card-design.md](8card-design.md) | Initial eight-card design before the revised measured-alpha strategy. | superseded by [parallel-strategy.md](parallel-strategy.md) | 2026-10-26 |
| [alpha-measured-8xh200.md](alpha-measured-8xh200.md) | Measured eight-H200 allreduce latency: NCCL 34.68 µs (history), Mirage NVSHMEM NVLS 4.543 µs on run 8 (2026-10-28), plus a 4-rank NVSwitch report. | current | 2026-10-28 |
| [audit-main-2026-10-26.md](audit-main-2026-10-26.md) | Dated integration audit of main 5066503..da724a2. | historical record | 2026-10-26 |
| [b1-dspark-mpk-plan.md](b1-dspark-mpk-plan.md) | Batch-1 DSpark-in-MPK staged target (700 then 1000 tok/s): step arithmetic, ranked work tracks, PRs #184–#316 and the O1–O4/fusion tracker; run 3 (2026-10-28) at 166.8 tok/s DSpark. | current | 2026-10-28 |
| [bench-harness-dryrun.md](bench-harness-dryrun.md) | Integrated historical bench-harness rehearsal snapshots. | historical record | 2026-10-27 |
| [boot-decision.md](archive/boot-decision.md) | CPU boot decision and outstanding device checks at 083f315. | historical record | 2026-10-25 |
| [code-audit-2026-10-27.md](code-audit-2026-10-27.md) | Original code-growth and off-goal-module audit. | superseded by [non-goal-removed.md](non-goal-removed.md) | 2026-10-27 |
| [collectives-audit.md](collectives-audit.md) | Audit of the 81 allreduce collectives per decode token. | current | 2026-10-26 |
| [cx-ranks-dedupe.md](archive/cx-ranks-dedupe.md) | Comparison of duplicate multi-rank implementation commits. | historical record | 2026-10-26 |
| [cx1-merge-reset-proof.md](archive/cx1-merge-reset-proof.md) | CPU request-reset proof and negative-control artifacts. | historical record | 2026-10-27 |
| [cx1-node-bootstrap-2026-10-26.md](archive/cx1-node-bootstrap-2026-10-26.md) | Fresh-clone bootstrap checks and packed-task recovery. | historical record | 2026-10-26 |
| [dspark-executor.md](dspark-executor.md) | Observation contract, CPU executor and device-path limits. | current | 2026-10-27 |
| [dspark-fusion.md](dspark-fusion.md) | Original one-engine speculative-fusion design and gaps. | historical record | 2026-10-26 |
| [dspark-heads-sm90.md](dspark-heads-sm90.md) | Release DSpark head shapes, math and SM90 task design. | current | 2026-10-27 |
| [dspark-multirow.md](dspark-multirow.md) | Multi-row target/draft pass design, row-dependent tasks and rollback requirements (PRs #94/#96). | current | 2026-10-27 |
| [dspark-plan.md](dspark-plan.md) | DSpark speculative-decoding objectives and design. | current | 2026-10-26 |
| [dspark-tiles-crosscheck-b.md](dspark-tiles-crosscheck-b.md) | Worker B post-commit reconciliation of tile estimates. | historical record | 2026-10-26 |
| [dspark-tiles-worker-a-crosscheck.json](dspark-tiles-worker-a-crosscheck.json) | Machine-readable worker A reconciliation evidence. | historical record | 2026-10-26 |
| [dspark-tiles-worker-a-crosscheck.md](dspark-tiles-worker-a-crosscheck.md) | Worker A post-commit comparison against worker B. | historical record | 2026-10-26 |
| [dspark-tiles-worker-a-sample.json](dspark-tiles-worker-a-sample.json) | Sample numeric output for worker A tile analysis. | historical record | 2026-10-26 |
| [dspark-tiles-worker-a.md](dspark-tiles-worker-a.md) | Independent worker A speculative tile/traffic analysis. | historical record | 2026-10-26 |
| [dspark-tiles-worker-b.md](dspark-tiles-worker-b.md) | Independent worker B tile, routing and traffic analysis. | historical record | 2026-10-26 |
| [eight-card-manifest.md](eight-card-manifest.md) | No-copy rank manifests and the retained resumable copy route. | current | 2026-10-27 |
| [eight-card-node-recipe.md](eight-card-node-recipe.md) | Commands and failures observed on the first eight-H200 attempt. | historical record | 2026-10-27 |
| [engram-cpu-acceptance.md](engram-cpu-acceptance.md) | Packed FP8 CPU Engram module acceptance evidence. | historical record | 2026-10-26 |
| [engram-cpu-diagnosis.md](engram-cpu-diagnosis.md) | Pre-implementation CPU Engram storage diagnosis. | superseded by [engram-cpu-acceptance.md](engram-cpu-acceptance.md) | 2026-10-26 |
| [engram-gather.md](engram-gather.md) | Original host hash and BF16 CPU Engram module work. | historical record | 2026-10-26 |
| [engram-host-resident.md](engram-host-resident.md) | Host-resident Engram module wiring, memory and device limits. | current | 2026-10-27 |
| [engram-refusal.md](engram-refusal.md) | Original blanket Engram refusal before host-module wiring. | superseded by [engram-host-resident.md](engram-host-resident.md) | 2026-10-26 |
| [engram-subset-budget.md](engram-subset-budget.md) | Explicit Engram omissions and subset capacity audit. | historical record | 2026-10-26 |
| [fixserve.md](fixserve.md) | Original black-box serving rewrite and then-open bind failures. | historical record | 2026-10-26 |
| [g0-storage-map.md](g0-storage-map.md) | Release checkpoint storage measured from 48 shard headers. | current | 2026-10-26 |
| [g4-tma-plan-2026-10-27.md](archive/g4-tma-plan-2026-10-27.md) | Native import failure diagnosis versus unchanged TMA plans. | historical record | 2026-10-27 |
| [g6-single-card-memory.md](g6-single-card-memory.md) | First H200 smoke OOM diagnosis and projected memory budget. | historical record | 2026-10-26 |
| [g6-single-card-protocol.md](g6-single-card-protocol.md) | Single-card smoke protocol and verdict requirements. | current | 2026-10-26 |
| [goal-mpk-v41-status.md](archive/goal-mpk-v41-status.md) | Overnight MPK status snapshots on the lead3 branch. | superseded by [lead-status.md](lead-status.md) | 2026-10-26 |
| [h200-first-tokens.md](h200-first-tokens.md) | First synthetic-fixture device tokens and numerical limits. | historical record | 2026-10-26 |
| [h200-run-2026-10-26.md](h200-run-2026-10-26.md) | Initial H200 compile/launch evidence and TMA failure. | historical record | 2026-10-26 |
| [h200-w4a8-first-device-run.md](h200-w4a8-first-device-run.md) | First W4A8 device run and failed request determinism. | historical record | 2026-10-26 |
| [h200x4-run6-2026-10-29.md](h200x4-run6-2026-10-29.md) | 4×H200 run 6 DSpark calibration: 221.4 tok/s at k=4, 218.3 at k=5 grid vs 166.3 whole; τ with `<think>`; H200 W13 emission A/B and device profiles. | current | 2026-10-29 |
| [kv-block-reuse.md](kv-block-reuse.md) | Integrated historical KV block reuse snapshots. | historical record | 2026-10-27 |
| [kx-candidate_index.md](kx-candidate_index.md) | SM90 candidate-index implementation delivery record. | historical record | 2026-10-25 |
| [launch-readiness.md](launch-readiness.md) | Launch commands, budgets, prerequisites and untested boundaries. | current | 2026-10-27 |
| [lead-status.md](lead-status.md) | Current delivery-item status and confirming commands. | current | 2026-10-27 |
| [lead3-supervisor.md](archive/lead3-supervisor.md) | Dated CPU supervisor review/merge cycle. | historical record | 2026-10-26 |
| [manifest-crosscheck.md](manifest-crosscheck.md) | Synthetic payload and real-header manifest cross-check evidence. | current | 2026-10-27 |
| [merge-main-into-lead3-2026-10-26.md](archive/merge-main-into-lead3-2026-10-26.md) | October 26 integration parents, resolutions and acceptance. | historical record | 2026-10-26 |
| [merge-main-into-lead3-2026-10-27.md](archive/merge-main-into-lead3-2026-10-27.md) | October 27 integration resolutions and preserved tests. | historical record | 2026-10-27 |
| [mpk-round.md](archive/mpk-round.md) | Original MPK delivery-round worker and acceptance record. | historical record | 2026-10-26 |
| [mpkbind.md](archive/mpkbind.md) | Runtime binding implementation and follow-up delivery record. | historical record | 2026-10-27 |
| [mpklogcmp.md](archive/mpklogcmp.md) | Run logging, comparison and command integration delivery. | historical record | 2026-10-27 |
| [mpkweight.md](archive/mpkweight.md) | Checkpoint mapping/loading implementation and tokenizer follow-up. | historical record | 2026-10-27 |
| [mpkwire.md](mpkwire.md) | Original PersistentKernel wiring and compile-only follow-up. | historical record | 2026-10-26 |
| [nofake.md](archive/nofake.md) | Fake-runtime removal and real CPU adapter delivery. | historical record | 2026-10-27 |
| [non-goal-removed.md](non-goal-removed.md) | Off-goal deletion decisions, retained callers and totals. | current | 2026-10-27 |
| [ownership-audit.md](ownership-audit.md) | Full-checkpoint strict ownership coverage and byte accounting. | current | 2026-10-26 |
| [packed-w.md](archive/packed-w.md) | Packed FP8/FP4 loading implementation and memory evidence. | historical record | 2026-10-26 |
| [parallel-strategy.md](parallel-strategy.md) | Measured-alpha parallel strategy and per-rank accounting. | current | 2026-10-27 |
| [preflight-failure-modes.md](preflight-failure-modes.md) | Deliberately reproduced node/desktop preflight failures. | current | 2026-10-27 |
| [repo-inventory.md](repo-inventory.md) | Dated worktree/branch snapshot and archive-tag cleanup. | historical record | 2026-10-27 |
| [single-card-memory-12.md](archive/single-card-memory-12.md) | CPU allocation ledger for the fixed single-card fixture. | historical record | 2026-10-26 |
| [skip-inventory-2026-10-27.md](archive/skip-inventory-2026-10-27.md) | Desktop skip inventory before black-box test reduction. | superseded by [test-reduction.md](test-reduction.md) | 2026-10-27 |
| [smoke-engram-config.md](archive/smoke-engram-config.md) | Smoke fixture/config provenance bug diagnosis. | historical record | 2026-10-26 |
| [smoke-rehearsal-2026-10-27.md](archive/smoke-rehearsal-2026-10-27.md) | Device-free launch rehearsal and expected H200 refusal. | historical record | 2026-10-27 |
| [task1-packed-operand.md](task1-packed-operand.md) | Packed SM90 operand mapping and registration evidence. | historical record | 2026-10-26 |
| [test-reduction.md](test-reduction.md) | Black-box test reduction progress and per-file classification. | current | 2026-10-27 |
| [tma-allocation-base-2026-10-26.md](archive/tma-allocation-base-2026-10-26.md) | Task-155 output allocation-base correction evidence. | historical record | 2026-10-26 |
| [w4a8-request-determinism.md](w4a8-request-determinism.md) | Request-reset diagnosis and CPU determinism evidence. | historical record | 2026-10-26 |
| [world4.md](world4.md) | Four/eight-rank planning, memory and unmeasured four-rank alpha. | current | 2026-10-27 |
