# docs/ index

Live contracts, plans and runbooks stay at this level. Dated task briefs and relay notes from completed work live in [archive/](archive/); they are history, not current decisions. Briefs referenced by code/tests stay at this level. Reports stay in [reports/](reports/) with their original dates and measured limits.

## Objective, status and contracts

- [okr.md](okr.md) — objectives and key results.
- [STATUS.md](STATUS.md) — MPK V4.1 gate status and evidence.
- [GOAL-mpk-v41.md](GOAL-mpk-v41.md) — the V4.1 MPK goal and task acceptance.
- [vocabulary.md](vocabulary.md) — project vocabulary and banned terms.
- [testing-policy.md](testing-policy.md) — black-box testing policy and test budget.
- [CHANGE-REQUESTS.md](CHANGE-REQUESTS.md) — approved boundary changes and retired branches.
- [CR-MPKRT-2.md](CR-MPKRT-2.md) — Mirage adapter boundary and compatibility contract.
- [ortho.md](ortho.md) — frozen serving design and signatures.
- [convergence.md](convergence.md) — serving seam responsibilities.
- [owners.tsv](owners.tsv) — ownership register.

## Execution, launch and measurement

- [checklist-w4a8-mpk.md](checklist-w4a8-mpk.md) — W4A8 MPK gates.
- [mpk-v41-run.md](mpk-v41-run.md) — running V4.1 through MPK and integration contracts.
- [runbook-real-v41.md](runbook-real-v41.md) — real-checkpoint runbook.
- [boot-plan.md](boot-plan.md) — rental steps, budgets and abort rules.
- [boot-execution.md](boot-execution.md) — operator sheet and RENTAL verdict.
- [boot-gate-kernel.md](boot-gate-kernel.md) — kernel gates K1–K7 and evidence requirements.
- [source-revision.md](source-revision.md) — source revision provenance on a benchmark node.
- [cost-ledger.md](cost-ledger.md) — per-run GPU spending and outcomes.
- [experiments.md](experiments.md) — pre-registered measurements.
- [bench-dspark.md](bench-dspark.md) — DSpark benchmark definitions.
- [log-schema.md](log-schema.md) — run log format.
- [launch-n-summary.md](launch-n-summary.md) — multi-rank launch implementation and measured limits.

## Plans and active briefs

- [plan-codex-rounds.md](plan-codex-rounds.md) — base MPK and DSpark implementation rounds.
- [plan41-summary.md](plan41-summary.md) — V4.1 feature planning results and remaining gaps.
- [plan41-values.md](plan41-values.md) — fixture values for the V4.1 planning features.
- [brief-plan41.md](brief-plan41.md) — V4.1 feature planning brief, also referenced by tests.
- [brief-8card-parallel.md](brief-8card-parallel.md) — multi-card design requirements.
- [brief-codex-eight.md](brief-codex-eight.md) — eight-card automation requirements.
- [brief-o55-launch.md](brief-o55-launch.md) — launch-readiness requirements and failure history.
- [brief-manifest.md](brief-manifest.md) — manifest-based checkpoint loading requirements.
- [brief-crosscheck.md](brief-crosscheck.md) — independent manifest/copy cross-check requirements.
- [brief-mpkwire.md](brief-mpkwire.md) — wiring task brief retained for the code's citation.

## Kernels and checkpoint mapping

- [kernels.md](kernels.md) — kernel matrix and probe interpretation.
- [kernel-matrix-v41.md](kernel-matrix-v41.md) — V4.1 kernel choices and evidence.
- [kernels-ranking.md](kernels-ranking.md) — SM90 implementation ranking.
- [checkpoint-v41.md](checkpoint-v41.md) — checkpoint tensors and MPK plan parameters.
- [glue6-summary.md](glue6-summary.md) — six glue-kernel implementation results.
- [glue6-fe-summary.md](glue6-fe-summary.md) — front-end glue-kernel implementation results.

## APIs and serving architecture

- [api.md](api.md) — HTTP routes.
- [openapi.yaml](openapi.yaml) — OpenAPI schema.
- [internal-api.md](internal-api.md) — engine capabilities.
- [interface-surface.yaml](interface-surface.yaml) — machine-readable interface surface.
- [server-architecture.md](server-architecture.md) — serving layers and ownership.
- [mpk-inside-the-seam.md](mpk-inside-the-seam.md) — MPK integration into the serving seam.
- [vllm-seam.md](vllm-seam.md) — vLLM host handoff points and gaps.
- [vllm-reuse.md](vllm-reuse.md) — vLLM reuse inventory and attribution.

## Evidence and history

- [reports/](reports/) — dated implementation reports, measurements and audits.
- [reports/repo-inventory.md](reports/repo-inventory.md) — worktree/branch inventory, archive tags and cleanup outcomes.
- [reviews/](reviews/) — code and design reviews.
- [verify/](verify/) — gate-verification evidence.
- [boot/](boot/) — boot workstream instructions and evidence.
- [archive/](archive/) — completed one-off briefs, dated snapshots and relay notes.
- [site/](site/) — documentation site.
- [prototypes/](prototypes/) — illustrative integration prototypes.
