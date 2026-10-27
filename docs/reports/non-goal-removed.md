# Non-goal code removed (item 7)

Source of the rulings: `docs/reports/code-audit-2026-10-27.md`, "Non-goal findings and suspect rulings". The archive is
git history at the local tag `archive/pre-item7` (= main `f7ad8b6`); nothing is copied into the tree. Lines are the
removed lines from `git diff --numstat archive/pre-item7`. Each step is verified by `bash /data/tmp/si-briefs/bb-gate.sh`,
whose eight-card check runs `bash scripts/bench-eight-w4a8.sh --dry-run`.

| path | lines | ruling | caller check | commit |
|---|---|---|---|---|
| `superinfer/models/ports/worker.py` | 97 | move → deleted | `rg -n "register_models\|ports\.worker" superinfer tests scripts lab bench`: only its own def | 6a13a41 |
| `superinfer/models/ports/runtime.py` | 51 | move → deleted | `PortRuntime`/`HybridPort` used only by the two executor classes below | 6a13a41 |
| `superinfer/models/ports/glm53.py` | 6 of 56 | move → executor class deleted, `build_plan` kept | `superinfer/server/dryrun.py:273` calls `glm53.build_plan` for the GLM memory estimate (audit missed this caller) | 6a13a41 |
| `superinfer/models/ports/kimi_k3.py` | 6 of 56 | move → executor class deleted, `build_plan` kept | same, `kimi_k3.build_plan` | 6a13a41 |
| `superinfer/models/ports/plan.py` | 0 of 159 | move → **kept** | `ModelPlan` and its configs are what `build_plan` returns to `dryrun.py` | 6a13a41 |
| `bench/small/kpool_compress.py` | 139 | move → deleted | GLM index-pool op; `run_all.py` discovers `bench/small/*.py` by glob, no list to edit | step 2 |
| `bench/small/situ_and_mul.py` | 70 | move → deleted | Kimi SiTU op; also cited by `lab/configs/m_fusion.yaml` as its fused "SiLU + multiply", which it is not (SiTU) — the citation is dropped | step 2 |
| `bench/small/causal_conv1d.py` | 86 | move → deleted | GLM/Kimi KDA conv; 0 importers | step 2 |

Step 1 notes: the GLM/Kimi plans stay. Coordinator ruling (superinfer-43, after PR #22): GLM-5.3-Flash is in the OKR's
top goal, and removing a model family is a product decision beyond the audit. So `glm53`/`kimi_k3`/`plan.py`, the registry
families, the dry-run, fixtures and chat routing are kept. `docs/interface-surface.yaml` dropped the 21 entries for the
deleted symbols (`ports.runtime.*`, `ports.worker.*`, the two executor classes; step 3). Its `totals` were already one
short of its entry count before (837 entries, total 836). The dry-run verdicts are unchanged against `archive/pre-item7` (`python -m superinfer.server --dry-run --engine deepinfer
--model tests/server/models/fixtures/{glm_5_3,kimi_k3}` → `DRY-RUN: CONFIG OK` / `DRY-RUN: CONFIG FAIL — precision` on
both trees). Only the MISSING text changed: `runtime factory (superinfer/models/ports/worker.py; ...)` became
`runtime (no port executor; ...)`.
