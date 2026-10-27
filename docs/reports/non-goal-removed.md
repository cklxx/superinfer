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
| `bench/small/kpool_compress.py` | 139 | move → deleted | GLM index-pool op; `run_all.py` discovers `bench/small/*.py` by glob, no list to edit | 0dd17f5 |
| `bench/small/situ_and_mul.py` | 70 | move → deleted | Kimi SiTU op; also cited by `lab/configs/m_fusion.yaml` as its fused "SiLU + multiply", which it is not (SiTU) — the citation is dropped | 0dd17f5 |
| `bench/small/causal_conv1d.py` | 86 | move → deleted | GLM/Kimi KDA conv; 0 importers | 0dd17f5 |
| `superinfer/mpk/adapters/mirage/qwen3.py` | 472 | move → deleted | only caller `bind.py:231` `family_backend`, now `return None`; the server CLI refuses `--model-family qwen3` before any engine (`'qwen3' is not a valid ModelFamily`, before and after) | 02a8d15 |
| `superinfer/mpk/adapters/mirage/runtime/models/qwen3/` | 698 | move → deleted | loaded only by `qwen3.py:267`; `NOTICE` copy line removed | 02a8d15 |
| `tests/server/test_engine_contract.py` | 6 | test for the deleted backend | the `qwen3` "needs a local checkpoint" block, which only the removed backend raised | 02a8d15 |
| `scripts/kv_reuse.py` | 170 | move → deleted | 0 production callers; arithmetic report oracle | e74f125 |
| `tests/mpk/test_kv_reuse.py` | 128 | test for the deleted script | imports and runs only `scripts.kv_reuse` | e74f125 |
| `csrc/asc_utils.cpp` | 0 | move → **kept** | the audit's 1 line is an include-path change in deepinfer's Ascend NPU extension (`setup.py:45`); deleting the file breaks the NPU build, and the old `third_party/acl/inc/` path does not exist in the tree | — |
| `scripts/8card/lat.py` | 41 | move → deleted | 0 executable consumers; design-search arithmetic behind `docs/reports/8card-design.md` | f2c0468 |
| `scripts/8card/mem.py` | 63 | move → deleted | 0 executable consumers; byte arithmetic behind the same report | f2c0468 |
| `scripts/single-card-memory.py` | 230 | move → deleted | 0 callers in scripts/tests/superinfer; prints headroom, no pass/fail | f2c0468 |
| `scripts/check_vocabulary.py` | 180 | delete → deleted | 0 gate/build callers (`scripts/gate.sh` no longer runs it) | f2c0468 |
| `docs/prototypes/vllm_engine.py` | 320 | move → deleted | 0 importers in superinfer/tests; vLLM backend, not MPK | 28f5cb6 |
| `docs/prototypes/test_vllm_engine.py` | 168 | move → deleted | the prototype's own test, outside `tests/`; `docs/vllm-seam.md` acceptance step 1 and the `docs/README.md` link removed | 28f5cb6 |
| `superinfer/cache/prefix_index.py` (+ empty `__init__.py`) | 160 | delete → deleted | 0 code callers, 0 test importers (`tests/server/cache/` is already gone); 9 `interface-surface.yaml` entries removed (totals 815 → 806); `internal-api.md` §7, `vllm-seam.md`, `convergence.md` updated | b5ad293 |
| `scripts/convert-w4a8.py` requantisation path | 0 | keep-with-reason → **kept** | the release has 0 lossy groups, but `scripts/node-preflight.sh:180` names `scripts/convert-w4a8.py` as the fix for a widened BF16 checkpoint on a node, so BF16 → W4A8 quantize is on the goal; header classification and malformed-input refusal stay (G1) | — |
| `scripts/bench_eight_w4a8.py` rank-copy path | 0 | keep-with-reason → **kept** | the manifest route is the default (`--no-copy`), but `--copy` is still a CLI option and the reference route of `test_local_snapshot_is_read_through_a_manifest_and_serves_the_same_rank_bytes` (700347d): manifest bytes must equal the sparse copy's | — |

Reports under `docs/reports/` and `docs/archive/` that cite a removed path are records of past runs and are left as
written; the commit under `archive/pre-item7` still has every file they name.

Step 1 notes: the GLM/Kimi plans stay. Coordinator ruling (superinfer-43, after PR #22): GLM-5.3-Flash is in the OKR's
top goal, and removing a model family is a product decision beyond the audit. So `glm53`/`kimi_k3`/`plan.py`, the registry
families, the dry-run, fixtures and chat routing are kept. `docs/interface-surface.yaml` dropped the 21 entries for the
deleted symbols (`ports.runtime.*`, `ports.worker.*`, the two executor classes; a2f1cd2). Its `totals` were already one
short of its entry count before (837 entries, total 836). The dry-run verdicts are unchanged against `archive/pre-item7` (`python -m superinfer.server --dry-run --engine deepinfer
--model tests/server/models/fixtures/{glm_5_3,kimi_k3}` → `DRY-RUN: CONFIG OK` / `DRY-RUN: CONFIG FAIL — precision` on
both trees). Only the MISSING text changed: `runtime factory (superinfer/models/ports/worker.py; ...)` became
`runtime (no port executor; ...)`.

## Totals

19 audit modules: 15 deleted whole, 2 deleted in part (the executor classes in `glm53`/`kimi_k3`), 2 kept (`plan.py` for the
dry-run, `csrc/asc_utils.cpp`). 3,091 lines of deleted files and classes, plus 6 test lines and 21 + 9 interface-surface
entries. The audit counted 3,216 lines over its 19 modules. Kept from those: `plan.py` 159 and the `glm53`/`kimi_k3`
`build_plan` remainder (50 + 50). Added beyond the audit: `test_kv_reuse.py` 128. Every step: `BB-GATE: PASS`, with
`BENCH-eight-W4A8: PASS dry-run planning only` (`bash /data/tmp/si-briefs/bb-gate.sh`). The full `pytest tests` suite
named in `delete.md` was not run (black-box rule, 12:20).
