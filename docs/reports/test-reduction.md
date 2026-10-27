# Test reduction: from 614 collected tests to a black-box set

Task brief: /data/tmp/si-briefs/tests.md (user's order 2026-10-27 12:20). **Step 1, inventory only. Nothing is deleted
in this commit.** The per-function list is in `docs/reports/artifacts/test-inventory.tsv`: file, function, class,
and a one-line reason. For KEEP rows the reason names the entry point and what the test asserts.

## Rule

- **KEEP (black-box).** The test drives a real entry point and asserts only on what that entry point prints or
  returns: its exit code, its verdict lines (`BENCH-*`, `SMOKE-*`, `DSPARK-BENCH`, `PREFLIGHT-*`, `LAUNCH-*`,
  `MERGE *`), its HTTP responses, or the artifacts it documents writing (`report.jsonl`, `plan.json`, manifests, the
  ledger). Entry points are:
  - a `scripts/*` script run as a subprocess;
  - a `lab/*.py` CLI;
  - the server's HTTP routes;
  - two package CLIs that are documented user boundaries: `python -m superinfer.server` and
    `python -m superinfer.kernels.probe`.

  The test may build its inputs with internal helpers: fake checkpoints, a local HTTP endpoint, a stub engine.
- **DROP (white-box).** The test calls internals directly, asserts on internal structures, monkeypatches internals,
  lints source text, or runs a CUDA harness against an internal task header. These cases also count as DROP:
  - calling a CLI's `main()` in-process, such as `sc.main`, `run_preflight.main` or `budget.main`. The reason
    column marks these `convertible`. If step 4 finds a criterion that only such a test guards, the criterion gets
    a subprocess check instead.
  - builder-module CLIs (`python -m superinfer.mpk.builders.*`), which are developer tools, not goal boundaries.
  - running a shell function cut out of `run-v41-mpk.sh`, which is not the script.
- **MIXED.** The test drives an entry point but also checks the result through an internal oracle. Step 3 keeps
  the black-box assertions and deletes the internal ones. The test is dropped if nothing black-box remains.
- **In-process HTTP.** Most of `tests/server/http/test_routes.py` runs `TestClient(create_app(stub))` in process.
  That counts as KEEP, because the HTTP contract is the boundary. Step 2 checks how much of it `scripts/blackbox.py`
  already covers against a real `python -m superinfer.server`.

## Before (main 36bc44a, 2026-10-27)

| | count | command |
| --- | --- | --- |
| test files | 77 (60 in `tests/mpk`) | `find tests -name 'test_*.py'` |
| test functions | 393 (330 in `tests/mpk`) | AST walk, top-level `def test_*` |
| collected | 614 (534 in `tests/mpk`) | `pytest --collect-only -q tests` |
| classified | 87 KEEP, 18 MIXED, 288 DROP functions; collected 125 KEEP, 22 MIXED, 467 DROP | `test-inventory.tsv` |
| files | 6 keep whole, 21 split, 50 drop whole | |
| `scripts/gate.sh` (`pytest -q tests` + 3 smokes) | 15-16 min idle, 20+ min under load (brief); not re-run, by the 12:20 rule | |
| black-box gate `bash /data/tmp/si-briefs/bb-gate.sh` | `BB-GATE: PASS at 36bc44a`, **15.2 s** wall at load 17-35 | `s=$(date +%s.%N); bash .../bb-gate.sh; ...` |

The bb-gate run breaks down as: http-contract 1 s (`blackbox: 14 passed, 0 failed`), smokes 0-1 s each,
eight-dry-run 4 s, single-dry-run 9 s.

## Per file

The files at the end of the list are held by other workers. The brief says to change them last, and only after
asking the coordinator: `test_launch.py` (si-preflight), `test_engram_*` (si-engram), `test_manifest_crosscheck.py`
(si-manifest), `test_bench_eight.py` (si-green), and `test_ownership.py` plus `test_world4.py` (si-world4's item-4
branch). `test_world4.py` is not on main yet. Its tests drive `bench-eight-w4a8.sh` and are KEEP, except
`test_target_plan_takes_no_alpha_at_world_4`, which is DROP.

| file | keep | mixed | drop | action |
| --- | --- | --- | --- | --- |
| `tests/mpk/test_argmax_slots_device.py` | 0 | 0 | 1 | drop file |
| `tests/mpk/test_bench_dspark.py` | 6 | 0 | 0 | keep |
| `tests/mpk/test_bench_eight.py` | 10 | 1 | 0 | split (last; ask: si-green) |
| `tests/mpk/test_bench_eight_manifest.py` | 2 | 2 | 2 | split |
| `tests/mpk/test_bench_layouts.py` | 2 | 0 | 10 | split |
| `tests/mpk/test_bench_w4a8.py` | 6 | 0 | 9 | split |
| `tests/mpk/test_convert.py` | 0 | 1 | 5 | split |
| `tests/mpk/test_cpu_group.py` | 0 | 0 | 2 | drop file |
| `tests/mpk/test_cpu_runtime.py` | 0 | 0 | 7 | drop file |
| `tests/mpk/test_determinism.py` | 0 | 0 | 4 | drop file |
| `tests/mpk/test_dspark_executor.py` | 6 | 0 | 0 | keep |
| `tests/mpk/test_dtype_policy.py` | 0 | 0 | 4 | drop file |
| `tests/mpk/test_engram_budget.py` | 0 | 0 | 11 | drop file (last; ask: si-engram) |
| `tests/mpk/test_engram_cpu.py` | 0 | 0 | 5 | drop file (last; ask: si-engram) |
| `tests/mpk/test_engram_hash.py` | 0 | 0 | 2 | drop file (last; ask: si-engram) |
| `tests/mpk/test_engram_packed_cpu.py` | 0 | 0 | 6 | drop file (last; ask: si-engram) |
| `tests/mpk/test_engram_refusal.py` | 0 | 0 | 9 | drop file (last; ask: si-engram) |
| `tests/mpk/test_engram_selection.py` | 0 | 0 | 5 | drop file (last; ask: si-engram) |
| `tests/mpk/test_engram_subset.py` | 0 | 0 | 2 | drop file (last; ask: si-engram) |
| `tests/mpk/test_engram_subset_accounting.py` | 0 | 0 | 2 | drop file (last; ask: si-engram) |
| `tests/mpk/test_fixture.py` | 0 | 0 | 9 | drop file |
| `tests/mpk/test_fused_load.py` | 0 | 0 | 3 | drop file |
| `tests/mpk/test_glue6_device.py` | 0 | 0 | 6 | drop file |
| `tests/mpk/test_glue6_fe_device.py` | 0 | 0 | 6 | drop file |
| `tests/mpk/test_kv_reuse.py` | 0 | 3 | 1 | split |
| `tests/mpk/test_launch.py` | 14 | 0 | 0 | keep (last; ask: si-preflight) |
| `tests/mpk/test_logits_capture_device.py` | 0 | 0 | 3 | drop file |
| `tests/mpk/test_manifest_crosscheck.py` | 0 | 0 | 2 | drop file (last; ask: si-manifest) |
| `tests/mpk/test_missing_checkpoint.py` | 1 | 0 | 1 | split |
| `tests/mpk/test_moe_grid.py` | 0 | 0 | 4 | drop file |
| `tests/mpk/test_node_bootstrap.py` | 4 | 0 | 0 | keep |
| `tests/mpk/test_ownership.py` | 0 | 0 | 7 | drop file (last; ask: si-world4 item 4) |
| `tests/mpk/test_packed.py` | 0 | 0 | 6 | drop file |
| `tests/mpk/test_packed_device.py` | 0 | 0 | 5 | drop file |
| `tests/mpk/test_plan41.py` | 0 | 0 | 4 | drop file |
| `tests/mpk/test_port.py` | 0 | 0 | 5 | drop file |
| `tests/mpk/test_preflight_graph.py` | 0 | 1 | 10 | split |
| `tests/mpk/test_ranks.py` | 0 | 1 | 8 | split |
| `tests/mpk/test_relaunch_memory.py` | 0 | 0 | 2 | drop file |
| `tests/mpk/test_request_reset.py` | 0 | 0 | 4 | drop file |
| `tests/mpk/test_run_preflight.py` | 1 | 0 | 4 | split |
| `tests/mpk/test_serve_path.py` | 0 | 1 | 1 | split |
| `tests/mpk/test_single_card.py` | 1 | 0 | 11 | split |
| `tests/mpk/test_smoke_rehearsal.py` | 2 | 0 | 4 | split |
| `tests/mpk/test_smoke_script.py` | 7 | 0 | 1 | split |
| `tests/mpk/test_tma_align.py` | 0 | 0 | 3 | drop file |
| `tests/mpk/test_tma_native_plan.py` | 0 | 0 | 2 | drop file |
| `tests/mpk/test_tp_bind.py` | 0 | 0 | 3 | drop file |
| `tests/mpk/test_tp_ranks.py` | 0 | 1 | 3 | split |
| `tests/mpk/test_tp_shard.py` | 0 | 0 | 5 | drop file |
| `tests/mpk/test_v41_attention_equiv.py` | 0 | 0 | 2 | drop file |
| `tests/mpk/test_v41_attention_ref.py` | 0 | 0 | 2 | drop file |
| `tests/mpk/test_v41_builder.py` | 0 | 0 | 2 | drop file |
| `tests/mpk/test_v41_kernel_names.py` | 0 | 0 | 1 | drop file |
| `tests/mpk/test_v41_moe_plan.py` | 0 | 0 | 3 | drop file |
| `tests/mpk/test_v41_rope_tables.py` | 0 | 0 | 4 | drop file |
| `tests/mpk/test_v41_weights.py` | 0 | 0 | 3 | drop file |
| `tests/mpk/test_weight_budget.py` | 0 | 0 | 4 | drop file |
| `tests/mpk/test_wire.py` | 0 | 0 | 21 | drop file |
| `tests/mpk/test_wired_weights.py` | 0 | 0 | 6 | drop file |
| `tests/server/engine/test_mpk_batch_contract.py` | 0 | 0 | 2 | drop file |
| `tests/server/http/test_routes.py` | 16 | 0 | 0 | keep |
| `tests/server/http/test_wiring.py` | 2 | 0 | 2 | split |
| `tests/server/kernels/test_attention_sm90.py` | 0 | 0 | 3 | drop file |
| `tests/server/kernels/test_candidate_index.py` | 0 | 0 | 2 | drop file |
| `tests/server/kernels/test_decode_index.py` | 0 | 0 | 3 | drop file |
| `tests/server/kernels/test_index_topk.py` | 0 | 0 | 1 | drop file |
| `tests/server/kernels/test_kernel_exports.py` | 0 | 0 | 2 | drop file |
| `tests/server/kernels/test_probe.py` | 2 | 1 | 0 | split |
| `tests/server/kernels/test_rope_cast.py` | 0 | 0 | 3 | drop file |
| `tests/server/kernels/test_table.py` | 0 | 0 | 2 | drop file |
| `tests/server/lab/test_compare_report.py` | 2 | 0 | 0 | keep |
| `tests/server/lab/test_compare_rows.py` | 0 | 2 | 1 | split |
| `tests/server/lab/test_run.py` | 1 | 0 | 1 | split |
| `tests/server/lab/test_run_log.py` | 2 | 3 | 1 | split |
| `tests/server/test_disagg_transfer.py` | 0 | 0 | 1 | drop file |
| `tests/server/test_engine_contract.py` | 0 | 1 | 7 | split |

## Helpers

These helpers lose their only users, so they go with the DROP tests:
- `tests/server/engine_contract.py`: only `engine/test_mpk_batch_contract.py` uses it.
- `tests/server/lab/_support.py`: no importer found.
- `tests/mpk/_relaunch_memory_probe.py`: used by `test_relaunch_memory.py` and `test_fused_load.py`.
- `tests/mpk/_v41_attention_data.py`: used by the attention tests.
- the CUDA harnesses `tests/mpk/_*.cu`.
- `tests/mpk/_checkpoint.py`, once no remaining test imports it. Step 3 confirms each of these with grep before
  deleting.

Kept: `tests/conftest.py` (duplicate-name check, env restore), `tests/server/conftest.py` (`client`,
`live_server`), and `tests/server/lab/conftest.py` (`lab_cli`, `experiment_run`).
