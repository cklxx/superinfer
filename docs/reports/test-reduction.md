# Test reduction: from 614 collected tests to a black-box set

Task brief: /data/tmp/si-briefs/tests.md (user's order 2026-10-27 12:20). Steps 1-5 are done; the before-inventory is
below and the after-counts, the gate and the criterion table are at the end. The per-function list is in `docs/reports/artifacts/test-inventory.tsv`: file, function, class,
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

## After (branch si-tests 3680c42 + the step-5 commit, 2026-10-27)

| | before (36bc44a) | after | command |
| --- | --- | --- | --- |
| test files | 77 (60 in `tests/mpk`) | **24** (17 in `tests/mpk`) | `find tests -name 'test_*.py'` |
| test functions | 393 (330 in `tests/mpk`) | **125** (93 in `tests/mpk`), every one KEEP | AST walk, top-level `def test_*` |
| collected | 614 | **180** | `pytest --collect-only -q tests` -> `180 tests collected` |
| lines under `tests/` | | +539 -10,338 (83 files) | `git diff --shortstat 36bc44a HEAD -- tests` |
| the gate | `pytest -q tests` + 3 smokes, 15-16 min idle | **`bash scripts/gate.sh`, 88-160 s idle**, 435-733 s at load 30-58 | its last line `GATE: PASS at <sha> in <s> s` |

Main kept adding tests while the reduction ran: 33 test functions came in after step 1. They were classified the
same way (commit 1962fdc); the ones that drive a script (`test_launch` `test_mode_*`, `test_world4`) were kept.

`scripts/gate.sh` runs these checks; each prints one `GATE PASS|FAIL <check>` line:

| check | what it runs | passes on |
| --- | --- | --- |
| http-contract | `scripts/blackbox.py`: a real `python -m superinfer.server --engine stub`, all eight routes, openapi schemas | `blackbox: N passed, 0 failed` |
| smoke-serve, -short, -speculation | `scripts/black_box_smoke.py` (SYNTHETIC) | `"expectation": "PASS"` |
| eight-dry-run | `scripts/bench-eight-w4a8.sh --dry-run` | `BENCH-eight-W4A8: PASS dry-run ...` |
| single-dry-run | `W4A8_DROP_ENGRAM=1 scripts/smoke-w4a8.sh --dry-run` | `SMOKE-W4A8: DRY-RUN PASS` or `REFUSED` |
| engram-host, -tables, -decoder | `python -m superinfer.mpk.adapters.mirage.engram_host --plan host / decoder` | `ENGRAM-PLAN: PASS host: ... four ops`, `... = 49,153,462,400 B (45.78 GiB) per rank`, `ENGRAM-PLAN: REFUSED decoder` with exit 1 |
| ownership-w4, -w8, -replicas | `python -m superinfer.mpk.builders.ownership --world 4/8` | the TSVs `cmp` identical to `docs/reports/artifacts/v41-ownership-w{4,8}.tsv`; `OWNERSHIP serving replicas: 733 tensors, 2,403,743,168 B per rank, unlisted: 0; replicated: 0` |
| tree-G2, -G3, -G4 | greps over tracked and untracked-unignored `.py` | 0 `NotImplementedError` in `bind.py`; 0 files naming mirage outside `superinfer/mpk/adapters/mirage/`; 0 naming the deleted runtime |
| manifest-check | `scripts/manifest-crosscheck-release.py $MANIFEST_HEADERS` (48 real shard headers, 18 MB, not in the repo) | `MANIFEST-CHECK: PASS 0 mismatches`; without the directory it prints `GATE SKIP manifest-check` |
| collect | `pytest --collect-only -q tests` | `N tests collected in`, exit 0 |
| pytest | every `tests/**/test_*.py`, one process per file, `GATE_JOBS` (6) at a time | `N passed, 0 failed, 0 errors` |

`scripts/preflight-desktop.sh` row 4 (`tests`) now runs this gate and needs its last line to be `GATE: PASS at`. It
used to run `pytest tests` with a floor of 479 passed (3680c42). With `LAUNCH_BALANCE_USD=187.69 bash
scripts/preflight-desktop.sh four` at 3680c42 the row printed `OK tests: GATE: PASS at 3680c42 in 462 s`.

## Criterion -> black-box check

Every CPU-checkable closing criterion of items 1-4 and 6 (/data/tmp/si-briefs/*.md, docs/brief-o55-lead.md), and
every CPU-checkable gate in docs/STATUS.md:

| criterion | black-box check |
| --- | --- |
| 1. main is green | `bash scripts/gate.sh` -> `GATE: PASS at <sha>` |
| 2. manifest route: `MANIFEST-CHECK: PASS`, 0 mismatches | gate `manifest-check` (needs `$MANIFEST_HEADERS`) |
| 2. the manifest route serves the copy route's bytes | `test_bench_eight_manifest::test_cpu_bench_reports_identical` (identical eight-rank REPORT) and `test_manifest_and_copy_describe_the_same_rank_cut`; `test_bench_eight::test_local_snapshot_is_read_through_a_manifest_...` (payload reads = the sparse fetch's bytes) |
| 3. an Engram config plans without the refusal, the plan names the four ops | gate `engram-host` |
| 3. per-rank table bytes 45.78 GiB at world 8 | gate `engram-tables` |
| 3. Engram without a hash producer is still refused | gate `engram-decoder` (exit 1) |
| 3. the CPU `/generate` and the dry run still pass | `test_serve_path` (real server), gate `single-dry-run`, `eight-dry-run` |
| 4. `[81]x8` and `[81]x4` collectives | `test_bench_eight::test_dry_run`; `test_world4::test_world_4_dry_run_plans_81_collectives_on_4_ranks_with_alpha_n_a` (collectives.txt `[81]*4`) |
| 4. 70.82 GiB per card at world 4, 4-way alpha `n/a` | the same world-4 test (`70.82 GiB on the device`, `ALPHA n/a`, `81 x alpha n/a`, no `34.68`) |
| 4. ownership TSV regenerated | gate `ownership-w4`, `ownership-w8` |
| 6. the preflights fail loudly on the six old failure modes | `test_launch::test_mode_*` (preflight-node / preflight-desktop / launch_guard FAIL rows) |
| kailun: no silent replica | gate `ownership-replicas` |
| G1 coverage: every op mapped and wired | gate `eight-dry-run` (the plan refuses on unmapped or unwired ops before PASS); `test_smoke_script::test_the_real_dry_run_passes_without_an_engram_refusal` (`DRY map: 0 unmapped ops`, `unwired kinds none`) |
| G2, G3, G4 | gate `tree-G2`, `tree-G3`, `tree-G4` |
| G5 build env refuses on a mismatch | none on the CPU: `scripts/build-mirage-native.sh` needs the native toolchain (STATUS measured it by hand) |
| G6 CPU path: one HTTP request returns prompt-dependent ids | `test_serve_path::test_one_request_returns_prompt_dependent_ids_and_repeats_them` |
| multi-rank serving equals one rank; a dead rank fails loudly | `test_serve_path::test_ranks_serve_the_single_rank_ids`, `test_a_killed_pipeline_rank_fails_the_request_and_health_names_it` |
| G7, G8 | device only |

## Named gaps (no black-box check today)

- **Ownership invariants.** Every byte owned exactly once, one owner per routed expert, FP8 scales cut on their codes'
  blocks: these were `test_ownership` checks. They are held only because the committed maps must regenerate byte
  for byte, so a deliberate change to the map would not be re-validated. To close: the ownership CLI prints and
  checks them (it checks the byte total today), and the gate reads that line.
- **The port's adapter independence** (`port.py` imports no adapter; adapters satisfy the port's conformance). No
  CLI exposes it. To close: a `python -m superinfer.mpk.port --check` line.
- **Kernel and task numerics on a device** (the deleted CUDA harnesses, including the Engram tasks). To close: device
  check CLIs like si-preflight's hc device check, run on the node, not in this gate.
- **Unit-level refusals** that no CLI reaches: the convert rule table on the release headers (`convert.dry_run` on
  `release_index`), `read_tensor` short reads, and `RunLog` schema refusal.
- **G5** (see above) and the `manifest-check` skip on a box without the 18 MB of headers.
