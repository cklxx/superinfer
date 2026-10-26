# Audit of main, 2026-10-26: `5066503..da724a2`

Reviewer: the audit worktree on `audit-main`. Scope: the 26 commits from `5066503` (W4A8 packed-operand merge)
to `da724a2` (main and audit-main moved to `da724a2` at 19:20 while this audit ran, so it is included). Code
touched in scope: `superinfer/mpk/adapters/mirage/{single_card,bind,wire}.py`, `superinfer/mpk/builders/kv_reuse.py`,
`scripts/{smoke,bench}-w4a8.sh`, `tests/mpk/{test_bench_w4a8,test_kv_reuse,test_single_card}.py`.

```bash
export TMPDIR=/data/tmp
git log --oneline 5066503..da724a2 | wc -l                       # 26
git diff --numstat 5066503..da724a2 -- superinfer scripts tests  # single_card.py +383/-21, kv_reuse.py +170, ...
```

Headline: **main is red.** Two tests fail on `da724a2`, and both failures come from today's bench work (§0).
`single_card.py` doubled, from 420 to 782 lines. 276 of the new lines (`:493-768`) are a second bench beside the
one `run()` already had, and the old one is now unreachable (§2.1). Cuts: `audit-cuts-1` (the dead bench path) and
`audit-cuts-2` (the stale verdict assertion), each turns its failing file green (§7).

## 0. Test state of main

```bash
export TMPDIR=/data/tmp
for t in test_single_card test_bench_w4a8 test_kv_reuse test_smoke_script; do
  .venv/bin/python -m pytest -q -p no:cacheprovider tests/mpk/$t.py; done
```

| File (on `da724a2`) | Result |
|---|---|
| `test_single_card.py` | **1 failed**, 18 passed, 1 skipped (311 s) |
| `test_bench_w4a8.py` | **1 failed**, 22 passed (64 s) |
| `test_kv_reuse.py` | 7 passed |
| `test_smoke_script.py` | 11 passed |

- `test_single_card.py::test_the_dry_run_passes_with_every_g6_field[bench]` fails. This is already known: the
  commit message of `80d9f59` records the failure and the commit was merged anyway. The test drives
  `main(["bench", "--dry-run"])` and expects the *old* `run("bench")` output (`DRY map:` lines, one REPORT row).
  `main()` now sends `bench` to the *new* `bench()` (`single_card.py:773-774`), which prints neither. The cause is
  the duplicate in §2.1.
- `test_bench_w4a8.py::test_bench_two_cpu_layouts_emit_the_smoke_fields_and_the_measured_alpha` fails. `da724a2`
  rewrote its last assertion to `endswith(", layouts (1, 1, 1), (8, 8, 8)")`, but the code prints
  `...{summary(report)}; layouts ...` (`single_card.py:760`), with a semicolon.

## 1. Public symbols nobody calls

Method: for each new top-level `def`/`class` in `superinfer/`, count call sites outside its own module and test.

```bash
F=superinfer/mpk/adapters/mirage/single_card.py
for s in VerificationStep report_metrics CONFIDENCE_BUCKET_EDGES ALPHA_REPORT BENCH_WIDTHS measured_alpha bench_plan \
         rank_loader bench_cpu eight_card_device_problem bench_eight bench_rank BenchParser; do
  echo "$s module=$(rg -c "\b$s\b" $F) other=$(rg -l "\b$s\b" superinfer scripts lab --glob "!$F" \
       --glob '!superinfer/mpk/adapters/mirage/runtime/**' | wc -l)"; done
rg -n "VerificationStep\(|verification_steps=|mode=\"spec" superinfer scripts lab   # no output
rg -c "VerificationStep\(|mode=\"spec|mode=mode" tests/mpk/test_single_card.py      # 10
```

All 13 new symbols have **0 callers outside `single_card.py`**. Twelve are reached from `main` → `bench()`, so they
are bench internals rather than dead code; the bench itself is judged in §2 and §6. One is dead:

| # | Finding | Number | Verdict |
|---|---|---|---|
| 1.1 | `VerificationStep` (`single_card.py:80-90`), `CONFIDENCE_BUCKET_EDGES` (`:77`) and the `spec_fixed` / `spec_confidence` half of `report_metrics` (`:124-148`, `:155-157`): about 40 lines | 0 production constructors of `VerificationStep`; 0 calls with `mode=` or `verification_steps=`; the only production call is `report_metrics(reps, protocol)` (`:278`); 10 uses in `test_single_card.py` | **delete** until a speculative executor exists. Every base REPORT now carries 6 constant fields (`mode: "base"`, `verification_steps: 0`, `accepted_tokens_per_step: 0.0`, five empty buckets, `verified_tokens: 0`, `rejected_tokens: 0`). The module docstring admits it: "for reporting only; the executable bench still runs base" (`:34-36`). Keep the base-metrics extraction, which is a real de-duplication of `measure()`. Not cut here: it is the user's own commit (`4c61137`), and `dspark-fusion.md` §5 plans to use it. |
| 1.2 | `MirageRuntime(tp_shard=)` (`bind.py:34,38,112`) and `wire_plan(shard=)` (`wire.py:929-939`) | 1 caller (`single_card.measure`, `:219`), reachable only with 8 GPUs and `mpirun`; no test reaches it | keep. It is plumbing for the eight-rank bench, but see §6.1. |

## 2. Second implementations

| # | Finding | Number | Verdict |
|---|---|---|---|
| 2.1 | **Two `bench` commands.** `run(kind)` still has `if kind == "bench"` branches (`single_card.py:450-452`, `:455-458`) and `main` still lists `"bench"` (`:775`). But `main` sends `bench` to the new `bench()` first (`:773-774`), so `run("bench")` is unreachable. The new `bench()` re-implements `run`'s protocol override (`:713-715` vs `:455-458`, identical), its device → fixture → measure → judge sequence (`:732-737` vs `:464-469`), and its REPORT append (`:755-757` vs `:483-485`). | 7 unreachable lines; 0 callers of `run("bench")` (`rg -n 'run\("bench"\|sc\.run\(' tests superinfer` gives no output); 1 failing test (§0) that tests the dead path | **delete**, done on `audit-cuts-1` |
| 2.2 | **The collective count is re-checked three times on top of `check_tp_shards`.** `tp_shards()` already raises `ShardError` unless every rank has one allreduce per `o_proj` and per `moe_combine` plus the argmax (`tp_shard.py:228-250`, a derived count). The bench repeats the check with a literal 81 in `bench_plan` (`:529`), `bench_cpu` (`:597`) and `bench_eight` (`:633`). Six of the 13 bench tests (`test_bench_w4a8.py`, the parametrized `..._collective_count_fails_before_measurement` ×4 and `..._is_refused_before_launch` ×2) exist only to exercise these copies. They do it by monkeypatching `tp_shards` to corrupt rank 7 *after* `check_tp_shards` has run. | 3 copies, 4 literal `81`s (`rg -n '\b81\b' superinfer/mpk/adapters/mirage/single_card.py`); 6 tests | **delete** the copies and their six tests. Keep one "40-layer W4A8 release" guard in `bench_eight`, phrased as a layer and weights check. Not cut, because `bench-harness-dryrun.md` "Refusal checks" documents them as deliverables; the user decides. |
| 2.3 | **Rank slicing, twice.** `rank_loader` (`single_card.py:561-581`) re-states `CPURuntime._DTYPES` (7 identical entries, `cpu/runtime.py:159-160`) and the `frombuffer → reshape → rank_slice → contiguous` body of `CPUGroupRuntime._upload` (`cpu/runtime.py:294-301`). `test_bench_rank_fused_loader_matches_the_cpu_group_slices` proves the two agree, i.e. that they are the same code. | about 8 duplicated lines; 2 dtype tables | **move**: one `tp_shard.rank_tensor(name, dtype, shape, data, rank, world, n)` used by both. That is a refactor, so not cut. |
| 2.4 | **Two device checks.** `eight_card_device_problem` (`:608-617`, checks `"H200" in name` and sm_90 on 8 cards) and `device_problem` (`:332-348`, checks sm_90 and memory on card 0; no name check, no memory check on the eight). | 2 functions, inconsistent checks | **fix**: one `device_problem(cards, need_bytes)` |
| 2.5 | **Two dry-run plan checks.** `bench_plan` (`:511-558`) redoes `dry_run`'s map / `packed_refusal` / `device_weight_bytes` / budget / `resolve` sequence (`:404-421`). `bench_cpu` (`:584-605`) redoes `dry_run`'s synthetic write, env pop and `measure(..., "cpu")` (`:434-438`) with a different width set (`BENCH_WIDTHS` vs the default). | about 15 lines of identical logic | **merge** into `dry_run(world)`. Not cut. |

Clean in this category: the step poller (one, `wire._StepPoller`); the fixture writer (one,
`fixture.write_fixture`, unchanged today); weight fusion (`FusedLoader` is the only device loader; `rank_loader`
feeds it rather than replacing it); timing statistics (`report_metrics` *removed* the copy that was inside
`measure()`).

## 3. Analysis scaffolding inside the library

| # | Finding | Number | Verdict |
|---|---|---|---|
| 3.1 | `superinfer/mpk/builders/kv_reuse.py` (170 lines). Its own docstring: "CPU arithmetic oracle for docs/reports/kv-block-reuse.md; no serving policy is installed." | 0 importers in `superinfer/`, `scripts/` or `lab/` (`rg -n kv_reuse superinfer scripts lab --glob '!*/kv_reuse.py'` gives no output); 1 consumer, `tests/mpk/test_kv_reuse.py`, which imports it and runs it as `-m` from 1 fixture (`reuse_traces`, 2 subprocess calls). `da724a2`'s message says "six fixtures drive it as -m"; `rg -n '"-m"' tests/mpk/test_kv_reuse.py` finds 1. | **move** to `scripts/`. `d4707d8` did exactly that and `da724a2` reverted it 15 minutes later. Keeping it in `scripts/` costs the import line, the one `-m` argument and `ROOT` in the test. `d4707d8` moved the test to `tests/` but left `ROOT = parents[2]`, which points one level above the repo, and that is probably why the move looked expensive. That is three lines, not six fixtures. Left as the lead's call. |
| 3.2 | The bench section of `single_card.py` (`:493-768`, 276 lines): MPI orchestration, alpha estimates, a markdown parser | see §6 | **move** to `superinfer/bench/` (the Experiment noun's measurement-helper home, `docs/convergence.md` Experiment row) |

Clean: the DSpark tile derivations (`scripts/analysis/dspark_tiles_worker_a.py`, `scripts/dspark_tiles_crosscheck_b.py`
and their two tests, 1,043 lines) already left the repo in `d4707d8`. Copies are in `/home/ckl/agents/analysis/`.

## 4. Test-only helpers in production, production helpers copied into tests

| # | Finding | Number | Verdict |
|---|---|---|---|
| 4.1 | The spec-mode REPORT (§1.1) is a production feature whose only consumer is its test | 10 test uses, 0 production | delete (with §1.1) |
| 4.2 | `measured_alpha(path=ALPHA_REPORT)`: the `path` parameter exists for `test_bench_missing_or_changed_alpha_source_fails_closed` | 1 production caller, no argument (`:718`) | keep (cheap), noted |
| 4.3 | `test_bench_w4a8.py`'s four `test_bench_shell_breaks_always_print_fail` cases repeat `test_smoke_script.py`'s cases (exit 3, exit 0, SEGV, OOM) through `bench-w4a8.sh`, which only `exec`s `smoke-w4a8.sh`. The setup-failure, wall-clock-cap and missing-interpreter tests cover `smoke-w4a8.sh`'s new `on_exit` trap but live in the bench file. | 4 duplicated cases; 3 misplaced tests | **move** the 3 to `test_smoke_script.py`; keep one bench case for the tag |

Clean: no production module imports anything from `tests/` (`rg -n "from tests|import tests" superinfer scripts`
gives no output). The new tests copy no production helper: `test_bench_rank_fused_loader...` calls `FusedLoader` and
`fuse_weights` rather than re-implementing them.

## 5. Claims in today's reports, checked against the code

Five claims, chosen for being the most load-bearing numbers or citations:

| # | Claim | Code / measurement | Verdict |
|---|---|---|---|
| 5.1 | `bench-harness-dryrun.md`: "81 x 34.68 us = 2.80908 ms"; release shard max stored 64,776,101,896 B/card; fixture mapped 61,804,632,576 B | `81*34.68/1000 = 2.80908`; the shell dry-run test asserts both byte counts | **holds** |
| 5.2 | `bench-harness-dryrun.md` shows the final line `BENCH-W4A8: DRY-RUN PASS layouts (1, 1, 1), (8, 8, 8)` | since `80d9f59` the line is `PASS <summary>; layouts ...` (`single_card.py:760`). `summary(report)` is the *last* layout's report only (8-card), so a line that names two layouts shows one layout's numbers. | **fix-doc**, and either print a summary per layout or label it |
| 5.3 | `kv-block-reuse.md`: "6,504,960 B for the 40-layer model ... fits in H200 L2"; "about 5.49 / 1.07 µs per step" | `test_kv_reuse.py` asserts 6,504,960 / 2,821,632 B; 50 MiB = 52,428,800 B, 8 copies; `(14842608-21978)/2.7e6 = 5.489`, `(2880570-4554)/2.7e6 = 1.065` | **holds**. But its citations are against `5066503` and now drift: "`bind.py:55-57` enforces batch 1" is the HBM check at HEAD (batch 1 is `:56-58`); `wire.py:967-975` is now `:970-978` (3 lines inserted at `wire.py:929-939`). |
| 5.4 | `collectives-audit.md`: "exactly 81 allreduce collectives ... 40 + 40 + 1", and "`docs/reports/alpha-measured-8xh200.md` is absent from this checkout, and its `8card-design.md` still gives the old 1.520 ms / 2.101 ms predictions" | 81 holds (`check_tp_shards`, `tp_shard.py:241`). The alpha report is present on main (`7f83b59`), and `8card-design.md:198,218,293` gives the revised 4.081 ms | **fix-doc** (the second sentence is stale on main) |
| 5.5 | `dspark-tiles-worker-a.md:38,392`, `dspark-tiles-worker-a-crosscheck.md:19`, `dspark-tiles-crosscheck-b.md:20`, `dspark-tiles-worker-b.md:25` give `pytest tests/mpk/test_dspark_tiles_*.py` as the validation command, and `dspark-tiles-worker-a.md:28,33,43` give `python the tile derivation (kept outside the repo, ...)`, which is not a command | `ls tests/mpk/test_dspark*` finds nothing (removed in `d4707d8`); the scripts are in `/home/ckl/agents/analysis/` | **fix-doc**: point at `/home/ckl/agents/analysis/<file>` or say the commands cannot be reproduced from the repo. 5 dead commands, 3 non-commands. |

Also checked and holding: `dspark-fusion.md`'s collective arithmetic (`11 x 34.68 = 0.38148`, `94 x 34.68 = 3.25992`,
`498 = 6 x 83 → 17.27064 ms`, `83 → 2.87844 ms`), and `g6-single-card-protocol.md:40-41` ("the executable bench
currently runs `base` only"), which is true and is the reason for §1.1.

## 6. Boundary bleed

| # | Finding | Number | Verdict |
|---|---|---|---|
| 6.1 | **The bench steps around the bind seam's refusal.** `bind_runtime` refuses `world > 1` to every adapter without `runs_tp_world` (`builders/bind.py:133-137`; `port.py:97`), and only the CPU adapter sets it (`adapters/cpu/__init__.py:19`). Before today `single_card` bound only through `bind_runtime` (`git show 5066503:superinfer/mpk/adapters/mirage/single_card.py \| rg -n "import"`: `bind_runtime`, `HBM_FRACTION`, `device_weight_bytes`). Now `measure()` imports `MirageRuntime` and constructs it directly for `world > 1` (`single_card.py:213-221`), together with `tp_shard`/`rank_parameters` and its own `rank_loader`. The adapter's declared capability (`runs_tp_world` unset) and its code path now disagree. | 1 seam bypassed; 3 new cross-module imports in `measure` | **fix**: declare `runs_tp_world`, or a per-rank capability, on the Mirage binder and bind through `bind_runtime(..., world=, rank=)`, or keep the eight-rank path out of the adapter |
| 6.2 | **Library code parses a markdown report at runtime.** `ALPHA_REPORT = Path(__file__).parents[4] / "docs/reports/alpha-measured-8xh200.md"` and a regex over its title (`:495-508`). The bench fails when `docs/` is absent (any install that is not a checkout) or when someone retitles the report. The source string is repeated as a literal at `:557` instead of using `ALPHA_REPORT`. | 1 runtime read of `docs/`; 2 copies of the path | **fix**: put the measured alpha in a data constant next to `tp_shard`'s existing 34.68 µs mention (`tp_shard.py:20`, `ownership.py:3`), cite the report in a comment |
| 6.3 | **The Mirage adapter module runs the CPU adapter and MPI.** `bench_cpu` (`:584-605`) runs `runtime_name="cpu"` with `world=8` (CPUGroupRuntime); `bench_rank` (`:650-692`) is an `mpi4py` worker. Neither is Mirage's concern; the Experiment row of `docs/convergence.md` places measurement helpers in `superinfer/bench/`. (`dry_run` already ran the CPU adapter from here before today, so that half is older debt that today extended.) | 276 lines (`:493-768`) | **move** to `superinfer/bench/` (with §3.2) |

Clean: `wire.py` and `bind.py` changed by 5 and 3 lines, only to carry `shard` through; no new imports and no new
knowledge of the engine or server. `kv_reuse.py` imports only builders. `scripts/*.sh` call only
`single_card`. Nothing in scope touches `superinfer/server`, `superinfer/engine`, or
`superinfer/mpk/adapters/mirage/runtime/` (`git diff --stat 5066503..da724a2 -- superinfer/server superinfer/engine superinfer/mpk/adapters/mirage/runtime`
gives no output).

## 7. Cuts made

Each cut is on its own branch off `da724a2`. Merging both makes all four files green:

- **`audit-cuts-1`**: removes `run()`'s two unreachable `kind == "bench"` blocks and `"bench"` from `main`'s
  fall-through, drops the `[bench]` parametrization of `test_the_dry_run_passes_with_every_g6_field` (it tested the
  dead path; the live `bench()` has its own dry-run test), and corrects the module docstring's `bench` usage line,
  which omitted `--model` and `--layout`. −14 / +6 lines. On the branch, `test_single_card.py` gives 18 passed, 1 skipped (it was 1 failed) and
  `test_smoke_script.py` gives 11 passed. `test_bench_w4a8.py` still has its one failure from main (22 passed); that
  failure is unrelated to this cut and is what `audit-cuts-2` fixes.
- **`audit-cuts-2`**: `test_bench_w4a8.py` expects `"; layouts ..."`, which is what `single_card.py:760` prints.
  1 line. On the branch, `test_bench_w4a8.py` gives 23 passed (it was 1 failed).

Not cut, recommended above: §1.1 (spec REPORT), §2.2 (81 re-checks), §2.3–2.5 (merges), §3.1 (kv_reuse location),
§6.1–6.3 (seam, alpha source, bench location). Each needs either the user's call on deliberate work or a
refactor rather than a deletion.

## 8. Areas checked and found clean

- `scripts/smoke-w4a8.sh`: the `on_exit` trap and the `PIPESTATUS` tee check are on the main line (a verdict line on
  every exit) and are tested.
- `scripts/bench-w4a8.sh`: 18 lines; it only `exec`s the smoke wrapper with `--layout all`.
- `wire.py` `shard` plumbing: `_register(shard=)` already existed for `register_only`; `wire_plan` now passes it
  and refuses a shard that does not own the plan (`:938-939`). No duplication.
- `bind.py`: the `tp_shard` argument only; the HBM and batch checks are unchanged.
- `superinfer/mpk/adapters/mirage/runtime/`: untouched in scope.
- Reports with no code claims to break (`ownership-audit.md`, `dspark-tiles-*.json`): not checked beyond §5.
