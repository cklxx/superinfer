# MPK round — lead report (2026-10-26)

Goal: V4.1 runs on MPK, ready for one rented session, with comparison and logs coded. The lead's interface contract
is `docs/mpk-v41-run.md` §10. Every number below was re-run by the lead in the named worktree.

## Workers

| Worker | Branch @ head | Own commits | `pytest -q tests` | In lead3? | Device-only |
|---|---|---|---|---|---|
| MPKWEIGHT | `mpk-weight` @ `639b751` | 6 | 69 passed / 21 skipped alone; 72/21 after merge | yes (`b14414b`) | `load_shard(device="cuda")`; `open_checkpoint` on the real 48 shards (expect `48 510286023000`) |
| MPKBIND | `mpk-bind` @ `b8b15d1` | 8 | 69/21 alone; 72/21 after merge (the first merge was 67 passed / 5 failed, an order-dependent stub, fixed in `b8b15d1`) | yes (`c25e28f`) | G1 to G4 in `docs/mpk-v41-run.md` §7 |
| MPKBIND follow-up | `mpk-bind-2` @ `7ff963a` | 3 | 79 passed / 0 failed / 21 skipped | **no** (do-not-merge instruction) | none new. An FP8 checkpoint now refuses in 1 line with exit 1, reproduced by the lead |
| MPKLOGCMP | `mpk-logcmp` @ `58808c6` | 14 | 73/21 alone; 79/21 after merge; `gate.sh` exit 0 | yes (`85e6041`) | `scripts/run-v41-mpk.sh $M` on 8×H200 |
| MPKLOGCMP follow-up | `mpk-logcmp-2` @ `b5dcd54` | 5 | 80 passed / 0 failed / 21 skipped | **no** | the ref row against a real vLLM/SGLang server; whether it returns token ids |
| MPKWIRE | `mpk-wire` @ `a02ae3e` | 5 | 82 passed / 0 failed / 21 skipped (+3 `tests/mpk/test_wire.py`) | **no** | `wire --smoke` (sheet step B); compile and launch of all 12 registered kernel names |

Test-weakening check:
- No skip was added.
- Removed assertions:
  - The `unbound GraphPlan` case went together with its replacement, `test_bind.py::test_engine_starts_on_fake_runtime_one_delta_per_request`.
  - `test_engine_contract.py` now expects `checkpoint missing` where it expected `verified Mirage MPK model adapter`. The start now refuses on the checkpoint, not the runtime.
- Outside this team, `fix-serve` reached `main` and from there lead3 at `0d8d11c`. It cut `tests/mpk/test_serve_path.py` from 44 to 27 `assert`/`pytest.raises` lines, by its brief "rewrite the two serving tests that still assert internals". Its tests are black box and green, but I did not review it as one of my merges.
- No branch edits `superinfer/mpk/runtime/` or `deepinfer/`: `git diff --stat` is empty for both on every branch.

Interface corrections made by the lead during the round:
- I-2 named `load_hf_tokenizer`. The V4.1 MPK path uses `deepinfer_adapter.load_tokenizer` with the release
  fixups (`launch.py:190`). The synthetic tokenizer failed them (`len` 129281 vs 129280) until `639b751`.
- MPKWIRE's `moe_combine → moe_mul_sum_add_sm100` mapping holds. `tasks/hopper/task_header.cuh:30` includes
  that header in the SM90 build, so the plan's blocker text for that op ("sm100 only") is stale.

## The six items

| # | Item | Command that proves it | Verdict |
|---|---|---|---|
| 1 | `--engine mpk --model <V4.1 dir>` starts, loads, emits ids through the 8 routes | `python -m superinfer.mpk.builders.weights --synthetic D && SUPERINFER_MPK_RUNTIME=fake python -m superinfer.server --engine mpk --model D --max-model-len 256 --port P --log-format json`, then `scripts/blackbox.py --url ...` | **PASS on the synthetic checkpoint with the fake runtime**: `/health` 5 s, the same 8 ids from 2 calls, blackbox 14 passed / 0 failed. **FAIL on the real V4.1 dir**: FP8/FP4 against BF16-only tasks (`weights.py:269`), one line with exit 1 on `mpk-bind-2`. On a device it is further blocked by `launch.py:161` (one device) and `bind.py:168` (1102.93 GB > 119.85 GB) |
| 2 | the GraphPlan is executed by the copied Mirage runtime, with no hand-written scheduler | `python -m superinfer.mpk.builders.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json` (on `mpk-wire`) | **PARTIAL, unverified on a device**: 605/841 ops have a registrar in a 12-entry table and go to `PersistentKernel`. 236 ops in 6 kinds have no SM90 task, so the full plan refuses (`bind.py:175-177`). The only launchable plan is the 5-op head-only subplan |
| 3 | every run writes structured logs (per-step ids, per-step latency, per-kernel time, peak HBM, kernel names, model, commit) plus a schema file | `bash scripts/run-v41-mpk.sh --dry-run`, then validate `lab/runs/mpk-*/run.jsonl` against `superinfer/logs/run_log.schema.json` | **PASS on CPU**: 2895 records (1 run, 2869 step, 24 kernel, 1 summary), 0 without `time`, 0 schema-invalid, commit `85e6041` clean. Per-kernel `total_us` is null (pending device) |
| 4 | one command compares deepinfer, mpk and ref on the same node and load, prints 5 numbers plus the first-32 diff, and refuses on a load or commit difference | `lab/compare.py --rows deepinfer,mpk,ref ...`; the refusal check is the same run with `commit.sha` changed | **PASS on CPU**: the table prints with `pending device` cells; `REFUSED: commit.sha differs ...` with exit 3. The ref client exists only on `mpk-logcmp-2` (80/0), so on lead3 the ref row is always pending |
| 5 | `docs/mpk-v41-run.md` is a standalone operator sheet | read §0–§9; the one command is `bash scripts/run-v41-mpk.sh $M` | **PASS as written**. Expected first-token time is a floor, not a measurement: 6.5 ms per BF16 step, ≥ 13.3 s for a 2048-token prompt. Its §0 on lead3 still predicts the memory refusal; `mpk-logcmp-2` corrects that to the dtype refusal |
| 6 | everything runs without a GPU: the fake path end to end, tokens, logs, and the table with `pending device` | `bash scripts/run-v41-mpk.sh --dry-run` | **PASS**: exit 0 in 38 s; STEP preflight/deepinfer/mpk/ref/compare all PASS (deepinfer and ref "not executed: row pending device"); `VERDICT: pending device` |

lead3 @ `9369245`: `.venv/bin/python -m pytest -q tests` gives 79 passed, 21 skipped, 0 failed; `bash scripts/gate.sh` exits 0.
Three branches are verified and not merged, under the do-not-merge instruction: `mpk-bind-2`, `mpk-logcmp-2` and `mpk-wire`.

## Rental

See `docs/boot-execution.md`: the smoke is approved; the 8×H200 run is not.

RENTAL: GO for the smoke — R1 1xH200, ≈2 GPU-min, branch mpk-wire@a02ae3e; R2 8xH200 NO-GO — 236 of 841 plan ops (6 kinds) have no SM90 task, bind.py:175-177
