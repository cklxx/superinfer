# GOAL — DeepSeek-V4.1 on MPK, ready for the rented benchmark

One sentence: **`--engine mpk --model <V4.1>` runs on 8×H200, produces tokens, and prints a comparison that tells us where to
optimise next — with one command, no manual steps, no silent fallback.**

Owner's words: 「目标就是 v4.1 的 mpk 可以上机测试优化性能」. Boot is planned for tomorrow morning; nothing may be guessed
overnight, everything below must be proven by a command whose output is pasted into the report.

## State at the start of this goal (measured)

| Fact | Number |
|---|---|
| plan ops / distinct kernels | 841 / 11 |
| ops wired into PersistentKernel | 605 of 841 |
| glue kernels with no mapping | 6 (276 ops; each has a written reason in `wire.UNWIRED_GLUE`) |
| `bind.py` `NotImplementedError` sites | 2 |
| tests | 82 passed, 21 skipped |
| fake-runtime end to end | 200, 8 tokens, `finish=length` |
| native runtime import | blocked: `_native/core` cython ext unbuilt |
| local CUDA | 13.4, conflicts with Mirage `vector_types.h` (`dim3` redefinition) |

## Tasks, in order. Each has one owner, one command, one number.

**T1 — finish the wiring.** Map the remaining 236 ops. For each of the six glue kernels either map it to an existing
runtime layer function or write one line in `docs/CHANGE-REQUESTS.md` saying it is unreachable and why.
Acceptance: `wire.py` table covers 841/841, or the unmapped count is zero modulo documented exceptions.
Owner: **GLUE6** (worktree `superinfer-wt/GLUE6`, branch `glue6`). One owner, no second worker on T1.

**T2 — delete the two `NotImplementedError` in `superinfer/mpk/builders/bind.py`.** `MirageRuntime.run_decode` must call
`wire_plan` and launch. Fake path untouched. Acceptance: `grep -c NotImplementedError` = 0, suite green.

**T3 — a checked-in native build recipe.** `scripts/build-mirage-native.sh` builds, in order: `cargo build --release` for
`abstract_subexpr` and `formal_verifier`, the cutlass + nlohmann headers, and the `_native/core` cython extension against
**CUDA 12.x** (not 13), then copies the artifacts into `superinfer/mpk/runtime/_native/`. It must be idempotent and print
the four artefacts with sizes. Acceptance: run it on a CUDA 12 machine; `why unavailable` returns `None`.

**T4 — S0.0 bootstrap updated with everything we learned.** flashinfer, `z3-solver`, the four native artefacts, the
checkpoint check. Acceptance: `docs/boot-execution.md` S0.0 lists them with the exact install/build command each.

**T5 — no regression on the fake path.** 8 routes, MPK engine, synthetic checkpoint: 200 + tokens + logs. Acceptance:
`.venv/bin/python -m pytest -q tests` green and one pasted HTTP response.

**T6 — node smoke, cheap: 1×H200, 4-layer synthetic checkpoint, 8 tokens, cap 5 minutes.** Pass rule: tokens come back and
`metrics()["runtime"] == "mirage"`. This is the first money spent; if it fails, stop and report, do not download weights.

**T7 — full run: 8×H200, 510.29 GB checkpoint, 48 shards.** Cap 60 minutes including download. Pass rule: `/health` 200,
first token id matches the offline path, four metrics recorded.

**T8 — the optimisation loop, one iteration defined.** Read the per-kernel records from the run; take the three roles with
the largest total µs; for each, name the candidate implementation and the expected delta; change one at a time; re-run the
bench; keep the change only if p95 improves and token ids stay identical. Deliver a before/after table.

**T9 — logs and comparison proven on a real run.** `lab/runs/mpk-<stamp>/` holds `run.jsonl`, `summary.json`,
`comparison.txt`; `lab/compare.py --rows deepinfer,mpk,ref` prints the five numbers and the 32-token diff. Acceptance: the
files exist and the table is pasted.

**T10 — the operator sheet is true.** `docs/mpk-v41-run.md` matches what actually ran, including the abort conditions and
the measured first-token time.

**T11 — cost ledger.** One row per run: GPU-minutes, what it bought, what it ruled out. No run without a row.

**T12 — stop rules.** Stop and report instead of spending more if: the smoke fails twice for the same reason; the full run
fails before `/health`; or two optimisation iterations both regress.

## Definition of done for the morning

1. `T1`–`T5` complete with pasted commands.
2. T6 smoke run, with numbers, or a blocker that names the file and the fix.
3. A single command on the node produces: tokens, four metrics, per-kernel timings, and the comparison table.
4. `docs/mpk-v41-run.md` usable by someone who has read nothing else.

## How this runs overnight

An hourly check inspects: commits on each active branch, worker panes, suite status, and the red tests. It restarts a
stalled worker, fixes a trivial red, or dispatches a new worker for an unowned task. It reports three lines each hour:
what moved, what is stuck, what it did about it.
