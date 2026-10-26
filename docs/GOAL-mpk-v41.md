# GOAL — DeepSeek-V4.1 on MPK, ready for the rented benchmark

**`--engine mpk --model <V4.1>` runs on H200, emits tokens, prints four metrics and a per-kernel breakdown, so the next
optimisation step is chosen from data.** Nothing else is in scope. Kernel-matrix upgrades, vLLM seam work and doc cleanups
are separate efforts and are not blockers here.

Boot is planned for tomorrow morning. Every task below must be proven by a pasted command.

## State (measured, after merging lead3 into main, 3cb82cd)

| Fact | Number |
|---|---|
| plan ops / distinct kernels | 841 / 11 |
| ops wired into PersistentKernel | 565 of 841 |
| glue kernels with no runtime implementation | 6, each with a written reason in `wire.UNWIRED_GLUE` |
| `bind.py` `NotImplementedError` sites | 0 |
| tests | 85 passed, 21 skipped |
| CPU-adapter end to end (branch no-fake) | 200, 32 ids from real torch maths on the tiny 4-layer synthetic checkpoint, `finish=length` |
| native runtime import | blocked locally: `_native/core` unbuilt; local CUDA 13.4 vs Mirage needs 12.x |

## The eight tasks that stand between here and a measured run

**T1 — every plan op either runs or has a written reason it cannot.** Owner: GLUE6 (branch `glue6`). Rule: search the
runtime for an existing SM90 task first; write a header only when none exists; never map an op to different maths.
Done when: coverage recomputed from the plan, and every remaining gap named in `wire.UNWIRED_GLUE`.
Proof: `python -c "..."` printing `covered/841` (paste it).

**T2 — the device launch path is real.** `MirageRuntime.run_decode` calls `wire_plan` and launches; no `NotImplementedError`
anywhere in `bind.py`. Proof: `grep -c NotImplementedError superinfer/mpk/builders/bind.py` → `0`.

**T3 — Mirage comes inside, behind a wall we own (see `docs/CR-MPKRT-2.md`).**

- `superinfer/mpk/port.py` is the only vocabulary our code uses: `Plan`, `Runtime`, `PlanBuilder`, `RuntimeBinder`,
  `Metrics`. No Mirage type crosses it.
- Upstream code lives in `third_party/mirage/` pinned by `PIN`, with our changes as numbered patches in `patches/`, and
  built by `scripts/build-mirage-vendor.sh`, which also has `--check-env` that refuses on CUDA 13.x and gcc 16 with the
  measured reason instead of failing halfway.
- `superinfer/mpk/adapters/mirage/` binds the port to that tree; `superinfer/mpk/adapters/cpu/` binds it to real torch maths on
  the CPU. Two real implementations, one port; there is no fake.
- Proof: `grep -rn mirage superinfer/ --include=*.py` hits only adapter files; deleting the mirage adapter leaves the
  portable tests green; `bash scripts/build-mirage-vendor.sh --check-env` names the mismatch on this box.

**T4 — S0.0 bootstrap is complete.** flashinfer, `z3-solver`, the four native artefacts, checkpoint check, in that order,
each with its exact command. Proof: `bash scripts/node-preflight.sh $M` on the node → `NODE-PREFLIGHT: PASS`.

**T5 — the CPU path still serves.** MPK engine plus synthetic checkpoint: 200, tokens, logs written. Proof: one pasted
HTTP response and `lab/runs/<run>/run.jsonl` non-empty.

**T6 — device smoke, the first money: 1×H200, 5-minute cap.** Synthetic 4-layer checkpoint, 8 tokens.
Pass rule: tokens return **and** `metrics()["runtime"] == "mirage"`. If it fails twice for the same reason, stop.

**T7 — the measured run: 8×H200, cap 60 minutes.** Real checkpoint (510.29 GB, 48 shards), one command
(`scripts/run-v41-mpk.sh $M`), then four metrics plus the per-kernel table and the first-32-token diff against the
DeepInfer row. Deliverables: `lab/runs/mpk-<stamp>/summary.json`, `comparison.txt`, and `docs/mpk-v41-run.md` updated with
the measured first-token time.

T7 memory with the Engram tables resident (`bench --dry-run --layout 8`, line `DRY engram tables`): the tables are
(384,006,168 + 384,016,682) rows × 256 × 2 B = 366.22 GiB, 45.78 GiB per rank over 8. Beside the 36.32 GiB of (8,8,8)
weights per rank that is 82.10 GiB of the 111.62 GiB budget (0.85 × H200), **29.5 GiB of headroom per rank**. Engram
is a code gap, not a card gap: what is missing is the row gather and the gate, not the memory. Until they exist the
dry runs end `REFUSED Engram: layers 1,14 lookups not measured` (exit 0), not FAIL.

**T8 — one optimisation iteration, defined.** From T7's per-kernel table take the three roles with the largest total µs;
for each name the candidate implementation and the expected delta; change one at a time; keep a change only if p95 improves
and token ids stay identical. Deliver a before/after table.


## Judgement gates — the numbers that decide done or not

| gate | pass | how it is measured |
|---|---|---|
| G1 coverage | every plan op either mapped or named in `wire.UNWIRED_GLUE` | recomputed from `build_v41_graph` each cycle, printed as covered/841 |
| G2 launch path | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | grep |
| G3 wall | `grep -rn mirage superinfer/ --include=*.py` hits only `adapters/mirage/` | grep, one test |
| G4 two real adapters | the CPU adapter and the Mirage adapter both satisfy `port.Runtime`; deleting the Mirage adapter keeps portable tests green | pytest -m portable |
| G5 build env | `scripts/build-mirage-vendor.sh --check-env` refuses on CUDA 13.x and gcc 16 with the measured reason | script exit code |
| G6 CPU path | MPK engine over HTTP on the CPU adapter answers 200 with tokens computed by real torch maths, and writes a run log | one request + `lab/runs/*/run.jsonl` |
| G7 device smoke | tokens return **and** `metrics()["runtime"] == "mirage"` | T6 on one H200 |
| G8 measured run | four metrics + per-kernel table + 32-token diff exist for the 8-card run | T7 |

A gate that is red twice in two consecutive cycles is escalated in the hourly report by name; a gate that is green
twice is closed and only re-checked if a later commit touches its files.

## Progress ledger

`docs/STATUS.md` is a table, one row per gate, rewritten each cycle with: gate, current number, threshold, timestamp,
and the commit that produced it. It is the file that answers "where were we an hour ago" without reading chat history.

## Stop rules

Stop and report instead of spending more when: the smoke fails twice for the same reason; the full run dies before
`/health`; two optimisation iterations both regress; or a required artefact (native lib, checkpoint shard) is missing from
the image and cannot be produced inside the step's cap.

## Out of scope (do not spend the night on these)

- Kernel-matrix upgrades for the five V4.1 roles (separate effort; they change speed, not whether MPK runs).
- vLLM seam, API surface changes, documentation cleanups, test-count reduction.
- Any second wiring worker: T1 has one owner.
