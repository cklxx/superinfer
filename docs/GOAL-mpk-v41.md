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
| fake-runtime end to end | 200, 8 tokens, `finish=length` |
| native runtime import | blocked locally: `_native/core` unbuilt; local CUDA 13.4 vs Mirage needs 12.x |

## The eight tasks that stand between here and a measured run

**T1 — every plan op either runs or has a written reason it cannot.** Owner: GLUE6 (branch `glue6`). Rule: search the
runtime for an existing SM90 task first; write a header only when none exists; never map an op to different maths.
Done when: coverage recomputed from the plan, and every remaining gap named in `wire.UNWIRED_GLUE`.
Proof: `python -c "..."` printing `covered/841` (paste it).

**T2 — the device launch path is real.** `MirageRuntime.run_decode` calls `wire_plan` and launches; no `NotImplementedError`
anywhere in `bind.py`. Proof: `grep -c NotImplementedError superinfer/mpk/builders/bind.py` → `0`.

**T3 — Mirage is a pinned dependency, not a copy we keep alive.** The runtime we import comes from upstream
`mirage-project` installed with its own installer (`pip install -e . -v`), not from a hand-maintained subtree with
hand-built artefacts. The repo records the pin (repo, commit), and `superinfer/mpk/runtime` shrinks to a thin adapter.

The build environment is the one upstream supports: CUDA 12.x and a compiler CMake recognises (gcc 12–14). Measured
failures that prove this matters: this box has CUDA 13.4, where Mirage's `vector_types.h` collides with the toolkit's
`dim3`; and gcc 16.2.1, where CMake aborts with `target_compile_features no known features for CXX compiler GNU 16.2.1`.
Neither is a code defect; both are environment mismatches, and the fix is a pinned toolchain, not more flags.

Proof: inside the pinned environment, `python -c "import mirage.mpk.persistent_kernel"` prints a path under
site-packages, and `bind._mirage_unavailable(RUNTIME_ROOT)` is `None`.

**T4 — S0.0 bootstrap is complete.** flashinfer, `z3-solver`, the four native artefacts, checkpoint check, in that order,
each with its exact command. Proof: `bash scripts/node-preflight.sh $M` on the node → `NODE-PREFLIGHT: PASS`.

**T5 — the fake path still serves.** MPK engine plus synthetic checkpoint: 200, tokens, logs written. Proof: one pasted
HTTP response and `lab/runs/<run>/run.jsonl` non-empty.

**T6 — device smoke, the first money: 1×H200, 5-minute cap.** Synthetic 4-layer checkpoint, 8 tokens.
Pass rule: tokens return **and** `metrics()["runtime"] == "mirage"`. If it fails twice for the same reason, stop.

**T7 — the measured run: 8×H200, cap 60 minutes.** Real checkpoint (510.29 GB, 48 shards), one command
(`scripts/run-v41-mpk.sh $M`), then four metrics plus the per-kernel table and the first-32-token diff against the
DeepInfer row. Deliverables: `lab/runs/mpk-<stamp>/summary.json`, `comparison.txt`, and `docs/mpk-v41-run.md` updated with
the measured first-token time.

**T8 — one optimisation iteration, defined.** From T7's per-kernel table take the three roles with the largest total µs;
for each name the candidate implementation and the expected delta; change one at a time; keep a change only if p95 improves
and token ids stay identical. Deliver a before/after table.

## Stop rules

Stop and report instead of spending more when: the smoke fails twice for the same reason; the full run dies before
`/health`; two optimisation iterations both regress; or a required artefact (native lib, checkpoint shard) is missing from
the image and cannot be produced inside the step's cap.

## Out of scope (do not spend the night on these)

- Kernel-matrix upgrades for the five V4.1 roles (separate effort; they change speed, not whether MPK runs).
- vLLM seam, API surface changes, documentation cleanups, test-count reduction.
- Any second wiring worker: T1 has one owner.
