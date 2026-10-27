# Launch readiness for the V4.1-Flash MPK/W4A8 line: what we know, what it cost, and the plan we need

You are the systems lead for one deliverable. Read this whole brief, then produce the plan it asks for. English.

## 1. The goal, in kailun's words

Run **DeepSeek-V4.1-Flash on MPK** (Mirage persistent kernel, vendored into our `superinfer` fork) with **W4A8 weights**:
dense/attention FP8, routed experts MXFP4 packed, everything else BF16. Order of work: single card proves the path, then the
eight-card release run, then DSpark (variable-length, confidence-scheduled speculative verification) inside the same
engine. Deliverable for each stage: a verdict line and numbers that a stranger can re-derive from the logs.

## 2. What is already true, measured

**Single card, H200, W4A8 fixture of 8 release layers, PASS**
```
deterministic: true
decode 105.09 tok/s      ITL p50 9.515 ms / p95 9.54 ms      e2e 11.76 tok/s
TTFT 19,335.6 ms (prompt 2048, out 256, greedy, 100 warmup, 3 reps)
peak HBM 62.83 GB        plan 196 ops, weights w4a8, 57.57 GiB, 17,998 tasks, 374 events
```
The same protocol FAILED before the fix with `deterministic: false` and 113.59 tok/s; the root cause was request state
(index caches) not reset between requests — the reset costs about 8 % of decode throughput.

**Eight-card alpha, measured on 8×H200 NV18**
```
alpha = 34.68 us per collective at 10,240 B (flat 32.7–35.7 us between 2.5 KB and 40 KB)
81 collectives/token  = 2.80908 ms/token      strict ownership 170 collectives = 5.8956 ms/token
```
The old design assumed 1.92 us and predicted 1.52 ms/token; that document is void. The objective function is
**collective count × alpha**, not bytes moved. Replicated KV wins because 81 × 34.68 us < 170 × 34.68 us.

**Eight-card plan, dry run on the real release**
```
8 cards, all sm90, 150,111,715,328 B each, all-to-all NVLink
world=8, w4a8, 901 ops per rank, 36.32 GiB of weights per rank on the device, budget 111.62 GiB
0 unmapped ops, 46,408 packed tensors, collectives/token = [81]*8 (41 o_proj-ish + 40 moe_combine + argmax)
rank shards: 6 × 64,776,101,632 B and 2 × 64,776,101,896 B  — byte-identical to the ownership TSV
engram tables 366.22 GiB total = 45.78 GiB/rank; resident beside the weights 82.09 GiB, headroom 29.52 GiB
```

**The release checkpoint**
```
90 files, 510.3 GB, NOT gated, 48 safetensors (two of 101.5 GB)
convert-w4a8.py on it: 96,085 tensors, 88 groups, 510,286,023,000 bytes out, 0 requantised groups
```
That last line is the important one: the release is **already** W4A8-shaped. Our conversion rewrote it byte for byte.

## 3. What it cost, and why — the failure taxonomy

One 8×H200 node at $48.95/h burned **9,410 s = $128** and produced no device numbers for the eight-card layout. The
account is now at $0. Breakdown of those 157 minutes, with the cause of each waste:

| Minutes | Spent on | Why it was waste | The guard that should exist |
|---|---|---|---|
| 20 | downloading 476 GB | legitimate | none needed |
| 65 | `convert-w4a8.py` | output was byte-identical (`0 requantised groups`): pure copy | a preflight that checks the source is already W4A8 and skips conversion |
| 25 | copying 8 rank slices (518 GB) into the snapshot dir | the loader only needs **byte ranges**, `rank_slice` already computes them | a manifest reader; never materialise a slice |
| 45 | my own environment churn | missing `uv`, wrong python (3.11 vs 3.12), missing OpenMPI/mpi4py/httpx/graphviz, `core.so` not copied into the package, z3 4.15 vs the 4.16 the core links, `TMPDIR=/data` killing nvcc | one node-setup script, executed once, with a preflight that fails before the build |
| — | OOM killing the container | my shim read a 101 GB shard whole | bound every read; refuse a whole-file read of a weights shard |

Earlier, on smaller nodes, the same class of problem appeared three more times:
- the build gate byte-searched the Cython extension for `v41_linear_packed_hopper_impl`, a name that only exists in
  **emitted** CUDA; it failed every build while `check-mirage-packed.py` proved the codegen was correct (fixed: the gate
  now runs that check);
- `TMPDIR=/data/tmp` on a node with no `/data` made nvcc fail with `Could not open output file`, which looks like a
  toolchain bug for hours;
- a worker reverted a legitimate `pytest.skip("needs a device: …")` guard, turning 4 environment-only failures into red.

## 4. Working practices that already failed

- **Branches multiplied**: 20+ worker branches, each rebased privately, conflicting on the same two files
  (`single_card.py`, `bench-w4a8.sh`). Merging cost more than the code.
- **Silent no-op merges**: `git rev-list main..spec` returns 0 when the branch is gone, so a merge loop reported success
  and merged nothing. The spec executor sat unmerged for hours.
- **Merging into a moving main**: the audit refactors landed while three worker branches were mid-flight; every merge
  after that conflicted.
- **No credit guard**: the 8-card node ran until the balance hit zero and the container exited mid-run.

## 5. What I want from you

A **launch-readiness plan** in `docs/reports/launch-readiness.md`, written so that the next boot cannot repeat any row of
the table above. Concretely:

1. **One-command path per stage**, with the exact order of operations and the exact files it touches:
   `single` (1×H200, fixture), `single-real` (1×H200, real rank shard), `eight` (8×H200, release), `dspark`.
   Say what each stage must prove and what it must NOT do.
2. **A preflight that runs before money is spent**, in two parts: one that runs on the desktop (repo state, tests, the
   verdict lines we expect to see) and one that runs on the node before the build (python version, tool presence, disk,
   TMPDIR, z3 ABI, MPI, mpi4py). Each row prints `OK` or `FAIL <reason>`; one FAIL stops the boot.
3. **A cost envelope per stage**: dollars, wall clock, and the exact moment to abort. Include the guard that refuses to
   start when the balance is below the envelope.
4. **An evidence contract**: what the logs must contain for a stranger to re-derive each number, and the one line that
   turns a stage green.
5. **A merge discipline** that makes the branch churn impossible: one owner per file region, rebase-before-push, a merge
   loop that treats "0 ahead because the branch is missing" as an error, and a rule that main is frozen while a
   measurement runs.
6. **A "never again" list**: one line per incident in §3 and §4, its guard, and where that guard lives (file, test, or
   script).
7. **What to do first tomorrow**, in order, with the number that tells us each step worked.

Write it for a tired operator at 3 a.m.: numbered steps, exact commands, no adjectives. If you think an item in §2 is
wrong, say so with the evidence — you have read the same repository.

## 6. Rules for you

- Work in this worktree on branch `o55-launch`. Commit the plan and any script or test you add.
- CPU only: the account has no GPU credit. Do not call `vastai`, do not rent.
- `export TMPDIR=/data/tmp` on the desktop (it has /data; nodes do not).
- `python -m pytest tests -q` is green today at **479 passed / 103 skipped**. Do not regress it.
- Nothing in the plan may depend on a step we have not actually executed, unless it is marked `UNTESTED` with the reason.
