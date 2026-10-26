# Codex rounds: the V4.1 MPK bench, then V4.1 MPK + DSpark

The goal order is kailun's:
1. the V4.1 MPK bench;
2. the V4.1 MPK + DSpark bench;
3. the plan for fusing DSpark into MPK.

o55 writes the rounds and Codex executes them, one round at a time, checking itself at the end of each.
- **Base bench (B rounds):** goal (1) and the base mode of (2). Owner: o55W4A8, accountable for every B round.
- **Spec bench (S rounds):** goal (2)'s spec mode. Owner: o55LEAD3. The S section is a scaffold until o55LEAD3
  details it.

Plan state as of 2026-10-26: main 5066503 (269 passed, 98 skipped, gate exit 0) plus w4a8 7ea0ed9, the base bench
in two layouts.

## Hard boundaries (every round, no exceptions)

1. **No rented GPU.** Rounds run on the laptop: CPU, plus the local RTX 4070 Ti SUPER (SM89) for device tests. A
   card is rented only on kailun's word, after a round's exit says the bench is rentable. Renting is never a round.
2. **No edit outside the round's whitelist.** The self-check runs `git diff --name-only <round base>..HEAD`, and
   every path must be listed in the round. A file not listed is a failed round, even if the change is right.
3. **No new dependencies.** No new pip package, system package, submodule, or downloaded toolchain. MPI and
   NVSHMEM are node libraries: a round that needs them refuses by name when they are absent, and installs nothing.
4. **Do not touch the vendored Mirage tree.** That means:
   - the external clone `MIRAGE_SRC` (`~/projects/mirage-mpk`);
   - the `vendor/` submodules;
   - every upstream-copied file under `superinfer/mpk/adapters/mirage/runtime/`.

   Superinfer's own files in that directory are the `tasks/hopper/v41_*.cuh` headers and the native patches in
   `scripts/mirage-native-patches/`. A round may add new ones of those when its whitelist names them. A new SM90
   task also needs one enum line in `runtime_header.h` and one include line in `task_header.cuh`. These are the
   only upstream-copied lines a round may touch, and only when the whitelist names the file *and* the line.
5. **Disk policy.**
   - `/tmp` is a 16 GB tmpfs. It filled up once on 2026-10-26, and root was at 93%.
   - Heavy artifacts live on `/data` (932 GB, 213 GB free). `~/.cache/superinfer` is a symlink to
     `/data/cache/superinfer`.
   - Every test, bench or build command in a round runs with `export TMPDIR=/data/tmp`.
   - Fixtures, compile outputs and probes go under `/data/cache/superinfer/` or `/data/tmp/`.
   - **A run that fills `/tmp` is a defect in the round, not an accident.** The self-check measures it (the tmp
     guard below).

### The self-check every round runs

```
export TMPDIR=/data/tmp
T0=$(df --output=used -B1M /tmp | tail -1)
<the round's proof command>                                    # its own pass condition
TMPDIR=/data/tmp bash scripts/gate.sh; echo "gate rc=$?"        # rc 0; passed >= the previous round's count
git diff --name-only <round base>..HEAD                         # subset of the whitelist
T1=$(df --output=used -B1M /tmp | tail -1); echo "tmp +$((T1 - T0)) MiB"   # at most +256 MiB
```

A round is one commit on `w4a8` for B rounds, or on `lead3` for S rounds. Its message quotes:
- the proof command's tail;
- the gate's summary line and exit code;
- the whitelist check;
- the tmp delta.

A round that ends early commits nothing. It writes its blocking line and the two options that remain into the
"Round log" at the end of this file. That edit to this file is the only one outside its whitelist that a failed
round may make.

### The environment the rounds share (built once in B0, not in a later round)

| name | value |
|---|---|
| repo venv (CPU torch, gate) | `.venv/bin/python` |
| CUDA env (SM89 device tests, native registration, nvcc) | `CUDA_HOME=$HOME/.cache/superinfer/cuda-12.8 NVCC_CCBIN=g++-14 LD_LIBRARY_PATH=$CUDA_HOME/lib PYTHONPATH=/data/cache/superinfer/mpknative-z3:$PWD:$HOME/sglang-venv/lib/python3.12/site-packages SUPERINFER_RUN_GPU=1` |
| native core | `superinfer/mpk/adapters/mirage/runtime/_native/core.*.so` (gitignored). Rebuilt only by a round that adds a native patch: `CUDA_HOME=... bash scripts/build-mirage-native.sh` |
| measured α | 34.68 µs per 10,240 B allreduce over 8 H200s (`docs/reports/alpha-measured-8xh200.md`) |

---

## Base bench: rounds B0–B8 (owner o55W4A8)

What exists (w4a8 7ea0ed9):
- **Bench and smoke.** `scripts/bench-w4a8.sh` and `scripts/smoke-w4a8.sh` share `single_card.py`. The protocol
  is batch 1, in 2048, out 256, greedy, 100 warmup, 3 reps. `--layout 1` is the G3 fixture with 0 collectives;
  `--layout 8` is the (8, 8, 8) cut of the release with 81 collectives, 2.809 ms at α. Each run prints a REPORT
  line and its last line is a verdict.
- **What blocks both layouts on main:**
  - (a) `wire.require_engram_support` refuses every plan that omits Engram (since b093d95). Both the release and
    the fixture hold Engram layers.
  - (b) hyper-connections are not in the plan (`deepseek_v4_1.py`, `_UNMODELED["hc_mult"]`), so tokens cannot be
    the model's.
  - (c) no process-per-rank launch exists for 8 cards (8card-design task 9).
- **The dry run today:** both layouts end in `BENCH-W4A8: FAIL MPK wiring: Engram refused: ...`.

The rounds remove (a), (b) and (c) in order, CPU first and SM89 second. Each round's expected FAIL line is the
next round's starting point.

### B0: baseline and environment (no repo edits)

- **Whitelist:** none in the repo. Outside it: copy `/tmp/mpknative-z3` to `/data/cache/superinfer/mpknative-z3`
  (copy, do not move), and create `/data/tmp`.
- **Proof:**
  ```
  TMPDIR=/data/tmp bash scripts/bench-w4a8.sh --dry-run --layout 1 | tail -1
  TMPDIR=/data/tmp bash scripts/bench-w4a8.sh --dry-run --layout 8 | tail -1
  <CUDA env> .venv/bin/python -m superinfer.mpk.adapters.mirage.wire --register-only <release config.json> --packed --world 8 --rank 0 --tokens 256
  ```
  Both bench lines must start `BENCH-W4A8: FAIL MPK wiring: Engram refused`. The register line must print the
  same refusal. Then the gate.
- **Ends early if:**
  - any other FAIL line;
  - the gate exit is not 0;
  - the native core does not import in the CUDA env.
- **The next round assumes:** a green gate at 7ea0ed9 or later, the CUDA env working from `/data`, and the Engram
  refusal as the one known break.

### B1: hyper-connections in the plan and on the CPU runtime

- **Whitelist:**
  - `superinfer/mpk/builders/deepseek_v4_1.py`: hc ops per sub-layer (prenorm fp32 GEMM, pre/post mixes,
    Sinkhorn, pre-apply, post-apply), the residual carried as `hc_mult` streams, and `"hc_mult"` removed from
    `_UNMODELED`;
  - `superinfer/mpk/builders/weights.py`: `_LAYER_RULES` for the `hc_*` tensors, which leave `unused_tensors`;
  - `superinfer/mpk/adapters/cpu/runtime.py`;
  - `superinfer/mpk/builders/tp_shard.py`, only if the hc weights need a cut rule (replicated by default);
  - `tests/mpk/test_v41_hc.py` (new).
- **Reference:**
  - First choice: DeepInfer's own V4.1 hc forward on CPU, if it imports without CUDA.
  - Otherwise: an fp64 transcription, in the test file, of `tile_kernels mhc/pre_split_mixes_cuda.py:56-64` and
    `mhc/sinkhorn_cuda.py:34-52`, each line cited.
- **Proof:** `TMPDIR=/data/tmp .venv/bin/python -m pytest -q tests/mpk/test_v41_hc.py tests/mpk/test_v41_builder.py tests/mpk/test_cpu_group.py`.
  - The CPU runtime's logits on a tiny synthetic with `hc_mult` 4 equal the reference (atol 1e-3 against an
    fp32 reference; ids equal) for prefill and 8 decode steps.
  - The (8, 8, 8) CPU group stays bit-identical to world 1.
  - `map_parameters` on the release index maps every `hc_*` tensor.
- **Ends early if:**
  - no reference can be built without CUDA;
  - the fixture plan's device bytes (`python -m superinfer.mpk.adapters.mirage.budget <fixture config>`) exceed
    66 GB.
- **The next round assumes:** the plan carries hc. The dry run's FAIL line is unchanged: Engram is still refused.

### B2: Engram in the plan and on the CPU runtime

- **Whitelist:** `deepseek_v4_1.py`, `weights.py`, `adapters/cpu/runtime.py`, `builders/fixture.py`,
  `tests/mpk/test_v41_engram.py` (new), and `tests/mpk/test_fixture.py`. In detail:
  - **Plan:** engram ops on the Engram layers: a host n-gram hash (`engram_metadata.py NgramHashMapping`, as
    DeepInfer runs it), a row gather from the layer's table, then `engram_gate`. `"engram_layer_ids"` is removed
    from `_UNMODELED`.
  - **Table placement:** the Engram tables are **host-resident** in both layouts. They are 188.83 GiB, and one
    card holds the 63 GB fixture.
  - **Fixture:** the fixture gains layer 1's table rows. It stays on `/data`, and the fixture byte test is
    updated to the new total.
- **Proof:** `TMPDIR=/data/tmp .venv/bin/python -m pytest -q tests/mpk/test_v41_engram.py tests/mpk/test_fixture.py`.
  - CPU logits equal the reference forward on a tiny synthetic with one Engram layer.
  - The fixture plan is still the release plan restricted to its layers, op for op.
  - Then `bench-w4a8.sh --dry-run --layout 1 | tail -1` must start
    `BENCH-W4A8: FAIL unwired op kinds:` and name the engram and hc kinds. `wire.require_engram_support` no longer
    refuses, because nothing is omitted.
- **Ends early if:** the host-table design would need device bytes above 66 GB for layout 1.
- **The next round assumes:** the plan is faithful on the CPU. Every remaining break is a missing SM90 task, named
  by kind.

### B3: SM90 SIMT tasks for hyper-connections

- **Whitelist:**
  - `superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_hc_hopper.cuh` (new);
  - `scripts/mirage-native-patches/0007-v41-hc-tasks.patch` (new);
  - `runtime/include/mirage/persistent_kernel/runtime_header.h` (the TaskType enum lines for the new tasks only);
  - `runtime/tasks/hopper/task_header.cuh` (one include line);
  - `superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py`: new `*_layer` methods. This is
    superinfer-added code in a copied file, and the whitelist names the methods;
  - `superinfer/mpk/adapters/mirage/wire.py`: registrars;
  - `tests/mpk/_hc_harness.cu` (new), `tests/mpk/test_hc_device.py` (new), `tests/mpk/test_wire.py` (patch list).
- **Proof:**
  - Rebuild the core with 0001–0007 (`bash scripts/build-mirage-native.sh`).
  - `<CUDA env> .venv/bin/python -m pytest -q tests/mpk/test_hc_device.py` on the SM89 card: each task equals
    B1's CPU op, bf16-ulp bound as in `test_packed_device.py`.
  - `wire --register-only <fixture config> --packed --tokens 256 --compile-to /data/tmp/b3`:
    `REGISTER-ONLY PASS` and `COMPILE-ONLY PASS ... sm_90`.
- **Ends early if:** a task cannot be written as SIMT within the existing task shape (that would need a new task
  class, which is a ruling, not a round).
- **The next round assumes:** hc runs on SM90 tasks. The dry-run FAIL names only engram kinds.

### B4: SM90 tasks for Engram (host-fed hash ids, zero-copy row gather, gate)

- **Whitelist:**
  - `runtime/tasks/hopper/v41_engram_hopper.cuh` (new);
  - `scripts/mirage-native-patches/0008-v41-engram-tasks.patch` (new);
  - the enum and include lines as in B3;
  - `persistent_kernel.py` (named methods);
  - `wire.py`: the registrars, and a second host-fed meta tensor for the hash ids beside `input_tokens`;
  - `superinfer/mpk/adapters/mirage/bind.py`: tables pinned through `cudaHostRegister` of an mmap (no copy), read
    by UVA;
  - `tests/mpk/_engram_harness.cu` (new), `tests/mpk/test_engram_device.py` (new),
    `tests/mpk/test_engram_refusal.py` (the refusal becomes a check that the kinds are wired).
- **Proof:**
  - `<CUDA env> pytest -q tests/mpk/test_engram_device.py` on SM89: the gathered rows equal a host gather on the
    same hashes, and the gate equals B2's CPU op.
  - `wire --register-only <fixture config> --packed --compile-to /data/tmp/b4`: PASS for both.
- **Ends early if:** pinning a table larger than host RAM would be needed on the laptop. In that case the test
  uses the 2-expert fixture's table rows only, and the round says so.
- **The next round assumes:** every op kind of the fixture plan and the release plan is wired.

### B5: layout 1 is rentable

- **Whitelist:** `tests/mpk/test_single_card.py` and `tests/mpk/test_bench_layouts.py` (the Engram stubs
  removed), `docs/reports/g6-single-card-protocol.md`, `docs/reports/g6-single-card-memory.md`, and
  `docs/checklist-w4a8-mpk.md` (Progress line).
- **Proof:**
  - `TMPDIR=/data/tmp bash scripts/smoke-w4a8.sh --dry-run | tail -1` and
    `... bench-w4a8.sh --dry-run --layout 1 | tail -1`: both `DRY-RUN PASS`, with no stub.
  - In the CUDA env the same dry run prints `REGISTER-ONLY PASS: N of N`.
  - `budget <fixture config> --budget-gb 66` exits 0.
  - The memory probe, `tests/mpk/_relaunch_memory_probe.py /data/cache/superinfer/loadprobe --load-fixture 2`,
    keeps `memory_reserved` after fusion within 64 MiB of the fused bytes, now with hc and Engram buffers.
- **Ends early if:** any of those lines fails.
- **Exit:** the round log says `LAYOUT 1 RENTABLE` with the commit. Renting is kailun's decision, not a round.
- **The next round assumes:** layout 1 needs only a card.

### B6: layout 8, one process per rank

- **Whitelist:**
  - `superinfer/mpk/adapters/mirage/rank_launch.py` (new): spawns `world` processes, one CUDA device each. It uses
    `mpirun` when present for NVSHMEM's MPI bootstrap, and refuses by name otherwise;
  - `single_card.py`: layout 8 goes through `rank_launch` and gathers the ranks' REPORTs into one;
  - `superinfer/mpk/builders/bind.py`: `MirageBinder` accepts one shard per process, and still refuses world 8 in
    one process;
  - `scripts/bench-w4a8.sh` (doc comment);
  - `tests/mpk/test_rank_launch.py` (new).
- **Proof:**
  - `TMPDIR=/data/tmp bash scripts/bench-w4a8.sh --dry-run --layout 8`. The dry run spawns 8 CPU processes. Each
    builds its shard, maps it, checks `rank_bytes`, wires it, and, in the CUDA env, registers rank r natively
    (`world_size 8 mpi_rank r: 81 nvshmem_tile_allreduce tasks`). The parent's REPORT holds 8 rank rows, and the
    last line is `DRY-RUN PASS ... 8 cards (8, 8, 8): 81 collectives/token = 2.809 ms`.
  - Without 8 SM90 cards the device path fails in one line (an existing test).
  - Without `mpirun` or NVSHMEM it says so by name.
- **Ends early if:** NVSHMEM's bootstrap cannot be chosen without a new dependency. Write it down. The two options
  are MPI from the node image, or NVSHMEM's PMI bootstrap.
- **The next round assumes:** layout 8 needs only 8 cards and the node's MPI and NVSHMEM.

### B7: the base mode of (2): one REPORT schema for base and spec

- **Whitelist:** `single_card.py`, `tests/mpk/test_bench_spec_schema.py` (new),
  `docs/reports/g6-single-card-protocol.md`, `scripts/bench-w4a8.sh` (doc comment).
- **What it does:**
  - The REPORT gains `spec_method: null` and `draft_tokens: 0`, and keeps each mode's timing fields under a
    `base` key, as `docs/reports/dspark-plan.md` §5 lays out.
  - The spec fields are present and null in base mode: `verify_len_*`, `accepted_*`, `tokens_per_step`,
    `acceptance_rate`, `acceptance_by_position`, `confidence_calibration`, `iteration_ms_by_rows`,
    `speedup_decode`, `ids_equal_base`.
  - `--mpk-spec dspark` is refused by name until S3 has landed.
- **Proof:** `TMPDIR=/data/tmp .venv/bin/python -m pytest -q tests/mpk/test_bench_spec_schema.py tests/mpk/test_bench_layouts.py`.
  - Both layouts' dry runs print the schema.
  - The top-level copies of the base fields stay, so readers of the old REPORT keep working.
- **Ends early if:** §5's field list has changed in `dspark-plan.md` since this plan. Re-read it and re-plan;
  do not guess.
- **The next round assumes:** S7 fills `spec` without changing the schema's keys.

### B8: bench rows for the record (CPU numbers only)

- **Whitelist:** `docs/reports/bench-v41-base.md` (new).
- **Proof:** the dry-run REPORT lines of both layouts, quoted, with every device-only field marked null. The rows
  a card will fill are listed by name: `peak_hbm_bytes`, `torch_peak_bytes`, `collective_share_of_itl`, and the
  device-time `ttft_ms`, `itl_p50_ms`, `itl_p95_ms`, `decode_tok_s` and `e2e_tok_s`.
- **Ends early if:** a REPORT field has no row.
- **The next round assumes:** nothing. B8 is the hand-off to the card runs.

---

## Spec bench: rounds S1–S9 (owner o55LEAD3; scaffold, to be detailed by o55LEAD3)

These come from `docs/reports/dspark-plan.md` §6.2. The boundaries above apply unchanged. o55LEAD3 replaces each
line with the full round entry: whitelist, proof, early failure, next assumption.

| round | scope | files it will need (to be confirmed) | ordering against the B rounds |
|---|---|---|---|
| S1 | engine seam: `--mpk-spec`, `MPKEngineConfig.spec`, `TokenDelta` drafted/accepted | `superinfer/engine/mpk.py`, `superinfer/server/args.py`, tests | independent of B |
| S2 | DSpark ops in the builder, mapped to `mtp.*` | `deepseek_v4_1.py`, `weights.py` | **after B2**: same files |
| S3 | CPU reference of spec mode | `adapters/cpu/runtime.py` | **after B2** |
| S4 | multi-query V4.1 tasks | `runtime/tasks/hopper/v41_*.cuh`, patch 0009+ | after B4 (patch numbering) |
| S5 | SWA ring of `WINDOW + K`; commit-only stores | `wire.py`, task headers | after B4 |
| S6 | Mirage spec path for DSpark (patch after B's) | `persistent_kernel.py`, patches | after B4 |
| S7 | spec fields filled in the bench | `single_card.py` | **after B7**: B7 fixes the schema |
| S8 | spec smoke, 1×H200 | not a round, a card run | after B5 and kailun's word |
| S9 | 8-card spec decode | not a round, a card run | after B6 and kailun's word |

The rule between the two sides: **no two rounds in flight touch the same file.** When an S round and a B round
both need a file, the B round goes first, because goal (1) comes before goal (2).

---

## Round log

| round | commit | result | blocking line, if ended early | options left |
|---|---|---|---|---|
| (pre) | 7ea0ed9 | base bench in two layouts; both dry runs FAIL on the Engram refusal, as designed | `BENCH-W4A8: FAIL MPK wiring: Engram refused: ...` | B1/B2 (model Engram and hc), or a ruling to bench an Engram-omitted plan labelled non-faithful |
