# Launch readiness: V4.1-Flash on MPK, W4A8 — the plan that makes the 2026-10-27 node loss impossible to repeat

Written 2026-10-27 on branch `o55-launch`, CPU only, no rental call. Brief: `docs/brief-o55-launch.md`.
Every command below was executed unless it is marked **UNTESTED** with the reason. "Executed on the node" means it ran
on the 8×H200 of 2026-10-27 (`docs/reports/eight-card-node-recipe.md`); "executed here" means it ran on the desktop
for this report.

## 0. Status in one screen

| Stage | Device | Envelope | State today |
|---|---|---:|---|
| `single` | 1×H200, fixture | 130 min, **$7.58** (start at ≥ $9.47) | PASSed once, but **no log of that pass is in the repo**; rerun needed for evidence |
| `single-real` | 1×H200, rank-0 shard | 85 min, $4.95 (start at ≥ $6.19) | `single_card load-only` exists; CPU dry run PASS on the real headers; device path UNTESTED |
| `four` | 4×H200, release (4,4,4) | 130 min, **$51.85** (start at ≥ $64.81) | CPU proof PASS (`--cpu-fixture --world 4`); device run UNTESTED; bootstrap/preflight support `four` (PRs #62/#63; `scripts/node-bootstrap.sh:24`, `scripts/preflight-node.sh:23`) |
| `eight` | 8×H200, release | 130 min, **$106.06** (start at ≥ $132.57) | never produced a device number; every guard below is in place |
| `dspark` | inside `eight` | — | **BLOCKED**: `--device` refuses; SM90 lacks the speculative tasks and the DSpark heads (§3). CPU executor, plan and contract only |

The account holds $0. `python -m scripts.launch_guard credit eight` refuses (executed here: `CREDIT-GUARD eight: REFUSED`).

## 1. What I found wrong in §2 of the brief, with evidence

1. **The 105.09 tok/s single-card pass has no log in the repository.** The only source is prose,
   `docs/reports/parallel-strategy.md:3`. No `report.jsonl` or `console.txt` of that run is committed. The only committed
   H200 run is the FAIL (`docs/reports/artifacts/h200-w4a8-20261026T140140Z/`). A stranger cannot re-derive 105.09,
   9.515 ms, 19,335.6 ms or 62.83 GB today. `python -m scripts.launch_guard evidence single <that FAIL dir>` prints
   `NOT GREEN` (verdict, commit, determinism and re-derive all FAIL; tested by `test_the_first_h200_run_is_not_evidence`).
2. **"The reset costs about 8 %" is not supported.**
   - The reset clears 2,831,872 B once per request, before the launch (`docs/reports/w4a8-request-determinism.md`).
   - Decode tok/s and ITL are measured between in-request steps, which come after that clear. ITL rose by
     0.711 ms per token (8.804 → 9.515 ms) and TTFT by 1,357 ms (17,978 → 19,336 ms). Clearing 2.8 MB once cannot add
     0.7 ms to each of 255 later steps.
   - The FAIL run recorded `"commit": null`, so the two runs cannot even be shown to differ only by the reset.
   - The drop is 7.5 % in tok/s (113.59 → 105.09) and 8.1 % in ITL.
   - The cause of the slowdown is unknown. It needs both runs at known commits on the same node.
3. **Collectives: 81 = 40 + 40 + 1, not "41 + 40 + argmax".** `docs/reports/collectives-audit.md:31-36` lists them:
   40 allreduces after o_proj, 40 after moe_combine and 1 argmax_allreduce.
4. **Ops per rank are 984, not 901.** 901 is the unsharded plan. Each rank has 901 + 81 allreduces + 2 slot ops = 984
   (`collectives-audit.md:42`).
5. **Rank shard bytes**: the brief is right and the recipe is wrong.
   - Brief: 6 × 64,776,101,632 B + 2 × 64,776,101,896 B. Recomputed here with `rank_slice` over
     `tests/server/models/checkpoints/deepseek_v4_1/tensors.tsv`: ranks 3 and 7 hold …896; the total is 518,208,813,584 B.
   - `eight-card-node-recipe.md` said "rank 0..6 …632; rank 7 …896". Corrected in this commit.
6. **Alpha is NCCL, not Mirage.**
   - 34.68 µs is 500 back-to-back NCCL allreduces (`docs/reports/alpha-measured-8xh200.md`).
   - MPK's own path, the NVSHMEM `allreduce_layer`, is unmeasured. So 2.80908 ms/token is an estimate, and the bench
     labels it "NCCL alpha estimate".
   - 1.92 µs was the break-even threshold of `8card-design.md` §3, not a measured assumption.
7. **Engram is not in the eight-card run.**
   - "82.09 GiB resident, headroom 29.52 GiB" is a plan figure.
   - The adapter refuses Engram: it needs the unimplemented `engram_nvshmem_get`. `bench_eight_w4a8.py` raises on
     `engram_refusal` unless `W4A8_DROP_ENGRAM=1`.
   - The eight-card verdict is therefore for the Engram-free model. The verdict line prints the dropped layers.
8. **Units: 476 GB is GiB.** The checkpoint is 510,286,023,000 B = 475.24 GiB.
9. **The convert result was known before the node.**
   - The header-only dry run had already printed `96085 tensors, 88 groups, 510286023000 bytes, 0 requantised`
     (`docs/checklist-w4a8-mpk.md` G1; manifest `docs/reports/artifacts/v41-w4a8-dry-run-manifest.json`).
   - The 65 minutes spent converting were avoidable from the desktop.
   - The pinned `release_index()` gives 95,819 tensors, 70 groups and 509,315,486,040 B because `tensors.tsv` omits the
     vision tower. The header manifest is the authoritative count.

All other §2 numbers recompute: 81 × 34.68 = 2.80908 ms; 170 × 34.68 = 5.8956 ms; 366.22 / 8 = 45.78 GiB;
36.32 + 45.78 = 82.10 GiB; 9,410 s × $48.95/h = $127.95; 256 / (19.3356 s + 255 × 9.515 ms) = 11.76 tok/s e2e.

## 2. Bugs that were live at HEAD 4f6ecce, fixed in this branch

| Bug | Effect | Fix |
|---|---|---|
| `scripts/build-mirage-native.sh:254` used `$ROOT` and `$Z3LIB`, which are never set; with `set -u` it exited before the install step | the "red on arrival" of `docs/archive/MORNING.md`; the reason core.so had to be copied by hand on the node | the check now runs after install, from `$REPO`, with the node's `$PY` (the build venv has no torch) |
| core.so needs `libz3.so.4.16`, its runpath is `$ORIGIN/lib`, and nothing put libz3 there | a node venv with z3 4.15 could not import the core (the node had to set `LD_LIBRARY_PATH=$Z3LIB`) | the build installs `libz3.so.4.16` into `_native/lib`, beside `libcudart.so.12` |
| `scripts/node-preflight.sh` row 7 still byte-searched core.so for the packed names | the same false FAIL the build gate had, on every real build | it now runs `check-mirage-packed.py` only |
| `scripts/node-env.sh` defaulted `TMPDIR=/data/tmp`; `scripts/bench-w4a8.sh` forced it | on a node with no /data, nvcc fails with `Could not open output file` | default is /data/tmp only if /data exists, else /workspace/tmp, else /tmp |
| `scripts/bench_eight_w4a8.py` copied every rank's bytes out of a local snapshot | 25 min and 518 GB on the node | with `W4A8_LOCAL_DIR`, rank dirs hold symlinks to the snapshot shards: `LINK rank r: … 0 B copied` |
| `--model` inside `W4A8_LOCAL_DIR` was accepted | the snapshot doubled (476 → 968 GB) | refused by name |
| `scripts/bench-eight-w4a8.sh` had no wall-clock cap | a hung rank burns the node until the balance runs out | `timeout` with `LAUNCH_CAP_MIN` (default 90); TERM reaches mpirun, and the verdict is `BENCH-eight-W4A8: FAIL InterruptedError: signal 15` |
| reports carried only the reduced metrics | ITL p50/p95, TTFT and tok/s could not be recomputed from a log | `report.jsonl` now carries `timelines_s` (every step observation per rep), and the evidence check recomputes the five numbers from it |

The link mode is byte-equivalent to the copy for what the loader reads. `test_local_snapshot_is_linked_not_copied_and_serves_the_same_rank_bytes`
compares `rank_tensor` over `load_checkpoint` of the HTTP-sparse rank dir and the linked dir. **UNTESTED on a device**:
the load time. Each rank mmaps the full shards, so a column cut reads its whole tensor from page cache, which the
eight ranks share.

## 3. One command per stage

Common names: `SRC=/workspace/superinfer` and `REL=/workspace/DeepSeek-V4.1-Flash`. The directory name must contain
`DeepSeek-V4.1-Flash`: `node-preflight.sh` checks `48 510286023000` only for such a name.

### Stage `single` — 1×H200, the 8-layer fixture

**Proves:** the node setup runs end to end, unattended, on a $3.50/h node, before $48.95/h is risked. It also gives a
committed, re-derivable copy of the 105.09 tok/s result.

**Must NOT:** download the release, convert, or run the eight layout.

Desktop:
1. `export TMPDIR=/data/tmp; LAUNCH_BALANCE_USD=<balance> scripts/preflight-desktop.sh single`
   → `PREFLIGHT-DESKTOP single: PASS`
2. `scripts/package-source.sh $TMPDIR/superinfer-source.tar.gz` → `packaged commit <40 hex>`
3. Rent 1×H200, then `python -m scripts.launch_guard deadline single`. Write the abort times on paper.

Node:

4. Unpack the source:

   ```
   mkdir -p $SRC && tar -xzf superinfer-source.tar.gz -C $SRC && cd $SRC
   ```

5. Set up the environment and build:

   ```
   export TMPDIR=/workspace/tmp CUDA_HOME=/usr/local/cuda MIRAGE_SRC=/workspace/mirage MODEL_DIR=/workspace
   bash scripts/node-bootstrap.sh --stage single
   ```

   Expect `PREFLIGHT-NODE single: PASS`, then the build, then `NODE-PREFLIGHT: PASS`. **UNTESTED as one script on a
   node**: each command in it ran by hand on the 8×H200 node, and the script as a whole has not run on a node.
6. `W4A8_CAP_MIN=90 bash scripts/bench-w4a8.sh --layout single` → last line `BENCH-W4A8: PASS …`.
   **UNTESTED**: whether this is the command that produced 105.09. No log of that run exists. `smoke-w4a8.sh` runs the
   same protocol.
7. Check the evidence:

   ```
   .venv/bin/python -m scripts.launch_guard evidence single "$(ls -d lab/runs/bench-w4a8-* | tail -1)"
   ```

   Expect `LAUNCH-EVIDENCE single: GREEN …`.
8. Copy the run directory to the desktop (`scp -r`), run `bash scripts/node-clean-check.sh`, then destroy the instance.

Files touched:
- `.venv`
- `~/.cache/superinfer/mirage-native` (the build)
- `superinfer/mpk/adapters/mirage/runtime/_native` and `deps`
- `~/.cache/superinfer/w4a8-fixture` (57.7 GiB)
- `lab/runs/bench-w4a8-*`

### Stage `single-real` — 1×H200, rank 0 of the (8,8,8) cut

**Would prove:** one rank of the (8,8,8) cut loads and fits on one card, with measured HBM.

**Must NOT:** launch MPI, NVSHMEM or a kernel; convert; fetch more than rank 0.

The entry point is `single_card load-only` (no MPI, one rank). On the desktop, CPU only:

```
export TMPDIR=/data/tmp
python -m superinfer.mpk.adapters.mirage.single_card load-only --model CACHE/REV --rank 0 --dry-run
```

It reads every tensor of the rank through `read_tensor`, checks each against its slice and the total against
`tp_shard.rank_bytes` over the shard headers, and predicts HBM from the plan. Executed on the 48 real headers with
sparse, zero-filled shards (476 GB apparent, 11 MB on disk; payload values are not checked):
`LOAD-ONLY: DRY-RUN PASS rank 0: 12,778 tensors, 64,776,101,632 B read in 116.9 s, predicted HBM 36.32 GiB
(38,994,460,928 B) of 0.85 x 141 GB`. The prediction equals `release_cut(8)` rank 0. The other ~25.8 GB read is
not mapped onto the card (24.6 GB of it is the host-resident Engram embedding).

Node:
1. `HF_ENDPOINT=https://hf-mirror.com bash scripts/bench-eight-w4a8.sh --fetch-only --copy --rank 0 --model /workspace/rank-cache`
   → `FETCH rank 0 after: 64776101632/64776101632 B`. A one-card node has no snapshot, so `--copy` (65 GB over
   HTTP); with `W4A8_LOCAL_DIR` the default manifest mode reads the snapshot in place instead.
   **UNTESTED at full size**.
2. `python -m superinfer.mpk.adapters.mirage.single_card load-only --model /workspace/rank-cache/<REV> --rank 0`
   → `LOAD-ONLY: PASS rank 0: 12,778 tensors, 64,776,101,632 B read in <s> s, 38,958,947,328 B stored weights on
   NVIDIA H200, measured HBM <x> GiB (torch peak <y> GiB), predicted HBM 36.32 GiB …`.
   A `--copy` directory loads only if `completed.jsonl` covers every held byte (else `LOAD-ONLY: FAIL … was never
   fetched`). Without a CUDA device it prints `LOAD-ONLY: REFUSED no CUDA device (…)`, exit 0, nothing loaded.

**UNTESTED on a device.** The device path holds the mapped tensors on card 0 as stored bytes; Mirage's fused
buffers and FP8 row-scale expansion (35.5 MB of the prediction) are not built, since that needs all eight PEs. It
proves the rank's weights fit and read correctly from the cache, not that the rank's kernel runs.

Run step 2 as `… | tee $RUN/console.txt`, then `python -m scripts.launch_guard evidence single-real $RUN`
→ `LAUNCH-EVIDENCE single-real: GREEN rank 0: …`, only when the last line is a device `LOAD-ONLY: PASS rank 0:`
naming an H200 and measured HBM (a DRY-RUN or REFUSED line is NOT GREEN).
`launch_guard credit single-real` refuses only on balance now: need $6.19 = 1.25 x $4.95 (85 min).

The rank-0 compile of the Engram-free plan that `eight` runs, offline on the desktop, never launched:

```
python -m superinfer.mpk.adapters.mirage.wire --register-only tests/server/models/checkpoints/deepseek_v4_1/config.json --packed --world 8 --rank 0 --drop-engram --compile-to $TMPDIR/rank0
```

**Executed here, and it passes** (2026-10-27): `REGISTER-ONLY PASS: 984 of 984 ops registered` (81
nvshmem_tile_allreduce), then `COMPILE-ONLY PASS: the 984-op plan, sm_90`. The .so is 21,420,504 B, built in 59–83 s.
`--drop-engram` is the `W4A8_DROP_ENGRAM=1` scope `eight` runs; without it the decoder is still refused
(`Engram refused: …`). Two fixes were needed first, and both would also have stopped `eight` on the node after the
fetch:
- 63af900 never includes `tasks/hopper/allreduce.cuh` for SM90, so every world > 1 sm_90a build failed in nvcc with
  `namespace "kernel" has no member "nvshmem_tile_allreduce"`. The hopper task header now includes it.
- The build needs nvshmem.h, libnvshmem_device.a, libnvshmem_host.so, mpi.h, libmpi.so and mpic++, at paths nothing
  installed. `compile_paths.py` resolves them, `node-bootstrap.sh --stage eight` installs the nvidia-nvshmem-cu12
  wheel, and `preflight-node.sh eight` has a `compile-paths` row. On the desktop they came from the wheel and PyPI
  `openmpi` 5.0.11 under /data/tmp (`OMPI_CXX=g++-14`). **UNTESTED on a node**: Ubuntu's Open MPI paths, as
  `mpicc --showme` reports them.

At the bench's length (`--prompt` of 2048 ids, `--tokens 256`, so MPK_MAX_SEQ_LENGTH=2304) rank 0 also compiles:
world 8 `COMPILE-ONLY PASS: the 984-op plan, sm_90`, 21,416,408 B in 70 s; world 4 the same line, 21,604,824 B in
72 s (experts (0, 96), vocab (0, 32320), 81 allreduces).

### Stage `four` — 4×H200, the release on the (4, 4, 4) cut

**Proves:** the release runs on a real multi-card MPI launch at a quarter of the eight-card rate: ITL p50/p95, TTFT,
tok/s, determinism, identical first ids on all 4 ranks, and peak HBM per card. Scope: Engram dropped. No collective
time: no 4-rank allreduce has been measured, so `collective_ms` is null and the verdict says `n/a`.

**Must NOT:** convert; copy slices; run Engram; run without the cap; start below $64.81 (`launch_guard credit four`).

Per rank at (4, 4, 4): 127,148,460,096 B stored (ranks 1 and 3: +264 B), 70.82 GiB mapped onto the card against
the 111.62 GiB budget, 81 collectives per token (`bench-eight-w4a8.sh --dry-run --world 4`). The Engram tables
(366.22 GiB, 91.56 GiB per rank) do not fit beside the weights and stay out of this stage.

Desktop:
1. `LAUNCH_BALANCE_USD=<balance> scripts/preflight-desktop.sh four` → `PREFLIGHT-DESKTOP four: PASS`. Its rehearsal
   row is `bench-eight-w4a8.sh --dry-run --world 4` → `BENCH-eight-W4A8: PASS dry-run …`, with
   `COMMAND bench --layout four …`.
2. The CPU proof of the four-rank path, on a small fixture:

   ```
   W4A8_LOCAL_DIR=<write_synthetic dir> python -m scripts.bench_eight_w4a8 --cpu-fixture --world 4 --model $TMPDIR/cf4
   ```

   → `BENCH-eight-W4A8: PASS dry-run planning only (4, 4, 4), 4 CPU ranks, ids [15, 46]; …` (the world-8 run of the
   same fixture gives the same ids).
3. `scripts/package-source.sh $TMPDIR/superinfer-source.tar.gz`; rent offer 45686955 (4×H200, $23.93/h, 8.6 TB disk)
   or its equal, then `python -m scripts.launch_guard deadline four`.

Node: as `eight` steps 4–7 (download, unpack, bootstrap, `node-preflight.sh $REL`), then

```
W4A8_DROP_ENGRAM=1 W4A8_LOCAL_DIR=$REL LAUNCH_CAP_MIN=90 bash scripts/bench-eight-w4a8.sh --world 4 --model /workspace/rank-cache
```

Expect `OK plan: world=4 weights=w4a8 collectives/token=[81, 81, 81, 81]`, `ALPHA n/a`, the hardware rows for 4
cards, and the last line `BENCH-eight-W4A8: PASS … collective share of ITL n/a (no 4-rank alpha measured) …`.
Then `python -m scripts.launch_guard evidence four <run dir>` → `LAUNCH-EVIDENCE four: GREEN …` (4 rank_metrics,
rank-0..3.stdout, topology).

Abort points (`launch_guard envelope four`, 130 min, $51.85): T+30 `NODE-PREFLIGHT: PASS` and the snapshot complete;
T+120 a `BENCH-eight-W4A8` verdict line; T+130 instance destroyed.

**Node scripts support `four`** (main `075fee6`): use `node-bootstrap.sh --stage four` and
`preflight-node.sh four`, not `--stage eight`. PR #62 (`ca01373`, found with
`git log -S'four)' --oneline -- scripts/preflight-node.sh`) adds `four) CARDS=4 DISK_GB=540`
at `scripts/preflight-node.sh:23`; line 30 selects the MPI, compile-paths, snapshot and fabric checks.
PR #63 (`aca3d72`) adds bootstrap acceptance at `scripts/node-bootstrap.sh:24` and the multi-rank branch at
lines 34–36: install OpenMPI when running as root and `mpirun` is absent. Lines 51–55 install `mpi4py` and
`nvidia-nvshmem-cu12==3.8.0` and create the `libnvshmem_host.so` link; lines 59/63 run the `four` preflights
before and after the native build. These source checks establish stage support, not a device-run result.

**UNTESTED on a device:** the `mpirun -n 4` launch, `bench-rank --world 4`, NVSHMEM with 4 PEs, the 70.82 GiB per
card load, and every timing. On this desktop the device run stops at `BENCH-eight-W4A8: FAIL ValueError:
machine/plan preflight failed` (no cards), before any fetch.

### Stage `eight` — 8×H200, the release

**Proves:** the four numbers at the release cut (ITL p50/p95, TTFT, tok/s), determinism across requests, identical
first ids on all 8 ranks, and peak HBM per card. Scope: Engram dropped.

**Must NOT:**
- convert (`launch_guard convert` says 0 requantised);
- copy slices (links only);
- fetch over HTTP when the snapshot is present;
- run Engram;
- run without the cap;
- start below $132.57.

Desktop:
1. `LAUNCH_BALANCE_USD=<balance> scripts/preflight-desktop.sh eight` → `PREFLIGHT-DESKTOP eight: PASS`
2. `scripts/package-source.sh $TMPDIR/superinfer-source.tar.gz`
3. Rent 8×H200 (NV18, ≥ 600 GB disk on /workspace), then `python -m scripts.launch_guard deadline eight`.

Node:

4. Start the download first; it is network-bound:

   ```
   nohup python3 -c 'from huggingface_hub import snapshot_download as s; s("deepseek-ai/DeepSeek-V4.1-Flash", local_dir="/workspace/DeepSeek-V4.1-Flash")' > /workspace/download.log 2>&1 &
   ```

   The call ran on the node, 20 min for 476 GiB. **UNTESTED in parallel with step 6.** The repo name is the one that
   ran. The pinned one (`…-Flash-1017 @ 1bae0e10`) is enforced afterwards by `fetch(verify_release=True)`, which compares
   every header with the pinned plan.
5. Unpack the source as in `single` step 4.
6. Set up the environment and build:

   ```
   export TMPDIR=/workspace/tmp CUDA_HOME=/usr/local/cuda MIRAGE_SRC=/workspace/mirage MODEL_DIR=/workspace
   bash scripts/node-bootstrap.sh --stage eight
   ```

   Expect `PREFLIGHT-NODE eight: PASS`, which includes `OK mpi`, `OK gpus`, `OK fabric` and `OK disk`, then the build.
7. When the download log ends: `bash scripts/node-preflight.sh $REL` → `checkpoint OK (48 shards, 510286023000 bytes …)`
   and `NODE-PREFLIGHT: PASS`.
8. Run the bench:

   ```
   W4A8_DROP_ENGRAM=1 W4A8_LOCAL_DIR=$REL LAUNCH_CAP_MIN=90 bash scripts/bench-eight-w4a8.sh --model /workspace/rank-cache
   ```

   Expect `OK plan … [81]*8`, `LINK rank 0..7 … 0 B copied`, and the last line `BENCH-eight-W4A8: PASS …`.
9. Check the evidence:

   ```
   .venv/bin/python -m scripts.launch_guard evidence eight "$(ls -d lab/runs/bench-eight-w4a8-* | tail -1)"
   ```

   Expect `LAUNCH-EVIDENCE eight: GREEN …`.
10. Copy the run directory off, run `scripts/node-clean-check.sh`, then destroy the instance.

Files touched:
- `/workspace/DeepSeek-V4.1-Flash` (510.3 GB)
- `/workspace/rank-cache/<rev>/rank-{0..7}` (metadata copies and symlinks only)
- `lab/runs/bench-eight-w4a8-*` (console, report, plan.json, topology.txt, rank-*.stdout)

### Stage `dspark` — BLOCKED

**Would prove:** variable-length, confidence-scheduled verification inside the eight-card engine.

**Exists today**, all CPU; the steps.json contract is written down in `docs/reports/dspark-executor.md`:
- `scripts/execute-dspark.sh --synthetic DIR --observations steps.json` →
  `DSPARK-EXECUTOR: PASS cpu, 2 layouts, 5 policies` (23 s). Feeding the result to
  `scripts/bench-dspark.sh --observations steps.json` gives `DSPARK-BENCH: PASS … recorded CPU verification steps`.
- `scripts/execute-dspark.sh --device --dry-run --plan plan.json` → `DSPARK-PLAN: PASS device plan from release
  headers …; 8 cards: draft 77 + target 984 tasks/rank + 3 verify/commit, 7 + 81 = 88 collectives/step at every k;
  timings UNMEASURED; SM90 missing 2: …` (3 s).
- `scripts/bench-dspark.sh --dry-run --plan plan.json` → `PLAN 8 cards: 88 collectives/step = 7 draft + 81 target
  (release cut agrees), … 3.05184 ms collectives/step at measured alpha (estimate)`, then `DSPARK-BENCH: PASS` (74 s).
- `scripts/execute-dspark.sh --device …` with no card → `DSPARK-EXEC: REFUSED no CUDA device`, exit 0, nothing
  written.

**The node command**, after a green `eight`, on the same node and snapshot:

```bash
bash scripts/execute-dspark.sh --device --model /workspace/src --layout 8 --observations lab/runs/dspark/steps.json
bash scripts/bench-dspark.sh --observations lab/runs/dspark/steps.json --layout 8
```

Today, on an H200, the first line prints `DSPARK-EXEC: REFUSED no MPK task for the DSpark main_proj, markov_head,
confidence_head; no persistent-kernel graph …; nothing loaded, launched or written`. Do not rent for it.

**What an H200 DSpark run needs** (`dspark_executor.device_missing()` reads the open rows from source):

| need | where it stands | work |
|---|---|---|
| speculative task bodies on SM90 | **done** (3dfeb06): `tasks/hopper/task_header.cuh` includes `mtp_token_ops.cuh` and `target_verify_mtp.cuh`, unguarded like `tasks/blackwell/task_header.cuh:63-65`. The bodies are architecture-neutral SIMT. `source /data/tmp/si-rank0/env.sh; python -m superinfer.mpk.adapters.mirage.wire --compile-only ~/.cache/superinfer/glue6-syn4 --glue --spec 4 --target-cc 90 --num-sms 132 --tokens 8` (dbace55) emits `kernel::mtp_token_scatter_kernel`, `mtp_float_scatter_kernel`, `mtp_prepare_verify_input_kernel`, `target_verify_strict_kernel` and `mtp_accept_commit_kernel`, then `COMPILE-ONLY PASS` (.so 2,189,176 B). The same plan before 3dfeb06 fails: `error: namespace "kernel" has no member "target_verify_strict_kernel"`. The rank-0 world-8 plan still gives `COMPILE-ONLY PASS: the 984-op plan, sm_90` (21,420,504 B, unchanged) | launch-test on a card (UNTESTED) |
| `mtp_verify_strict` (strict first-mismatch verify) | `target_verify_mtp.cuh:47`; `persistent_kernel.py:3342`; compiles for sm_90a | none before a launch |
| `mtp_accept_commit` | `target_verify_mtp.cuh:258`; `persistent_kernel.py:3362`; compiles for sm_90a | none before a launch |
| `mtp_prepare_verify` (golden + drafts into the verify batch) | `mtp_token_ops.cuh:87`; `persistent_kernel.py:3197`; compiles for sm_90a | none before a launch |
| `mtp_token_scatter`, `mtp_float_scatter` (draft ids, confidences into the step log) | `mtp_token_ops.cuh:40`, `:57`; `persistent_kernel.py:3180`, `:3259`; compile for sm_90a (`--spec`) | none before a launch |
| `eagle3_*` | `eagle3_ops.cuh:105`, `:160` | not needed: DSpark drafts with its own 3 layers, not an EAGLE-3 head |
| DSpark `main_proj` + `main_norm` | release `mtp.0.main_proj.weight` is F8_E4M3 (5120 × 15360) with an E8M0 scale; the CPU executor accepts BF16 heads only | a packed FP8 linear task over the 3 concatenated target features (layers 37, 38, 39), then RMSNorm; existing hopper linear tasks may cover it |
| DSpark `markov_head` | BF16 embed and head, 129280 × 256 each | new task: an embedding row of the previous token, then a rank-256 gemv added to the draft logits |
| DSpark `confidence_head` | BF16 1 × 5376 (hidden + Markov rank) | new task: a dot product and a sigmoid per row |
| the DSpark step graph | none | the persistent-kernel graph: one draft block pass (k rows, bidirectional block attention), heads, one target pass over k + 1 rows, verify, commit, rollback of rejected KV; plus the step log the contract needs (CUDA-event duration, executed collectives, router top-k ids) |

**Block size 5 vs cap 8.** The release `text_config` has `dspark_block_size: 5`; the bench sweeps k = 1, 2, 4, 8 and
cap 8. The release wins: the draft was trained to fill 5 rows, so rows 6..8 are positions it never learned. Strict
verification keeps the output exact, but the k = 8 and cap 8 acceptance numbers would measure untrained rows.
Before a device run, cap the sweep at `dspark_block_size` (k = 1, 2, 4 and cap 5). That changes `FIXED_K`,
`VARIABLE_CAP` and the report's `spec_fixed` list, so it is a decision for the owner, not made here. The CPU fixture
sets its block to 8 and so does not show the problem.

**UNTESTED:** the `--device` branch with a card (this desktop has no CUDA torch); every row of the table above; any
device timing, acceptance or collective count. The 88 collectives/step is a plan count (rows of one pass share a
collective), not a measurement.

## 4. Preflight

### 4a. Desktop: `scripts/preflight-desktop.sh STAGE`

Every row runs, and each prints `OK` or `FAIL`. The last line is `PREFLIGHT-DESKTOP <stage>: PASS|FAIL`. Any FAIL
means: do not rent.

| Row | Check |
|---|---|
| tree | `git status --porcelain` is empty |
| pushed | HEAD is on a remote branch |
| freeze | main has no `FREEZE` file |
| tests | `bash scripts/gate.sh` (the black-box gate) ends `GATE: PASS at <sha> ...` (`PREFLIGHT_GATE` overrides it in tests) |
| convert | `launch_guard convert` on the header manifest: 0 requantised |
| rehearsal | the stage's CPU dry run prints its verdict: `SMOKE-W4A8: DRY-RUN PASS` (9.7 s), `BENCH-eight-W4A8: PASS dry-run` (4.6 s) or `DSPARK-BENCH: PASS` (22.9 s); all executed here |
| credit | `launch_guard credit STAGE` passes: the stage is not blocked, and balance ≥ 1.25 × envelope |

### 4b. Node, before the build: `scripts/preflight-node.sh STAGE`

`node-bootstrap.sh` runs it after the pip installs and before `build-mirage-native.sh`, and stops on FAIL.

| Row | Check | Incident it closes |
|---|---|---|
| python | `$PY` is 3.12 | python 3.11 only |
| tools | uv, git, make, curl, nvidia-smi; cmake ≥ 3.24; g++ ≤ 14; nvcc 12.x at `CUDA_HOME` | missing uv |
| tmpdir | `TMPDIR` is writable with ≥ 20 GB free | `/data/tmp` killing nvcc |
| disk | `MODEL_DIR` has the stage's space free: 80 GB for single, 540 GB for eight | — |
| python-deps | torch with CUDA 12, z3 4.16.x, cuda.bindings, graphviz, safetensors, numpy, httpx | z3 4.15; missing httpx/graphviz |
| mpi (eight) | `mpirun` and mpi4py both report Open MPI | missing OpenMPI/mpi4py |
| gpus | count = stage cards, compute cap 9.0, ≥ 133,514 MiB each | — |
| fabric (eight) | `nvidia-smi topo -m` shows NV# on all 56 links | — |
| source | SOURCE_REVISION or git HEAD is 40 hex | the report's `commit: null` |

Executed here against the desktop: it printed FAIL for tools (CUDA 13.4), disk, python-deps (CPU torch), mpi, gpus
(1 × sm_89) and fabric, and OK for python, tmpdir and source. With `TMPDIR=/nodata/tmp` it printed
`FAIL tmpdir: … not writable (no /nodata?)`. The node-shaped PASS rows are tested with stub tools
(`tests/mpk/test_launch.py`).

The existing post-build `scripts/node-preflight.sh` (native artefacts, native import, packed codegen, checkpoint,
dtypes) runs last.

## 5. Cost envelope and abort moments

Source: `scripts/launch_guard.py` `STAGES`. Print it with `python -m scripts.launch_guard envelope STAGE`.

| Stage | Rate | Phases (cap, min) | Total | Refuse below |
|---|---|---|---:|---:|
| single | $3.4967/h (cost-ledger 1a) | setup 30, bench 90 (`W4A8_CAP_MIN`), teardown 10 | 130 min, $7.58 | $9.47 |
| eight | $48.95/h (recipe) | setup ∥ download 30, bench 90 (`LAUNCH_CAP_MIN`), teardown 10 | 130 min, $106.06 | $132.57 |

Abort moments (T = boot). At each one, if the condition does not hold, destroy the instance; do not debug on the clock.

| Stage | T+ | Condition that must hold |
|---|---:|---|
| single | 30 | `NODE-PREFLIGHT: PASS` |
| single | 80 | `[MPK INIT] Total tasks: 17998` in console.txt. The 100 warmups alone took 2,022 s in the FAIL run, so a later start cannot finish inside the cap |
| single | 120 | a verdict line |
| single | 130 | instance destroyed |
| eight | 30 | `NODE-PREFLIGHT: PASS` and the snapshot complete |
| eight | 35 | `OK plan … [81]*8` and `LINK rank 0..7` |
| eight | 75 | `[MPK INIT]` in all eight `rank-*.stdout` |
| eight | 120 | a verdict line |
| eight | 130 | hard stop |

The guard that refuses to start is `python -m scripts.launch_guard credit STAGE [--balance USD]`, and it is row 7 of
the desktop preflight. It reads `--balance`, then `LAUNCH_BALANCE_USD`, then `vastai show user --raw`. **UNTESTED**:
the vastai read. It was not called, by rule; pass the balance by hand.

**UNTESTED**: automatic destruction at the hard stop. It needs a desktop loop such as
`sleep $((130*60)); vastai destroy instance <id>`, which was not run without credit. Until it is run, the operator
destroys the instance by hand at the printed time.

## 6. Evidence contract

A stage is green only when this command prints `LAUNCH-EVIDENCE <stage>: GREEN …`:

```
python -m scripts.launch_guard evidence STAGE RUNDIR
```

It checks:
- **verdict**: the last line of console.txt is `<TAG>: PASS …`, not a dry run.
- **commit**: 40 hex digits.
- **protocol**: equals `single_card.PROTOCOL` (batch 1, prompt 2048, out 256, greedy, 100 warmup, 3 reps).
- **device**: `measured_on: device` and an H200.
- **engine**: runtime mirage, weights w4a8, world 1 or 8.
- **determinism**: `deterministic: true` and out_lengths [256, 256, 256].
- **memory**: `peak_hbm_bytes` is an integer.
- **re-derive**: `ttft_ms`, `itl_p50_ms`, `itl_p95_ms`, `decode_tok_s` and `e2e_tok_s` recomputed from `timelines_s`
  with `single_card.stats` and `report_metrics` equal the reported values exactly.
- **eight only**: 81 collectives per token, 8 `rank_metrics`, 8 launched `rank-*.stdout` files, and a measured
  `topology.txt`.

The green line carries what a stranger needs: `commit=<sha> decode=<x> tok/s itl_p50=<x> ms ttft=<x> ms peak_hbm=<B>
deterministic=true`. The run directory (console.txt, report.jsonl, plus plan.json, topology.txt and rank-*.stdout for
eight) is committed under `docs/reports/artifacts/` the same day.

## 7. Merge discipline

1. **One owner per file region**: `docs/owners.tsv` on main. Owners are roles: `bench` holds `single_card.py` and
   `bench-w4a8.sh`, the two files that conflicted 20 times. kailun assigns a person per role.
2. **Merge only with** `scripts/merge-branch.sh BRANCH OWNER`. It fast-forwards only and checks:
   - **missing branch** → `MERGE FAIL … no local branch`, exit 1. A missing branch is never "0 ahead".
   - **0 ahead** → `MERGE NOOP`, exit 3. A loop counts only exit 0 as merged.
   - **not rebased on main** → `MERGE FAIL … not rebased`. That is the rebase-before-push rule:
     `git rebase main BRANCH`, rerun the tests, push.
   - **a path of another owner** → `MERGE FAIL … changes paths it does not own: <path> (<owner>)`.
3. **Freeze during a measurement.** Before renting, commit `FREEZE` on main:

   ```
   echo "<stage> <UTC> source <sha>" > FREEZE && git add FREEZE && git commit -m "FREEZE: <stage>"
   ```

   - `merge-branch.sh` refuses every merge while it exists.
   - `preflight-desktop.sh` refuses if someone else's FREEZE is present.
   - To thaw: `git rm FREEZE && git commit -m "MEASURED: <green line>"`, after the artifacts are committed.
4. All behaviours above are tested in a scratch repository (`tests/mpk/test_launch.py`, 5 portable tests).
5. This branch is the exception that sets up the rule: `o55-launch` touches the bench, eight and node regions, so it
   merges by kailun's hand, once.

## 8. Never again

| Incident | Guard | Where it lives |
|---|---|---|
| 65 min `convert-w4a8.py` producing a byte copy | `launch_guard convert` → "0 requantised: do not run convert-w4a8.py"; no stage command calls convert | `scripts/launch_guard.py`; desktop row 5; `test_convert_is_skipped_on_the_release_and_demanded_for_a_bf16_checkpoint` |
| 25 min copying 518 GB of rank slices | `W4A8_LOCAL_DIR` links the shards, 0 B copied | `scripts/bench_eight_w4a8.py` `fetch`; `test_local_snapshot_is_linked_not_copied_and_serves_the_same_rank_bytes` |
| snapshot doubled 476 → 968 GB | `--model` inside `W4A8_LOCAL_DIR` refused; `RANK_CACHE` inside it refused before the build | `refuse_cache_inside_snapshot`; `preflight-node.sh` row snapshot; `test_rank_cache_inside_the_snapshot_is_refused`, `test_mode_rank_cache_inside_the_snapshot` |
| 45 min environment churn | `node-bootstrap.sh --stage S` installs uv/OpenMPI/mpi4py/httpx/cmake, then `preflight-node.sh` stops before the build | `scripts/node-bootstrap.sh`, `scripts/preflight-node.sh`; `test_node_preflight_*` |
| core.so not copied into the package | build no longer dies before install (`$ROOT`/`$Z3LIB`); `preflight-node.sh --built` row core after the build | `scripts/build-mirage-native.sh`, `scripts/node-bootstrap.sh`; `test_mode_core_so_absent_from_the_package` |
| z3 4.15 vs 4.16 | libz3.so.4.16 shipped in `_native/lib`; preflight row python-deps requires 4.16; `--built` row core matches python z3 to the libz3 core.so names | build script; `preflight-node.sh` rows 5 and 9; `test_mode_z3_415_against_a_core_that_links_416` |
| `TMPDIR=/data/tmp` killing nvcc | node default follows the disk that exists; tmpdir row write-tests it; no script exports `TMPDIR=/data` unconditionally | `scripts/node-env.sh`, `scripts/bench-*.sh`, `preflight-node.sh` rows tmpdir and tmpdir-pins; `test_node_preflight_names_each_environment_failure[…tmpdir]`, `test_mode_tmpdir_pinned_by_a_stage_script` |
| OOM: 101 GB shard read whole | an unranged local read over 256 MiB is refused | `bench_eight_w4a8.request`; `test_a_whole_file_read_of_a_weights_sized_file_is_refused` |
| byte-searching core.so for emitted names | build and node-preflight both run `check-mirage-packed.py` instead | build script; `node-preflight.sh` row 7 |
| reverted `pytest.skip("needs a device")` | conftest fails any non-device skip; a guard turned red fails the gate's pytest step | `tests/mpk/conftest.py` (owner `lead`); desktop row 4 |
| 20+ branches conflicting on two files | one owner per region | `docs/owners.tsv`, `scripts/merge-branch.sh`; `test_another_owners_region_and_a_stale_base_are_refused` |
| silent no-op merge of a missing branch | missing = exit 1, 0 ahead = exit 3 | `scripts/merge-branch.sh`; `test_a_missing_branch_is_an_error_not_a_merge`, `test_zero_ahead_is_a_noop_with_its_own_exit_code` |
| merging into a moving main | `FREEZE` on main blocks merges; rebase-on-main required | `scripts/merge-branch.sh`; `test_a_frozen_main_merges_nothing` |
| node ran until the balance hit $0 | credit guard (balance ≥ 1.25 × envelope), wall-clock caps, printed deadlines | `launch_guard credit/deadline`; `LAUNCH_CAP_MIN` in `bench-eight-w4a8.sh`; `test_credit_refuses_…`, `test_the_wall_clock_cap_ends_the_run_with_a_verdict` |
| a verdict naming another layout or run | desktop rehearsal matches the last line and `[layout (1, 1, 1)]`; evidence row layout | `preflight-desktop.sh` row 6, `launch_guard evidence`; `test_mode_stale_layout_verdict_*` |
| report with `commit: null`, numbers not re-derivable | `timelines_s` in every report; evidence check recomputes the numbers | `single_card.measure`; `launch_guard evidence`; `test_evidence_is_green_only_when_the_numbers_recompute_from_the_timelines` |

## 9. First thing tomorrow, in order

| # | Step | The number that says it worked |
|---|---|---|
| 1 | Review and merge `o55-launch` into main (kailun, by hand) | main = this branch's tip |
| 2 | Add `--drop-engram` to `wire --register-only`, then compile the rank-0 eight-card plan for sm_90a on the desktop (CPU) | `COMPILE-ONLY PASS` for rank 0. This proves offline, for $0, the compile that `eight` would otherwise discover on the node |
| 3 | `scripts/preflight-desktop.sh single` | every row OK except credit (balance $0) |
| 4 | Top up — kailun's decision. Minimum $9.47 for `single`; $132.57 more for `eight` | `CREDIT-GUARD single: PASS` |
| 5 | Run stage `single` (§3) | `LAUNCH-EVIDENCE single: GREEN`, and the setup reached `PREFLIGHT-NODE single: PASS` by T+30 |
| 6 | Commit the single run directory to `docs/reports/artifacts/` | the 105.09 claim now has a log, or is replaced by the new number |
| 7 | Only if 5 went green within its envelope: commit `FREEZE`, then run stage `eight` | `LAUNCH-EVIDENCE eight: GREEN`; collectives 81; rank ITL p50 spread printed |
| 8 | Write the `--load-only` entry point (unblocks `single-real`), then the DSpark device executor | their own tests on CPU; no rental until each has a dry-run verdict line |

## 10. What was executed for this report

- **Full suite:** `python -m pytest tests -q` → **500 passed, 103 skipped, 0 failed** in 817.6 s. That is the 479
  passed of the brief plus 21 new tests; the 103 skips are unchanged.
- **Dry runs**, desktop: `SMOKE-W4A8: DRY-RUN PASS` (9.7 s), `BENCH-eight-W4A8: PASS dry-run` (4.6 s),
  `DSPARK-BENCH: PASS` (22.9 s).
- **`launch_guard`** `envelope`, `credit`, `convert` and `deadline` (outputs in §0 and §5), plus `evidence` on a smoke
  dry-run directory: re-derive row equal, NOT GREEN as it should be.
- **`preflight-node.sh eight`** on the desktop (§4b).
- **The fixed native build**, run on the desktop with a copy of the build cache:

  ```
  BUILD_ROOT=/data/tmp/o55-build MIRAGE_SRC=/data/tmp/o55-build/src CUDA_HOME=~/.cache/superinfer/cuda-12.8 HOST_CXX=g++-14 bash scripts/build-mirage-native.sh
  ```

  - It exited 0, installed `libz3.so.4.16` into `_native/lib`, and printed
    `native codegen emitted v41_linear_packed_hopper_impl v41_moe_packed_hopper_impl`.
  - `ldd` of the installed core with no `LD_LIBRARY_PATH` resolves `libz3.so.4.16` to `_native/lib`.
  - `scripts/node-preflight.sh --cpu --bootstrap` then printed `packed tasks OK` and
    `NODE-PREFLIGHT: PASS (CPU rehearsal …)`.
- **`wire --register-only … --world 8 --rank 0 --compile-to`**: refused on Engram (§3, `single-real`).
