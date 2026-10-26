# Boot execution sheet — DeepSeek-V4.1-Flash on MPK (purpose: run on MPK and optimise it)

The rental has one purpose: produce MPK numbers for V4.1. DeepInfer-only steps (the old S0/M1–M7/S3 sheet) are not
part of it. The previous version of this sheet is in git history at `6ffaaf4`. The path is four steps, in this order. A
step runs only if the step before it passed. Two separate rentals are involved:

| Rental | Node | Steps | GPU-min (caps) | Disk |
|---|---|---|---|---|
| R1 smoke | 1×H200 | A on 1 card, B | ≈ 2 for B (plus A's setup wall time, see Cost) | 4 MB synthetic checkpoint |
| R2 full | 8×H200 | A on 8 cards, C, D | 192 by caps (owner's figure 195), of which 96 serving | 510.29 GB checkpoint |

`$W` is a clean checkout of the branch the lead names, `$PY=$W/.venv/bin/python` (CUDA torch), and
`$OUT=/data/boot/mpk-$(date -u +%Y%m%dT%H%MZ)`.

## Readiness (lead3, 2026-10-26 01:40)

lead3 has `mpk-wire`, `mpk-bind-2` and `mpk-logcmp-2` merged: 85 passed, 21 skipped, 0 failed; `gate.sh` exit 0.

| # | Blocker | file:line (lead3) | Blocks |
|---|---|---|---|
| 1 | ~~no PersistentKernel wiring~~: replaced by `wire.wire_plan` with a 12-entry `REGISTRARS` table; `NotImplementedError` now occurs 0 times in `bind.py` | `superinfer/mpk/adapters/mirage/wire.py:409` | resolved for 12 kernel names |
| 2 | ~~registration~~ (lead3 `1802bdc`): `--register-only` registers 901 of 901 ops natively (lead rebuilt the core with patches 0001-0003 in a clean tree, exit 0); compile-only `--glue` PASS for sm_90a. Not launched on any card | `superinfer/mpk/adapters/mirage/wire.py` `--register-only`; `scripts/mirage-native-patches/0003-*.patch` | closed offline |
| 3 | CPU: closed — the FP8/FP4 release weights load packed (`map_parameters(packed_weights=True)`), refusals by tensor name. Device: open — the Mirage adapter refuses a packed weight by name because its SM90 linear/MoE tasks read BF16 operands only | `superinfer/mpk/adapters/mirage/bind.py:36`, `:144` (`packed_refusal`) | C, D |
| 4 | CPU: closed — `--mpk-pipeline-ranks 8` runs 8 pipeline shards (CPU only); rank-0 ids equal one rank. `--mpk-ranks 8` is now the (8,8,8) TP/EP cut (`CPUGroupRuntime` on CPU; 8card-design task 10). Device: open — the Mirage binder refuses world 8 by name (one process per rank, task 9) and has no `runs_shards`; full-plan cuts also carry `kv_cache_c`/`out`/`k` caches | `superinfer/mpk/builders/bind.py:139`, `docs/launch-n-summary.md` item 3 | C, D |
| 5 | memory: packed, the largest of 8 pipeline shards is 38.27 GB of weights (lead-measured, `packed_measure --release-bytes --ranks 8`), 38.32 GB with KV and activations (v41-boot `0a781dc`) against 119.85 GB — fits only if blocker 3 is closed on the device; BF16 it is 138.88 GB and does not. Engram tables (196.62 GB, layers 1 and 14) are not in that count and land on shards 0 and 2 once blocker 6 emits them | `superinfer/mpk/builders/packed_measure.py`, `adapters/mirage/bind.py:49` | C, D |
| 6 | the plan does not compute V4.1: hyper-connections (`hc_mult` 4, the plan keeps 1 stream), Engram lookups, cross-layer KV sharing (`kv_source_layer_ids`), the candidate-block restriction and MTP are not emitted. So "first token id matches the offline path" (GOAL T7) cannot hold even with blockers 2–5 gone | `superinfer/mpk/builders/deepseek_v4_1.py:262-280` (`_UNMODELED`, `_UNMODELED_SPARSE`) | the T7 pass rule |

B runs with blocker 1 gone, and lead3 has that. C and D need blockers 2–6 gone; none of those is a GPU task.

## S0.0 — bootstrap (before A; cap 20 min wall; the GPU idles)

From a fresh clone on the CUDA 12.4 image, run:

```bash
export TMPDIR=/data/tmp
bash scripts/node-bootstrap.sh
```

This creates the repo's Python 3.12 venv if absent, installs torch and the runtime dependencies into that same
venv, clones Mirage if absent, builds the pinned source plus the repository's complete patch series, and runs
the five bootstrap rows of `node-preflight.sh --bootstrap`. The defaults shared by build and preflight are
`PY=$REPO/.venv/bin/python`, `CUDA_HOME=/usr/local/cuda-12.4`, `MIRAGE_SRC=$HOME/projects/mirage-mpk`, and
`LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib` (with any existing library path preserved). Each can be overridden
in the environment. `PY` is also the interpreter that selects the native build ABI; the build's private venv
holds only compiler dependencies, never the node's torch/runtime environment.

For a CPU rehearsal with a local CUDA 12.x toolkit, use
`CUDA_HOME=/path/to/cuda-12.x bash scripts/node-bootstrap.sh --cpu`. This installs CPU torch, omits flashinfer
with an explicit reason, imports the actual native runtime and emits both packed task calls through the native
core using meta tensors. Only the SM90 device row is skipped; this does not certify H200 execution.
Pass `MODEL_DIR` to bootstrap (or `node-preflight.sh`) for the full eight checkpoint/W4A8 checks.

Patch `0004` emits `v41_linear_packed_hopper_impl` and `v41_moe_packed_hopper_impl`; these are codegen strings in
the host core, not exported CUDA symbols. Preflight names any missing symbol, then checks actual native emission
when both strings are present. A source stamp saying "unchanged" does not certify a cached core: the build now
checks the archive and extension for those strings and records the extension's patch series and digest. A stale
archive is rebuilt and a stale extension is relinked before installation.

Every dependency the MPK path has needed so far, with the exact command for each. Run it from the repo root of the
named branch. `$PY` is the repo venv's python. The venv has no pip module, so installs go through
`uv pip install --python $PY`.

| # | Dependency | Command | Check | Why it is needed |
|---|---|---|---|---|
| 0 | node image toolchain (CR-MPKRT-2) | choose an image matching Mirage's pinned toolchain: `nvidia/cuda:12.4.1-cudnn-devel-ubuntu20.04` (`docker/Dockerfile:16` of mirage-project @ `63af900`), i.e. CUDA 12.x and gcc 12–14 | `bash scripts/build-mirage-vendor.sh --check-env` prints `ENV OK: cuda 12.x, gcc 1[2-4].x` | measured mismatches: CUDA 13.x redefines `dim3` against Mirage's `vector_types.h`; gcc 16.2.1 makes CMake abort with `target_compile_features no known features for CXX compiler GNU 16.2.1`. Both are environment, not code |
| 1 | flashinfer 0.7.2.post1 (MLA symbols; also brings tvm-ffi) | `uv pip install --python $PY flashinfer-python==0.7.2.post1` | `$PY -c "import flashinfer.mla as m; print(hasattr(m,'BatchMLAPagedAttentionWrapper'), hasattr(m,'MLAPlanMetadata'))"` prints `True True` | `deepinfer/platform.py:239` gates attention on it; the deepinfer row and `scripts/node-preflight.sh` check 1 |
| 2 | z3-solver 4.16.0.0 | `uv pip install --python $PY z3-solver==4.16.0.0` | `$PY -c "import z3; print(z3.get_version_string())"` prints `4.16.0` | `import z3` in the copied runtime (`superinfer/mpk/adapters/mirage/runtime`); the pin is Mirage's `requirements.txt` @ 63af900 |
| 3 | Mirage Python deps | `uv pip install --python $PY "cuda-python<13" graphviz safetensors` (the core is built against CUDA 12.8; the venv's torch must be a CUDA 12.x build providing `libcudart.so.12`) | `$PY -c "import cuda.bindings.driver, graphviz, safetensors"` exits 0 | `from cuda.bindings import driver, nvrtc`, `import graphviz` in the copied runtime |
| 4 | the four native artefacts | `git clone -b mpk https://github.com/mirage-project/mirage ~/projects/mirage-mpk` (it must contain `63af900`); if `nvcc --version` is not 12.x: `bash scripts/build-mirage-native.sh --fetch-cuda12 ~/.cache/superinfer/cuda-12.8` (58 s, 3.1 GB, sha256-checked); then `CUDA_HOME=<cuda 12.x> bash scripts/build-mirage-native.sh` (1:22 wall locally with the Rust libs cached; plus about 2 min of cargo on a fresh tree) | it prints the 4 artefacts in bytes: `libabstract_subexpr.so` 3124592, `libformal_verifier.so` 3394024, `deps/` 181439465 (2229 headers: cutlass f3fde58, json 8c391e0, z3 f9176fb), `core.cpython-312-x86_64-linux-gnu.so` 10716512 (CUDA 12.8); a second run says `unchanged` 4 times; `$PY -c "import superinfer.mpk.adapters.mirage.runtime._native.core, superinfer.mpk.adapters.mirage.runtime.persistent_kernel"` exits 0 | without them `_mirage_unavailable` returns a reason and `device=auto` serves the fake runtime. CUDA 13 fails on `dim3`; CUDA 12.8 nvcc needs gcc ≤ 14, and on glibc ≥ 2.41 it needs the 6-declaration `noexcept` patch that `--fetch-cuda12` applies |
| 5 | native import | `$PY -c "from pathlib import Path; from superinfer.mpk.adapters.mirage.bind import _mirage_unavailable as u; from superinfer.mpk.adapters.mirage.runtime import RUNTIME_ROOT as r; print(u(Path(r)))"` | prints `None` on the node | a non-None reason is the abort line of A |
| 6 | checkpoint, R2 only and only after B passed | `$PY -c "from superinfer.mpk.builders.weights import open_checkpoint as o; i=o('$M'); print(len(i.shards), i.total_bytes)"` | prints `48 510286023000` | MPKWEIGHT's index of DeepSeek-V4.1-Flash-1017 @ `1bae0e10` (`docs/checkpoint-v41.md`) |
| 8 | host compiler for nvcc 12.x | `export NVCC_CCBIN=g++-14` if `g++ --version` is newer than 14 | `$NVCC_CCBIN --version` reports ≤ 14 | nvcc 12.8 aborts with `host_config.h:143:2: error: #error -- unsupported GNU version! gcc versions later than 14 are not supported!` (measured on gcc 15) |
| 7 | clean tree | `git status --porcelain \| wc -l` | prints `0` | `lab/run.py` exits 3 on a dirty tree; compare refuses a dirty row |

Abort rule: any check that does not print its expected value within the 20-minute cap. Release the node; do not
start B.

## A — node preflight (cap 20 min wall; GPU idle except the last 10 s)

```bash
bash scripts/node-preflight.sh --bootstrap           # R1; use "$M" instead of --bootstrap for R2's eight rows
nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv | tee $OUT/gpus.csv
# native Mirage core, docs/mpk-v41-run.md §2 (≈ 15 min): clone mirage @ 63af900, build, copy into superinfer/mpk/adapters/mirage/runtime/_native
$PY -c "from superinfer.mpk.adapters.mirage.bind import _mirage_unavailable as u; from superinfer.mpk.adapters.mirage.runtime import RUNTIME_ROOT as r; from pathlib import Path; print(u(Path(r)) or 'mirage OK')" | tee $OUT/mirage.txt
git status --porcelain | tee $OUT/dirty.txt          # must be empty
```

- Pass rule:
  - `gpus.csv` has 1 row (R1) or 8 rows (R2) reading `NVIDIA H200`, compute_cap `9.0`, memory ≥ 143000 MiB;
  - `mirage.txt` is exactly `mirage OK`;
  - `dirty.txt` has 0 lines;
  - `flashinfer.mla` and `sm90 device` are `OK` in the preflight. On R2, `checkpoint` is also `OK`.
- Abort rule: any other GPU or compute capability; `mirage.txt` not `mirage OK` after 20 min; a dirty tree. Release
  the node, because without the native core `device=auto` refuses to bind on a CUDA node and nothing can be measured.
- Proof: `cat $OUT/gpus.csv $OUT/mirage.txt; wc -l < $OUT/dirty.txt`.

## B0 — before renting R1: the smoke's kernel, compiled offline (no GPU, 23 s, proven 2026-10-26)

```bash
$PY -m superinfer.mpk.builders.weights --synthetic /tmp/syn4 --layers 4 --experts 8 --seed 0
NVCC_CCBIN=g++-14 CUDA_HOME=<cuda 12.8> PATH=$CUDA_HOME/bin:$PATH $PY -m superinfer.mpk.adapters.mirage.wire --compile-only /tmp/syn4 --target-cc 90 --num-sms 132 --tokens 8
```

- Pass rule: `COMPILE-ONLY PASS`, `test_rank0.cu: 411 lines`, and a `.so` of 821296 bytes. Measured on lead3 `f03d6ae`.
  The generated code instantiates all 5 head-plan task impls, including `argmax_partial_sm100_kernel<bfloat16, 1,
  1010, 128, 129280>` at cc 90 (`test_rank0.cu:199`).
- Abort rule: any nvcc error. Fix it before paying for R1.
- What it proves: codegen plus nvcc for sm_90a. It is not a launch: `torch.cuda.get_device_properties` is stubbed
  inside that one function, and nothing in the runtime is edited.

## B — smoke on ONE H200, 4-layer synthetic checkpoint, 8 tokens (cap 5 min, GOAL T6; R1; lead3)

Purpose: prove that the wiring compiles and launches on SM90 before anyone downloads 510.29 GB. The full 4-layer
plan (85 ops) can only show its refusal (blocker 2). The wiring is proven on the head-only subplan of the same
checkpoint: embedding → final_norm → lm_head → argmax_partial → argmax_reduce. That is 5 ops, using 5 of the 12
registered kernel names, launched through `bind_runtime(device="mirage")`, the serving streamer, `fuse_weights`,
`wire_plan` and `PersistentKernel.compile`. The ids are compared against an fp32 torch reference of the same graph.

```bash
$PY -m superinfer.mpk.builders.weights --synthetic $OUT/syn4 --layers 4 --experts 8 --seed 0     # ≈ 2 s, 6.21 GB plan, 4 MB on disk
CUDA_VISIBLE_DEVICES=0 timeout 5m $PY -m superinfer.mpk.adapters.mirage.wire --smoke $OUT/syn4 --tokens 8 2>&1 | tee $OUT/smoke.txt
grep -E '^SMOKE' $OUT/smoke.txt
```

- Pass rule (all must hold):
  - `SMOKE runtime mirage`, i.e. `metrics()["runtime"]` (GOAL T6);
  - one line `SMOKE full plan refused: Mirage runtime: 6 plan op kinds have no SM90 task (...)`;
  - `SMOKE PASS`, meaning the device ids equal the fp32 reference ids for both prompts `[0]` and `[1]`, 8 ids each;
  - `SMOKE launches 2`;
  - exit 0 within 300 s.
  
  An id difference counts as a pass only where the printed top-2 margin is below 1e-2 of the logit scale (a bf16
  near-tie), and it is recorded.
- Abort rule, then release the node and do not start R2:
  - an id difference with a larger margin: a registrar's grid, partition or weight layout is wrong;
  - a compile error naming `argmax_partial_sm100` or a task type: the native task_register does not emit it for SM90;
  - the second prompt hangs or differs: the relaunch (`WiredKernel._reinit`) is wrong. The first prompt alone still
    proves the wiring;
  - `timeout` fires, a `Traceback`, or a `CUDA error`.
- Proof: `grep -E '^SMOKE' $OUT/smoke.txt` shows the three lines above.
- What a pass does not prove: the other 7 registered kernel names (linear-with-residual, silu_mul, the 3 MoE tasks,
  moe_mul_sum_add, paged attention). They run only inside a full plan, and a full plan needs blocker 2 gone.

## C — only if B passed: download, then MPK on 8 cards (R2)

```bash
df -B1 --output=avail $(dirname $M) | tail -1          # must be ≥ 561e9 (510.29 GB + 10%)
hf download deepseek-ai/DeepSeek-V4.1-Flash --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 --local-dir $M   # mirror first: docs/checkpoint-v41.md
$PY -c "from superinfer.mpk.builders.weights import open_checkpoint as o; i=o('$M'); print(len(i.shards), i.total_bytes)"   # expect: 48 510286023000
bash scripts/node-preflight.sh $M                      # A's pass rule, 8 rows
```

- Download pass rule: `48 510286023000` exactly, and the `config.json` sha256 matches `8be45ce0…` (docs/mpk-v41-run.md §2).
- Download abort rule: any other shard count or byte total, or less than 561e9 bytes of free disk.
- Load step (cap 3 min preflight + 7 min to `/health` on 8 cards = 80 GPU-min). Command: step `mpk` of
  `bash scripts/run-v41-mpk.sh $M` (docs/mpk-v41-run.md §3).
  - Pass rule: `/health` 200 within 420 s; `mpk_weights_loaded` reports `shards` 48 and `bytes_read`
    510286023000; `memory.used` ≤ 119.85 GB on every card; the 32-token `/generate` returns 32 ids;
    `scripts/blackbox.py` gives `14 passed, 0 failed`.
  - Abort rule: a `superinfer: MPK V4.1:` refusal line, `CUDA out of memory`, no `/health` in 420 s, or fewer
    than 32 ids. Stop. D does not run.
- Proof: `grep mpk_weights_loaded lab/runs/mpk-*/server.log; tail -1 lab/runs/mpk-*/blackbox.txt`.
- Token check (cap 2 min, 16 GPU-min): the 32-token request above plus blackbox. Its pass and abort rules are the last
  two items of the load step.

## D — bench and comparison (cap 12 min, 96 GPU-min; then offline)

```bash
bash scripts/run-v41-mpk.sh $M        # the lab S3 load on both rows; the deepinfer row runs first on the same node
lab/compare.py --rows deepinfer,mpk,ref lab/runs/deepinfer-<tag> lab/runs/mpk-<tag> pending | tee $OUT/verdict.txt
```

- Load: batch 1, input 2048, output 256, greedy, 1 warmup + 5 measured, `lab/configs/s3_mpk.yaml`.
- Pass rule:
  - `lab.txt` ends `COMPLETE` with 5 runs of 256 tokens each;
  - `run.jsonl` holds 1 `run`, ≥ 1280 `step` records, ≥ 1 `kernel` record per plan op, and 1 `summary`;
  - `verdict.txt` prints 5 numbers per row (ttft_ms, itl_p50_ms, itl_p95_ms, tok_s, peak_hbm_bytes), the
    first-32-token diff, and `KEEP` or `STOP`.
- Abort rule: `lab/run.py` exit 2 (fewer than 256 tokens, NaN, or peak HBM > 119.8 GB); compare exit 3 (`REFUSED: <field>`).
- Proof: `tail -3 $OUT/verdict.txt`.
- First-token floor, arithmetic only: 6.5 ms per BF16 decode step. That is ≥ 13.3 s TTFT for a 2048-token prompt if
  prefill runs token by token (docs/mpk-v41-run.md §3). Record the measured value and its ratio to this floor.

## Cost

| Item | Amount | Notes |
|---|---|---|
| R1 smoke (B) | ≈ 2 GPU-min | compile + 2 × 8 tokens on 1 card |
| R1 setup (A) | ≈ 15–20 min of 1-card node time | Mirage native build. The GPU is idle but billed |
| R2 preflight | 3 min × 8 = 24 GPU-min | |
| R2 load to `/health` | 7 min × 8 = 56 GPU-min | |
| R2 token check | 2 min × 8 = 16 GPU-min | |
| R2 serving measurement (D) | 12 min × 8 = 96 GPU-min | the number the rental is for |
| R2 total by caps | 192 GPU-min | the owner's figure is 195. The 3 GPU-min difference is the compare and the log copy (≈ 22 s on 8 cards) |
| R2 download | 510.29 GB of disk, ≥ 561e9 bytes free | At 1 GB/s that is 8.5 min, or 68 GPU-min of an idle 8-card node. At 200 MB/s it is 42.5 min, or 340 GPU-min. B exists to protect this cost |

## Verdict

- R1, the 1×H200 smoke, is approved:
  - it runs from lead3 (`f740ee3`) with `bash scripts/run-v41-mpk.sh --smoke`;
  - it costs ≈ 2 GPU-min for B plus 15–20 min of one-card setup;
  - it is the only device step that can move anything forward today: native core build, nvcc of the megakernel, and
    5 kernel names launched against a reference.
- R2, the 8×H200 full run, is not approved. Five blockers stand between B and any MPK serving number: the full plan does not register
  (`wire.py:237` linear grid for 32768 columns, `wire.py:531` cos/sin; status at lead3 `9fda3a4`), plus `weights.py:283`, `launch.py:161`, `adapters/mirage/bind.py:47` and `deepseek_v4_1.py:262-280`. With them in
  place, R2 would buy refusal lines, not numbers.

RENTAL: GO for the smoke — R1 1xH200, cap 5 min (≈2 GPU-min), lead3@1802bdc or later, `bash scripts/run-v41-mpk.sh --smoke`; R2 8xH200 NO-GO — on a device the Mirage adapter refuses packed weights (adapters/mirage/bind.py:144) and plan shards (builders/bind.py:139), BF16 shards are 138.88 GB > 119.85 GB, and the plan omits hc_mix/engram_gate/candidate_block_max (deepseek_v4_1.py _UNMODELED_SPARSE)
