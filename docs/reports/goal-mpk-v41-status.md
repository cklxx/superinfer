# GOAL-mpk-v41 — overnight status (lead3 @ f740ee3, 2026-10-26)

All numbers below were re-run by the lead on lead3, at `f740ee3` or later.
- **Suite:** `.venv/bin/python -m pytest -q tests` gives 85 passed, 21 skipped, 0 failed; `bash scripts/gate.sh` exits 0.
- **Not on main:** nothing was merged into main or pushed.
- **Workers:** none stalled for 20 minutes, so none was taken over or replaced.

| Task | Status | Command | Number |
|---|---|---|---|
| T1 wiring | DONE with 6 documented exceptions | `python -m superinfer.mpk.builders.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json` | 605/841 wired. The 6 unwired kinds (attend_split, attend_merge, attn_inverse_rope, router_topk, index_logits, index_topk; 236 ops) each have a `CR-WIRE-<kind>` line in `docs/CHANGE-REQUESTS.md` (6 lines), naming the 4 copied-runtime and upstream edits needed. 841/841 is unreachable without editing the copied runtime |
| T2 raise sites | DONE | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` | 0. The refusal stays, as `wire.WiringError`. `_logits` is abstract |
| T3 native build | DONE on CPU; `None` needs a device | `CUDA_HOME=~/.cache/superinfer/cuda-12.8 bash scripts/build-mirage-native.sh` | 4 artefacts in bytes: 3124592, 3394024, 181439465 (deps), 10716512 (core, CUDA 12.8). A second run takes 0.7 s and rebuilds nothing. `_native.core` and `persistent_kernel` import. `_mirage_unavailable` → `no CUDA device` |
| T4 S0.0 bootstrap | DONE | `docs/boot-execution.md` §S0.0 | 8 rows, each with its command and check: flashinfer 0.7.2.post1, z3-solver 4.16.0.0, `cuda-python<13`/graphviz/safetensors, the 4 artefacts, native import, the checkpoint (`48 510286023000`), a clean tree, gcc ≤ 14 / `NVCC_CCBIN` |
| T5 fake path | DONE | `/tmp/lead3-tools/t5.sh` (synthetic checkpoint, `SUPERINFER_MPK_RUNTIME=fake`) | `/health` in 5 s. `HTTP 200`, body `{"output_ids":[34949,74829,18310,76142,59015,45199,4744,43440],"finish_reason":"length",...}`. blackbox 14 passed / 0 failed. 29 `mpk_step` events |
| T6 node smoke | READY, not run (needs 1×H200) | `bash scripts/run-v41-mpk.sh --smoke` (cap 5 min) | Offline de-risk: `wire --compile-only` gives `COMPILE-ONLY PASS` in 23 s, a 411-line `test_rank0.cu` and an 821296-byte sm_90a `.so`. Pass rule: `SMOKE runtime mirage`, `SMOKE PASS`, `SMOKE launches 2` |
| T7 full run | BLOCKED | — | 236/841 ops have no SM90 task: `superinfer/mpk/builders/bind.py:176-178` |
| T7 full run | BLOCKED | — | FP8/FP4 checkpoint vs BF16-only tasks: `superinfer/mpk/builders/weights.py:269` |
| T7 full run | BLOCKED | — | MPK drives 1 device: `superinfer/server/launch.py:161` |
| T7 full run | BLOCKED | — | 1102.93 GB BF16 > 0.85 × 141 GB; split 8 ways it is still 137.87 GB per card: `superinfer/mpk/builders/bind.py:169` |
| T7 full run | BLOCKED | — | the plan omits hyper-connections, Engram, KV sharing and MTP, so the "first token matches offline" rule cannot hold: `superinfer/mpk/builders/deepseek_v4_1.py:245-261` |
| T8 optimisation loop | tooling DONE; the iteration needs a device | `lab/optimise.py top <run>`, `lab/optimise.py judge <before> <after>` | `top` on the dry run: `pending device (fake runtime or cpu): no ranking`, with all 24 kernel records mapped through the I-7 table (26 plan ops). The judge table cannot exist before T7 |
| T9 logs and comparison | CPU-proven; real run blocked by T7 | `bash scripts/run-v41-mpk.sh --dry-run` | exit 0. `run.jsonl` has 2895 records, 0 schema-invalid. `comparison.txt` prints 3 rows × 5 numbers, all `pending device`, and `VERDICT: pending device` |
| T10 operator sheet | DONE except the measured first-token time | `docs/mpk-v41-run.md` | §2 now uses `build-mirage-native.sh` with artefact sizes. The smoke is `run-v41-mpk.sh --smoke`. First token: no measurement; the floor is 6.5 ms per step |
| T11 cost ledger | DONE | `docs/cost-ledger.md`, `lab/runs/ledger.jsonl` | 3 rows: CPU 0 GPU-min; T6 cap 25; T7 not approved |
| T12 stop rules | DONE in code | `lab/optimise.py ledger-check` (run first by `run-v41-mpk.sh`) | rules (a) smoke failed twice on the same line, (b) a full run failed before `/health`, and (c) two REVERTs each refuse with exit 3. Tested in `tests/server/lab/test_run_log.py` |

Fixed during the night: `run-v41-mpk.sh --smoke` served the full 4-layer plan, which refuses by construction. It
would have failed on every node, and after 2 runs rule (a) would have locked the ledger. It now runs the head-only
`wire --smoke` (`f740ee3`).

RENTAL: GO for the smoke — R1 1xH200, cap 5 min (≈2 GPU-min), lead3@f740ee3, `bash scripts/run-v41-mpk.sh --smoke`; R2 8xH200 NO-GO — 236 of 841 plan ops (6 kinds, CR-WIRE-*) have no SM90 task, bind.py:176-178

## Update 2026-10-26 ~02:50 (lead3 6ac2c6b, after glue6 d7050cb; measured by the lead)

| Measure | Command | Number |
|---|---|---|
| ops with a registered kernel | `python -m superinfer.mpk.builders.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json` | **841/841** (`REGISTRARS` 18, `UNWIRED_GLUE` empty) |
| ops with every operand the task needs | `wire.plan_gaps(plan)` over the same plan | **723/841** (118 gaps: attend_merge 40 no `attn_sink`, router_topk 40 no `routed_scaling_factor`, index_logits 38 no weights/k_scale) |
| full-plan dataflow | `wire.resolve(plan)` | refuses: `op attend_split#5 (layer 0) kernel v41_sparse_mla_split_sm90 input rows has no producer earlier in the plan`, which is builder work |
| the 6 glue tasks through native codegen and nvcc sm_90a | `wire --compile-only <syn4> --target-cc 90 --num-sms 132 --tokens 8 --glue` | `COMPILE-ONLY PASS`, `test_rank0.cu` 517 lines, `.so` 1013856 bytes. All 6 `v41_*_hopper_impl` are instantiated (lines 251–299) |
| `NotImplementedError` in bind.py | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` | 0 |
| suite | `.venv/bin/python -m pytest -q tests` | 93 passed, 47 skipped, 0 failed |

Collapse question (split, merge and inverse_rope into `paged_attention_hopper`): not possible on SM90, for three reasons.
- `persistent_kernel.py:1426-1428`: sink and window run only at cc 100.
- `multitoken_paged_attention_hopper.cuh:276`: PAGE_SIZE must be a multiple of 64, so top-k rows cannot be gathered.
- `:532`/`:552`: forward RoPE only.

Workers seen this cycle:
- GLUE6 (owner's, T1): done at d7050cb, merged.
- NOFAKE (owner's, branch `no-fake`, tmux `cc-NOFAKE`; not dispatched by the lead): it deletes FakeRuntime and adds a CPU adapter. In progress, not merged.
- MPKPORT (lead's, CR-MPKRT-2): in progress.
- ckl (RTX 4070 Ti SUPER): `RESULT: FAIL cython`, a link error. Classified as an environment mismatch, per the owner.

## Update ~06:00 (lead3 9fda3a4, after glue6-fe aea5046..f43ed85; measured by the lead)

- **Coverage:** 901 ops, 901 wired, unwired {}, `plan_gaps` {}, `refused` null. `UNWIRED_GLUE` is empty.
  - The 5 front-end kinds have SM90 SIMT tasks, TaskType 171-175, registered by patch 0002.
  - Each kind has all four parts: TaskType, patch branch, layer method and header include. Each has a registrar.
- **Native core.** A fresh build (`BUILD_ROOT=/tmp/rv-fe-build`, CUDA 12.8) applied 0001 and 0002 and exited 0.
- **Compile-only.** `wire --compile-only /tmp/syn4 --glue --target-cc 90` gives COMPILE-ONLY PASS in 24.7 s, with the 11 V4.1 glue impls in `test_rank0.cu`.
- **Device, on SM89 (RTX 4070 Ti SUPER, not an H200).** `test_glue6_fe_device.py` and `test_glue6_device.py`: 52 passed.
  - The gather is bit-exact.
  - FP8 codes may differ by at most 1, on at most 1/256 of entries.
  - kv_c is within rtol 8e-3, and exactly equal on more than 99% of entries.
- **CPU checks:**
  - `pytest -q tests`: 109 passed, 73 skipped, 0 failed; portable 36; `test_port` 5; fake grep 0.
  - `--dry-run`: exit 0, 5 STEP PASS, 2895 lines.
  - CPU `/generate`: 200 twice with `[20708,...]`; blackbox 14/0.
- **Tests.** `test_wire.py` changed refusal tests into "the full plan resolves, and a bad kernel is refused in one line", plus per-kind registrar tests. The removed asserts expected kinds that are now wired.
- **Not runs.** `resolve` accepting the plan is not registration:
  - `wire.py:237`: no linear task count divides q_b_proj's 32768 columns, or index_weights_proj's 32.
  - `wire.py:531`: cos/sin are unfilled.
  - The split counts zero rows as valid.
  - A possible join+fork task-graph refusal.
  - Source: `docs/glue6-fe-summary.md` items 1-4.
- **Found by the lead.** After `scripts/build-mirage-native.sh` installs the gitignored `runtime/deps/`, two checks fail on 225 matches in cutlass test files:
  - `tests/mpk/test_cpu_runtime.py:76-80` fails with 1 failed / 108 passed;
  - the G4 grep finds 225 lines.
  - With `deps/` moved aside, both are clean (109/0, grep 0). Both scan the untracked `deps/`. On the node, gate and G4 run after the build, so they will fail unless the scans skip `deps/`.

## Update ~05:00 (lead3 68de3f6, after glue6-kv 4a4992d and 68de3f6; measured by the lead)

- The plan now models the KV and indexer front end:
  - on the 4 KV source layers: compressor projection, compression, and index-K projection and store;
  - on the 8 index source layers: index-query and head-weight projections, and the index-query prep;
  - on all 40 layers: window store and row gather.
- Coverage: 901 ops, 805 wired, `plan_gaps` = {}. The 96 unwired ops fall in 5 kinds, each listed in `wire.UNWIRED_GLUE` with a deepinfer file:line: swa_kv_store 40, kv_gather 40, kv_compress 4, index_k_store 4, index_q_prep 8. `resolve` refuses at `swa_kv_store#5` (layer 0) with that reason.
- The only edit under `adapters/mirage/` is the 5 `UNWIRED_GLUE` entries (lead-permitted).
- Test changes:
  - `test_wire.py`: +42 / -10 assert lines, with 3 new tests (producer per source layer, weight keys on the right layers only, an exact refusal).
  - The removed asserts are the gap expectations these producers close.
- Measured:
  - `pytest -q tests`: 101 passed, 47 skipped, 0 failed; `-m portable`: 36 passed; `test_port`: 5 passed; fake grep: 0.
  - `--dry-run`: exit 0, 5 STEP PASS, run.jsonl 2895 lines, runtime cpu.
  - CPU `/generate [7,8,9]`: 200 with `[20708,10967,19732,27906,27983,8865]`, twice; blackbox 14 passed, 0 failed.
  - The ids changed because the CPU window store now applies kv_norm and the E4M3/UE8M0-32 round trip, as `attn.py:424-460` does.
- Device-side blockers written on the ops:
  - index_weights_proj has N=32, which the linear grid does not support (it needs a multiple of 64 or 96);
  - the C2 kv_compress_proj is fp32 in DeepInfer but BF16 on linear_swapAB_hopper.
  - CPU RoPE is NeoX, while V4.1 is interleaved. This predates this branch.

## Update ~04:40 (lead3 1572425, after glue6-kv 6a5e39c; measured by the lead)

- The plan now follows V4.1's cross-layer topology:
  - The indexer runs only on the 8 index source layers (2, 8, 14, 20, 24, 28, 32, 36): `deepinfer/model_executor/models/v4_modules/attn.py:314` and `deepinfer/hugging_face/config.py:60-74`.
  - The plan drops from 841 to 781 ops.
- Coverage: 781/781 named; 733/781 gap-free (`plan_gaps`: attend_split 40, index_logits 8). `resolve` still refuses at `attend_split#5`, with 48 gapped ops.
- Test change in `test_v41_attention_ref.py`:
  - It replaces `index_k_layer(source) == source` with a per-layer check against both config maps.
  - It is stricter, not weaker: it checks 38 layers instead of 8, adds 3 new asserts, and the old assert contradicted `config.py:74` for layers 24-36.
- Measured after the merge:
  - `pytest -q tests`: 99 passed, 47 skipped, 0 failed; `-m portable`: 36 passed; `test_port`: 5 passed.
  - fake grep: 0; edits under `adapters/mirage/`: 0.
  - CPU `/generate [7,8,9]`: 200 with `[6307,120,28541,23673,7144,20489]`, twice; blackbox 14 passed, 0 failed.

## Update ~03:10 (lead3 b3252e5, after glue6 c00c9f9; measured by the lead)

T1 coverage, recomputed from the plan: **841/841 named, 763/841 gap-free.**
- Fixed in the builder: router_topk 40 (`routed_scaling_factor` 1.5) and attend_merge 40 (`attn_sink` (64,)).
- index_topk candidates is aliased to the index_logits output: every token of a page is a candidate. That is valid because page_size 64 ≤ index_topk 512; candidate-block restriction stays unmodelled, as `_UNMODELED_SPARSE` already says.
- 78 ops keep written reasons in `plan_gaps`:
  - attend_split 40: no op writes, compresses or gathers the KV rows;
  - index_logits 38: no index-query projection, no k producer, no head weights or k_scale.
  - Both are the KV/indexer front end that the plan does not model. `resolve()` still refuses at `attend_split#5`.
- Suite: 93 passed, 47 skipped, 0 failed. `tests/mpk/test_wire.py:120` asserts the exact 2-kind gap set.

## Final for the night (lead3 d03ce78, 03:09; measured by the lead)

| Line | Value |
|---|---|
| coverage | 841/841 ops with a registered kernel; 763/841 gap-free (`plan_gaps`: attend_split 40, index_logits 38) |
| bind raises | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` → 0 |
| native artefacts produced | yes, on the closed hand-built road (`build-mirage-native.sh`, CUDA 12.8, 4 artefacts, patched core 10735128 bytes); no, on the decided vendored road (`build-mirage-vendor.sh` builds nothing: exit 2; `--check-env` refuses here, exit 1) |
| fake-path response code | 200 (now the CPU adapter: `[6307,120,28541,23673,7144,20489]`, runtime `cpu`; blackbox 14/0) |
| most likely to fail on the node | T6: the first PersistentKernel launch on any GPU (ckl: `RESULT: FAIL cython`, environment mismatch) |

Suite: 99 passed, 47 skipped, 0 failed; `gate.sh` exit 0; `tests/mpk/test_port.py` 5 passed.
