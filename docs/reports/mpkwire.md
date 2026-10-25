# MPKWIRE report — the V4.1 plan wired into PersistentKernel

Branch `mpk-wire`, base `7cdc117`. Not pushed, not merged. Files touched: `superinfer/mpk/builders/wire.py` (new),
`superinfer/mpk/builders/bind.py`, `tests/mpk/test_wire.py` (new), `docs/mpk-v41-run.md`, this report. No edit
under `superinfer/mpk/runtime/` or `deepinfer/`.

## What was decided

- **The interface is a table.** `wire.REGISTRARS` maps a kernel name to one function. That function registers one
  op through one named `PersistentKernel` layer method: 12 entries, no reflection, no string-built method names.
  An op's kernel name is `op.kernel`. For a glue op that the plan emits with `kernel=None`, it is the entry in
  `wire.GLUE_KERNELS`.
- **One glue op got a kernel: `moe_combine` → `moe_mul_sum_add_sm100`.** The layer has no target_cc guard
  (persistent_kernel.py:2364). Its header is included in the Hopper build (tasks/hopper/task_header.cuh:30) and is
  scalar CUDA computing residual + Σ wₖ·inputₖ. That is the plan op, with residual = `x_shared`.
- **The other glue mappings proposed during the session were checked and rejected.** `wire.UNWIRED_GLUE` gives
  each reason:
  - `attend_split` → `paged_attention_split_kv_layer`: registers `paged_attention_split_kv_hopper` on SM90,
    which no Hopper header implements, and it attends over the paged cache, not the selected top-k rows.
  - `attend_merge` → `..._split_kv_merge_layer`: needs an LSE that the plan's `partial` lacks, and its producer is
    unwired.
  - `attn_inverse_rope` → `dflash_norm_rope_layer`: it does RMSNorm + forward NeoX RoPE (not conjugate) and has no
    SM90 TaskType.
  - `router_topk` → `moe_topk_{sigmoid,softmax}_routing_layer`: V4.1 `scoring_func` is `sqrtsoftplus` + `noaux_tc`,
    which matches neither, and both register sm100 tasks only.
  - `index_logits` and `index_topk` have no candidate layer at all.
- **`argmax_partial_sm100` is the SM90 path, not a stray.** argmax_partial_layer:2629 registers it for target_cc
  90 and 100, and the Hopper task header includes its source. The source uses only shuffles and a NamedBarrier.
  Whether the native task_register.cc emits it (and `moe_mul_sum_add_sm100`) in an SM90 build is unverified: the
  native core is not in this tree.
- **All 11 kernel names of the plan exist in the copied runtime.** Each has its register string in
  persistent_kernel.py, its TaskType in runtime_header.h and its impl under tasks/. The claim that one is absent
  did not reproduce.
- **`MirageRuntime` (bind.py)** keeps the memory refusal. It then refuses a batch other than 1 and refuses in one
  line on the op kinds that have no registration function. It uploads each tensor once and, on the first prefill,
  fuses them (`wire.fuse_weights`), wires and compiles. The rows it returns are one-hot at the device's argmax,
  because the graph ends in argmax.

## Coverage (CPU, measured)

`python -m superinfer.mpk.builders.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json`:

| plan | ops | wired | unwired, by name |
|---|---|---|---|
| full fixture config, seq 2048 / new 256 | 841 | **605** | attend_split 40, attend_merge 40, attn_inverse_rope 40, router_topk 40, index_logits 38, index_topk 38 (236) |
| synthetic 4 layers (`--layers 4`), seq 64 / new 8 | 85 | 65 | the same 6 kinds, 20 ops |
| head-only subplan (`wire.head_only`) | 5 | 5 | none |

Tests: `.venv/bin/python -m pytest -q tests` → **82 passed, 21 skipped** (79 before + 3 in `tests/mpk/test_wire.py`).
The same with this branch merged onto `lead3` (85e6041) in a scratch worktree: 82 passed, 21 skipped. The merge's only
conflict is `docs/boot-execution.md`, which this branch did not touch: it comes from the two bases diverging.

## What it cannot do yet

- **No V4.1 plan can be wired end to end.** The 6 unwired kinds sit in every decoder layer. So the 4-layer device
  smoke can only show the refusal, not the kernels. The "First smoke" section in docs/mpk-v41-run.md therefore also
  runs the head-only subplan: embedding → final_norm → lm_head → argmax. It has real weights through the real
  loader, a compile and a launch, and 8 tokens checked against an fp32 reference, plus a second prompt to exercise
  relaunch. That run covers 4 of the 12 registrars. The other 8 run only once the 6 kinds exist.
- **The dense attention path also lacks inputs.** `qkv` has no producer op in the plan, and `q_norm.weight` has no
  V4.1 tensor. Even with tasks for the missing kinds, `dense_attention` would be refused at its input.
- **GPU-ONLY and never run:** `wire_plan`, `WiredKernel` (including `_reinit`, a replay of compile's `init_func`),
  `fuse_weights`, the gate|up shuffle, the grid choices and `MirageRuntime`'s upload and step path.

## Device steps (marked, not run)

```sh
$PY -m superinfer.mpk.builders.weights --synthetic $OUT/syn4 --layers 4 --experts 8 --seed 0
CUDA_VISIBLE_DEVICES=0 $PY -m superinfer.mpk.builders.wire --smoke $OUT/syn4 --tokens 8 2>&1 | tee $OUT/smoke.txt
```

Expected: one `SMOKE full plan refused: ... 6 plan op kinds have no SM90 task (...)` line, then `SMOKE PASS` with
`launches 2`. The pass/abort table is in docs/mpk-v41-run.md "First smoke". No GPU time has been measured.

## Follow-up round (GOAL T1, T2, T6 line; requested by the lead session)

- T2: `grep -c NotImplementedError superinfer/mpk/builders/bind.py` → 0. `BoundRuntime` is an ABC with an abstract
  `_logits`. The unwired-kinds refusal is `wire.WiringError` (a RuntimeError) with the same one line, and it still
  refuses: there is no fallback.
- T1: every unwired kind has a `CR-WIRE-<kind>` entry in docs/CHANGE-REQUESTS.md naming the four runtime edits and
  the closest copied layer. The coverage stays 605/841. No copied layer implements the six on SM90, so 841/841
  needs those CRs.
- The smoke prints `SMOKE runtime <runtime>`, and `SMOKE PASS` requires `mirage` (the GOAL T6 pass rule).
- Tests: 82 passed, 21 skipped on mpk-wire. Merged onto lead3 e0801ad in a scratch worktree: 83 passed, 21 skipped,
  and the merge was clean. The branch was not merged; the lead merges.

## Compile-only round (GOAL T6 de-risk, no GPU)

`python -m superinfer.mpk.builders.wire --compile-only DIR --target-cc 90 --num-sms 132 --tokens 8` wires the
smoke's head-only subplan of the 4-layer synthetic checkpoint, the same way `--smoke` does. The tensors are on CPU.
It runs `PersistentKernel.compile` through codegen and nvcc, then stops before the launcher loads. Inside that one
function it stubs `torch.cuda.get_device_properties` (persistent_kernel.py:536 and the SM count) and wraps nvcc.
Nothing in the runtime was edited. The native core was built by lead3's `scripts/build-mirage-native.sh`, run from a
/tmp shim so this branch stays unmerged.

Measured on this machine (CPU torch, CUDA 12.8 toolkit, `NVCC_CCBIN=g++-14`, because nvcc 12.8 rejects the host gcc
15), 23 s wall:

```
COMPILE-ONLY: offline, not a launch
COMPILE-ONLY head plan: 5 ops (embedding, rmsnorm_hopper, linear_swapAB_hopper, argmax_partial_sm100, argmax_reduce), 3 tensors, workers/schedulers (128, 16), argmax tasks 128
COMPILE-ONLY .../test_rank0.cu: 411 lines
COMPILE-ONLY .../task_graph_rank0.json: 680740 bytes
COMPILE-ONLY .../test.cpython-312-x86_64-linux-gnu.so: 821296 bytes
COMPILE-ONLY PASS
```

`test_rank0.cu` instantiates all five task impls. Line 199 is `argmax_partial_sm100_kernel<bfloat16, 1, 1010, 128, 129280>`,
so the native codegen does emit that sm100 task in an SM90 build. Still open, because only a device can settle them:
the launch, `_reinit`, numerical agreement, and every registrar outside the head-only subplan.
