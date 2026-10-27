# Engram with host-resident tables: four ops wired for SM90, no NVSHMEM

Written 2026-10-27 on branch `o55-engram`, CPU only, from `docs/brief-engram-host.md`. Every claim below names the
command or test that shows it; what has not run on a device is marked **UNTESTED**, with the measurement that would
prove it.

## 1. Why host memory, with the numbers corrected

The brief's capacity argument does not hold as written, but its conclusion does, for a different reason.

```
release Engram tables (tensors.tsv:53-54, 247-248): F8_E4M3 codes + one F8_E8M0 scale per row and 32 columns
  layer 1:  384,006,168 x 256  ->  98,305,579,008 B codes + 3,072,049,344 B scales = 101,377,628,352 B
  layer 14: 384,016,682 x 256  ->  98,308,270,592 B codes + 3,072,133,456 B scales = 101,380,404,048 B
  stored total: 202,758,032,400 B = 188.83 GiB          (23.60 GiB per rank if sharded over 8)
  widened to BF16: 393,227,699,200 B = 366.22 GiB       (45.78 GiB per rank: the brief's figure)
```

- **Fitting in HBM was never the problem.** The brief's "45.78 GiB does not fit in a 29.52 GiB headroom" counts the
  tables twice: 82.09 GiB resident = 36.32 GiB weights + 45.78 GiB BF16 tables, so the 29.52 GiB headroom is what
  remains *after* the tables. The stored FP8 tables are 23.60 GiB per rank.
- **The real constraint is where a row lives.**
  - Each token reads 24 rows per Engram layer: (max_ngram 4 − 1) orders × 8 heads, **not 6**. Their ids are hashes,
    uniform over the table.
  - **Sharded** over 8 HBMs: 7 of every 8 rows are on another card. That is `engram_nvshmem_get`, which does not exist.
  - **Replicated** in every HBM: 188.83 GiB per card > 111.62 GiB budget.
  - **One pinned host copy**, mapped by all 8 ranks: every row is local to every rank, nothing is replicated in HBM,
    and no collective is added. This is the design.
- **Traffic** per token, per Engram layer, per rank: 24 × (256 B codes + 8 B scales) = **6,336 B**, read zero-copy over
  that card's PCIe link (the brief's "3 KB" assumed 6 rows of BF16).
  **UNTESTED**: the latency of 24 dependent-free host reads inside the persistent kernel. Measurement in §6.

In the vocabulary of `parallel-strategy.md`:

| Part | Strategy | Reason, with the number |
|---|---|---|
| Engram tables | **Host-resident, one copy per node, read zero-copy by every rank** | 0 collectives/token; 0 B of HBM; 188.83 GiB pinned on the host |
| Engram hash, gather, gate | Replicated compute on every rank | The trunk is replicated under TP8, so each rank gates its own copy; adding a collective would cost 34.68 µs, the gather costs a few PCIe reads |
| Engram projection `wkv` (FP8 25600 × 6144 + scales) | Replicated | 157.44 MB per layer, 314.88 MB per rank for both layers |

## 2. The four ops, mapped onto the design

| Op | Where it runs | Task | Operands |
|---|---|---|---|
| `engram_hash` | device | **new** `v41_engram_hash_sm90` (TaskType 179) | windows int64 [B, 4] (compressed ids, newest first) and one int64 constant per layer: 4 multipliers ‖ 24 primes ‖ 24 row offsets (`op.attrs`, from `NgramHashMapping`) → ids int32 [B, 24] |
| `engram_gather` | device, reading **host** memory | **new** `v41_engram_gather_host_sm90` (180) | ids → rows bf16 [B, 24, 256]; the table's codes [rows, 256] u8 and scales [rows, 8] u8 are the mmapped shard, page-locked and mapped; id −1 gives a zero row |
| `engram_projection` | device | **existing** linear tasks: `v41_linear_packed_sm90` (FP8 32×32 blocks) or `linear_swapAB_hopper` (BF16) | rows viewed [B, 6144] → kv [B, (hc+1)·hidden] = [B, 25600] |
| `engram_gate` | device | **new** `v41_engram_gate_sm90` (181) | trunk [B, hc·hidden], kv, q/k weights [hc, hidden] → [B, hc·hidden]; `engram_gate_ref`'s equations, fp32 reductions |

The hash runs on the device, not in host Python, by design. The persistent kernel runs every decode step of a request
inside one launch, and nothing in MPK returns to the host between steps. A host hash would need a host-polled flag per
step per layer. The device hash is integer arithmetic over 52 constants.

Host Python keeps two jobs: building the constants (`builders/engram.py`, at plan time) and mapping the tables
(`adapters/mirage/engram_host.py`, before the launch). The CPU reference path is unchanged
(`adapters/cpu/runtime.py` `_engram_hash/_engram_gather/_engram_projection/engram_gate`).

### Pinned buffer layout

- **Tables are mapped, not copied.** `map_host_tables(checkpoint)` mmaps each table's safetensors shard read-only
  (`MAP_SHARED`). It views `layers.N.engram.embed.weight` [rows, 256] as u8 (FP8) or bf16, and `.scale` [rows, 8] as u8,
  at their file offsets. Both are checked against `engram_num_embeddings × engram_head_dim`.
- **One copy per node.** Every rank process maps the same file, so the node holds one copy in the page cache.
- **Device registration** — `register=True`, **UNTESTED**: `cudaHostRegister(Mapped | Portable | ReadOnly)` on each
  page-aligned range. It refuses a device without `cudaDevAttrCanUseHostPointerForRegisteredMem`, because the gather is
  handed the host address.
- **Never uploaded.** The table never enters `fuse_weights`. `register_only --engram-host` drops it from the device
  weights. The gather registrar takes it from `host_tables` and refuses by name if it is missing.

### The host→device dependency edge

There are two writes from the host:
- the tables, once, before the first launch;
- the module's windows and trunk buffers (`_MODULE_INPUTS` in `wire.py`), before each launch.

Both are ordered by the launch itself: the task graph's first tasks start after the host's writes are visible, and
`ReadOnly` registration makes any host write during a launch an error. So no in-graph event waits on the host.

Inside the graph, the order is the ordinary event chain of tensor dataflow. Here it is as compiled for the 2-layer test
config, from `task_graph_rank0.json` of the sm_90a compile in §5:

```
BEGIN(10) -> ev1
layer 0:  hash(179)  [reads host-written windows] -> ev2 -> gather(180) [reads pinned host table] -> ev4
          -> projection: 40 x linear_swapAB(155) -> ev6 -> gate(181) -> ev8
layer 1:  hash(179) -> ev3 -> gather(180) -> ev5 -> projection: 128 x v41_linear_packed(176) -> ev7 -> gate(181) -> ev8
```

In the module plan the two layers are independent chains, because each reads the caller's trunk. In a decoder,
layer L's gate would read the trunk produced by layer L's attention, and its output would feed the residual stream.
That needs the two producers of §4.

## 3. What changed

| File | Change |
|---|---|
| `superinfer/mpk/builders/engram.py` | `build_engram_host_plan(config)`: the four ops for every configured layer, whole tables, `attrs["residency"] = "host"`; the hash op carries its device constants |
| `superinfer/mpk/adapters/mirage/wire.py` | `GLUE_KERNELS` and `REGISTRARS` for the four ops; `mirage_engram_gaps` replaces the blanket refusal; `_MODULE_INPUTS`; `host_tables` through `wire_plan` and `_register`; `register_only --engram-host` |
| `superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_engram_hopper.cuh` | the three task impls |
| `superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py` | `v41_engram_hash_layer`, `v41_engram_gather_host_layer`, `v41_engram_gate_layer` |
| `superinfer/mpk/adapters/mirage/runtime/include/.../runtime_header.h`, `tasks/hopper/task_header.cuh` | TaskTypes 179-181; the header include |
| `scripts/mirage-native-patches/0008-v41-engram-host-tasks.patch` | native registration: enum, `graph.cc` branch, `task_register.cc` codegen, `runtime.cc` names |
| `superinfer/mpk/adapters/mirage/engram_host.py` | the table loader and the byte accounting (`python -m … --config CFG`), the wiring verdict (`--plan host|decoder --config CFG`) |
| `tests/mpk/test_engram_host_resident.py` (13), `test_engram_host_device.py` (8, gpu), `_engram_harness.cu` | below |
| `tests/mpk/test_engram_refusal.py`, `test_wire.py` | the refusal text now names what is missing; the native-task structure test covers 0008 |

No interface outside the Engram path changed. The REPORT schema and the verdict lines are untouched. A decoder is
still refused; only the refusal's text changed, to name what is missing.

## 4. What is still refused, by name

`wire.require_engram_support` (`mirage_engram_gaps`) still refuses:

1. **A decoder without the hc trunk** (`build_v41_graph(hc=False)`; no device plan since the hc trunk landed on
   the device plans). `engram_gate` gates the trunk, so there is nothing to splice into. Refusal:
   `the decoder plan emits no Engram ops: it was built without the hc trunk (hc=False), which engram_gate gates; …`.

   With the trunk (`hc` on, the default when the config has `hc_mult` > 1) the decoder carries Engram (B2,
   2026-10-27). `engram_ngram` follows the embedding: window[r] = lut[token at position − r], and lut[pad] before
   position 0. Each Engram layer then starts with hash, host gather, projection and the gate on `hc_trunk`, which is
   where DeepInfer runs its `hc_post_intervention` (`decoder_layer.py:111-143`). On the device the windows come from
   the runtime's own token buffer (`tokens` at `step`), not from the host: TaskType 190, patch 0013,
   `v41_engram_ngram_hopper_impl`. The compression LUT is meta `engram_token_table`; a compressed config without it
   is refused when the window is registered. Proof on the CPU: `python -m superinfer.mpk.adapters.cpu.engram_check`
   → `ENGRAM-CHECK: PASS`. Verdict: `engram_host --plan decoder` → `ENGRAM-PLAN: PASS decoder: layers [1, 14], ops
   engram_gate, engram_gather, engram_hash, engram_ngram, engram_projection, no refusal`. The device plans
   (single_card, bench-eight, preflight-graph) carry the trunk and so the spliced Engram. Device execution is untested.
2. **A device-sharded table block** (`build_engram_plan(row_range=…)`, `tp_shard` gathers): off-rank rows still need
   `engram_nvshmem_get`. Tests: `test_a_device_sharded_table_still_needs_nvshmem`,
   `test_cpu_engram_does_not_authorize_device_wiring_or_import_native_code`.
3. **An incomplete module** (any of the four ops missing or misshapen): `engram_plan_gaps`, unchanged.
   Test: `test_a_module_without_its_hash_is_refused`.
4. **Image tokens** — not refused, absent. The host path masks image rows to −1; the device hash has no mask input, so
   the device path is text only.
5. **Launching a module plan** — not refused, absent. `WiredKernel` drives a decoder (`next_token`). Nothing writes a
   module's windows and trunk and launches it once, so the wired module has no run entry point yet.

`W4A8_DROP_ENGRAM=1` remains the eight-card bench's scope until the hc tasks exist (item 1) and item 5 does.

## 5. What ran, on the desktop, CPU only

| Check | Result |
|---|---|
| `pytest tests/mpk/test_engram_host_resident.py` | 13 passed |
| `python -m superinfer.mpk.adapters.mirage.engram_host --plan host --config tests/server/models/checkpoints/deepseek_v4_1/config.json` | `ENGRAM-PLAN: PASS host: layers [1, 14], ops engram_gate, engram_gather, engram_hash, engram_projection, no refusal`, after one `OP` line per op and the `ENGRAM-TABLES` accounting (45.78 GiB per rank BF16-widened, 188.83 GiB FP8 stored on the host, 0 B HBM) |
| same with `--plan decoder` | `ENGRAM-PLAN: REFUSED decoder: MPK wiring: Engram refused: no wired n-gram hash producer or row gather; …`, exit 1 |
| two-layer plan, Mirage adapter | `require_engram_support` passes; `resolve` gives hash, gather_host, projection, gate × 2; the check imports no torch or native code |
| per-rank bytes, release config | BF16 393,227,699,200 B = 366.22 GiB, /8 = 45.78 GiB; stored 202,758,032,400 B = 188.83 GiB (`test_per_rank_table_bytes_are_the_brief_arithmetic`) |
| device hash constants | the `.cuh` loop, run in Python over `op.attrs`, equals `NgramHashMapping.hash_ids` (`test_the_hash_constants_reproduce_the_host_hash`) |
| CPU port of the 2-layer host plan | equals each layer's module run alone (`test_the_host_plan_runs_on_the_cpu_port_as_each_layer_alone`) |
| table loader | FP8 and BF16 tables equal the stored bytes; a 1 GiB sparse table maps with < 64 MiB RSS growth (no payload read); wrong shape and missing scale refused |
| native core with 0008 | `build-mirage-native.sh` → `libmirage_runtime.a: built`, `core…so: built`; all 8 patches apply on Mirage 63af900 |
| native registration | `wire --register-only CFG --engram-host --packed` → `REGISTER-ONLY PASS: 8 of 8 ops registered` (also a test) |
| sm_90a compile | `… --compile-to DIR` → `COMPILE-ONLY PASS: the 8-op plan, sm_90`; the generated code calls `v41_engram_hash_hopper_impl<1, 4, 2>`, `v41_engram_gather_host_hopper_impl<bfloat16, 1, 6, 32, true, 0>`, `v41_engram_gate_hopper_impl<bfloat16, 1, 4, 256, …>` and both projection paths |
| device-test harness | `_engram_harness.cu` compiles for sm_90a; `test_engram_host_device.py` collects 8 tests, skipped "needs a device" |

Caveat on the build: a copy of the build cache keeps the original tree's absolute CMake paths. Its first rebuild
"succeeded" against the unpatched original sources (`libmirage_runtime.a: up to date`). Deleting the copy's
`CMakeCache.txt`/`Makefile` forced a real reconfigure. Anyone rebuilding from a copied cache must do the same.

## 6. UNTESTED, and the measurement that proves each

| Claim | Measurement | Pass line |
|---|---|---|
| The three task impls compute what the CPU path computes | `SUPERINFER_RUN_GPU=1 pytest tests/mpk/test_engram_host_device.py` on any SM89+ card (SIMT only) | `8 passed`: hash exact, gather from pinned memory exact, gate ≤ 1 BF16 ulp |
| The release tables register and the device reads them at the host address | on an H200 with the snapshot: `map_host_tables(REL, register=True)`; time it and read `/proc/meminfo` Mlocked | both tables `registered=True`; Mlocked grows by ~188.8 GiB once per node, not per rank |
| A gather from host memory is cheap inside the persistent kernel | needs §4 item 5 (a module launch): run the release 2-layer host plan 100× | per-layer gather task time, recorded next to α = 34.68 µs; the design assumes it is well below one collective |
| Eight ranks share one pinned copy | 8 MPI ranks each call `map_host_tables(register=True)` | node RSS of the page cache grows once; every rank's gather output equals rank 0's |

Until the first row passes, the three new tasks are compile-proven, not correctness-proven, on the device.
