# glue6-fe summary: SM90 kernels for the five V4.1 front-end glue kinds

Branch `glue6-fe`, from lead3 `da75d15`. Not pushed, not merged.

## Result

`wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json`, measured at `330f232`:

`{"ops": 901, "wired": 901, "unwired": {}, "plan_gaps": {}, "refused": null}`

`UNWIRED_GLUE` is empty, and `resolve` accepts the full plan.

| kind (ops) | commit | task / header | what it computes (reference) |
|---|---|---|---|
| swa_kv_store (40) | `aea5046` | `v41_swa_kv_store_sm90`, `v41_swa_kv_store_hopper.cuh` | The KV row of q_a_kv, then kv_norm RMSNorm, then RoPE on the last 64 lanes. Stored as an E4M3 record with one UE8M0 scale per 32 lanes, at ring slot `pos % window`. Reference: `attn.py:424` `_prepare_swa_kv`, `:455`. |
| kv_gather (40) | `aea5046` | `v41_kv_gather_sm90`, `v41_kv_gather_hopper.cuh` | Dequantizes the last `window` ring records, then the top-k compressed records, into the split's bf16 rows. Reference: `attn.py:663`. |
| index_q_prep (8) | `70c397b` | `v41_index_q_prep_sm90`, `v41_index_q_prep_hopper.cuh` | RoPE on the index query, then an E4M3 cast with one fp32 power-of-two scale per head. The scales are folded into the head weights. Reference: `index_attn.py:252`, `:56`. |
| index_k_store (4) | `70c397b` | `v41_index_k_store_sm90`, `v41_index_k_store_hopper.cuh` | k_norm, then RoPE at `positions_c`, then E4M3 with an fp32 per-token scale, stored at the compressed position. Only a token that completes a compressed row stores. Reference: `index_attn.py:221`. |
| kv_compress (4) | `330f232` | `v41_kv_compress_sm90`, `v41_kv_compress_hopper.cuh` | C2 is softmax pooling of [Gate \| A] over the two-token block, with an fp32 state. C1 is A itself. Then compressor.norm (this is `kv_c`), RoPE at `positions_c`, and the E4M3/UE8M0-32 record. Reference: `compress.py:82`, `:131`; `tilelang_ops/compress.py:213`. |

All five share `v41_kv_common_hopper.cuh`. The helpers follow the rounding of DeepInfer's unfused chain, as `superinfer/kernels/fused/reference.py` pins it:
- RMSNorm is computed in fp32 and rounded to bf16 twice.
- RoPE is fp32 maths with a bf16 result.
- The cast is `per_token_cast` with the amax clamped to 1e-4 and the scale rounded up to a power of two.

Each task is one SIMT task (grid 1). It reads the position from request 0's paged-KV metadata, the same way `v41_inverse_rope` does. The tasks are TaskType 171-175, registered natively by `scripts/mirage-native-patches/0002-v41-sm90-front-end-tasks.patch`, which applies after 0001.

## Evidence

- **On a card (SM89, not an H200).**
  - Command: `SUPERINFER_RUN_GPU=1 PYTHONPATH=$PWD:~/sglang-venv/lib/python3.12/site-packages .venv/bin/python -m pytest -q tests/mpk/test_glue6_fe_device.py`.
  - Result: **26 passed** on the RTX 4070 Ti SUPER, at 128 and 256 threads. Each kind is compared against DeepInfer's references, run in torch on the same card. Together with `test_glue6_device.py`: 52 passed.
  - Mutations: 9 of them (RoPE sign, power-of-two rounding, amax clamp, double bf16 rounding, ring offset, C2 latent, weight fold, rope position, ring slot) each failed 2-18 tests. The clamp mutation only failed after an all-zero group was added to the inputs.
- **Native codegen and nvcc sm_90a, no GPU.**
  - The native core was built by `CUDA_HOME=~/.cache/superinfer/cuda-12.8 BUILD_ROOT=~/.cache/superinfer/glue6-native MIRAGE_SRC=~/projects/mirage-mpk scripts/build-mirage-native.sh`. It printed "applied 0001", "applied 0002", libmirage_runtime.a built, core.so built.
  - The compile-only command was `NVCC_CCBIN=g++-14 PATH=$CUDA_HOME/bin:$PATH LD_LIBRARY_PATH=$CUDA_HOME/lib PYTHONPATH=/tmp/mpknative-z3 .venv/bin/python -m superinfer.mpk.adapters.mirage.wire --compile-only ~/.cache/superinfer/glue6-syn4 --target-cc 90 --num-sms 132 --tokens 8 --glue`.
  - It gives `COMPILE-ONLY PASS`. `test_rank0.cu` has 668 lines with all eleven V4.1 impls (the five new ones at lines 364-426). The `.so` is 1214560 bytes.
  - After commits 1 and 2 it also passed, with 573 and 615 lines.
- **CPU checks at `330f232`.**
  - `pytest -q tests`: 109 passed, 73 skipped.
  - `-m portable`: 36 passed.
  - `grep -rni fake superinfer/ --include=*.py | wc -l`: 0.
  - `tests/mpk/test_wire.py` covers each new kind's header, TaskType, native branch, layer method and registrar. The registrar test drives every plan op through a recording PersistentKernel. It checks that each layer method gets the plan's shapes, and gets the producer tensors of the right source layer.

## Never run (needs an SM90 node)

- **`tests/mpk/test_glue6_fe_device.py` on Hopper.** The same command on an H200; the fixture builds the harness for sm_90a there.
- **Any of the five tasks inside a persistent kernel.** Only the `--glue` probe registers them. The full plan does not register yet; see below.
- **Speed.** Every task is a single SIMT block, and none has been timed.

## Still between this and a full-plan launch (found, not changed)

1. **The split counts every row.**
   - `v41_sparse_mla_split` assumed every row is valid (its header said so).
   - Until the window holds 128 positions and the top-k holds 512 compressed tokens, the gather writes zero rows for the missing ones. Each zero row got softmax weight.
   - `index_topk`'s `num_valid` was the plan's static final count, so early steps could also pick empty compressed slots. Fixed (patch 0017): each row keeps `min(plan count, (p_t + 1) / ratio)` positions at run time.
   - Fixed for the split (patch 0016): the gather writes a per-row valid mask, and the split skips the rows it marks 0. `python -m superinfer.mpk.adapters.mirage.attn_device_check` measures it on a card against the CPU runtime.
2. **Nothing fills the cos/sin tables.** Four of the new registrars, like `attn_inverse_rope`, read `weights[(op.index, "cos"/"sin")]`, and no wiring path fills them yet. `wire_plan` would refuse at the first such op with "weight cos was not loaded".
3. **The full plan stops at a pre-existing linear grid rule.**
   - Registering the 4-layer plan on CPU stops at layer 0's `q_b_proj`: `no linear task count divides 32768 output columns` (`wire._linear_tasks`). This happens before any front-end task.
   - The probe was `/tmp/glue6fe/fullplan.py` (not committed). Relaxing the grid only in the probe made native `register_task` segfault inside a linear layer.
   - `index_weights_proj` (32 columns) has the same grid problem.
4. **A task-graph rule the full plan may hit.**
   - Mirage refuses a layer that is both a join producer and a fork producer (`build_annotated_graph` case 3). The `--glue` probe hit it when one ring fed two gathers, so the probe gives each gather its own ring.
   - In the plan, `index_topk`'s `out` and `kv_compress`'s `kv_cache_c` feed the gathers of several layers. That is the same shape. Unverified until item 3 is past.
5. **C2 projection precision.** It is fp32-output in DeepInfer but BF16 here. This was already a blocker on `kv_compress_proj`.

## Files under `superinfer/mpk/adapters/mirage/`

These are the files the task's goal names, and nothing else under that directory:
- the five headers plus `v41_kv_common_hopper.cuh`;
- the TaskType enum copy in `runtime_header.h`;
- the `task_header.cuh` includes;
- five `PersistentKernel.v41_*_layer` methods;
- in `wire.py`: GLUE_KERNELS, the registrars, uint8 in `_PK_DTYPES`, the `rms_norm_eps` plan check, and the `--glue` probe.

Outside that directory: `scripts/mirage-native-patches/0002-*.patch`, `deepseek_v4_1.py` (`rms_norm_eps` in `plan.derived` and the blocker wording), and the tests. `bind.py`, the rest of `runtime/`, and `deepinfer/` were not touched.
