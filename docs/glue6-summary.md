# GLUE6 summary: the six glue kernels blocking the V4.1 MPK run

Branch `glue6`, from `41ca5d3`. Not pushed, not merged. Brief: `docs/archive/brief-glue6.md`.

## Result

- **Every task exists.** Each of the six glue kinds now has an SM90 task end to end:
  - a header under `superinfer/mpk/runtime/tasks/hopper/`;
  - a TaskType (165-170);
  - a native `graph.cc` / `task_register.cc` / `runtime.cc` branch (`scripts/mirage-native-patches/0001-v41-sm90-glue-tasks.patch`, which `scripts/build-mirage-native.sh` applies);
  - a `PersistentKernel.v41_*_layer` method;
  - a `wire.REGISTRARS` function.
- **Coverage.** `len(wire.REGISTRARS)` went from 12 to **18**. `wire --coverage` counts **841 of 841** ops mapped, up from 605.
- **The full plan still does not wire.** `resolve` refuses it at its first gap, which is now in the plan, not in the runtime (see "Plan gaps").
- **The brief's table was stale.** `moe_combine` was already mapped to `moe_mul_sum_add_sm100` before this branch, so the real gap was 6 kinds and 236 ops, not 7 and 276.

| kernel (ops) | covered | task name / header (lines) | layout it assumes |
|---|---|---|---|
| router_topk (40) | yes | `v41_router_topk_sm90`, `v41_router_topk_hopper.cuh` (158) | Reads bf16 logits [rows, ≥E] and an fp32 bias [E]. Writes fp32 weights [rows, k], int32 routing [E, rows] (slot+1), and an int32 active list [E+1] in ascending order with the count last. This is the ABI that `moe_w13/w2_linear_sm90` and `moe_mul_sum_add` read. One task. |
| attn_inverse_rope (40) | yes | `v41_inverse_rope_sm90`, `v41_inverse_rope_hopper.cuh` (89) | bf16 [rows, heads·head_dim]. Conjugate interleaved rotation of the last `rotary_dim` lanes of each head. cos/sin are [max_pos, rotary_dim/2] in fp32 or bf16. Position = kv_len − num_tokens + t, read from the paged-KV metadata of request 0. grid.x splits the heads. |
| attend_split (40) | yes | `v41_sparse_mla_split_sm90`, `v41_sparse_mla_hopper.cuh` (183, shared) | q is bf16 [1, H, D]. Rows are bf16 [1, W, D], already dequantized and gathered, and all valid (the plan's static width). One task per tile of W/splits rows. Writes an fp32 normalised partial [1, S, H, D] and an fp32 LSE [1, S, H] side buffer. Stages a 64 KB tile in shared memory. |
| attend_merge (40) | yes | `v41_sparse_mla_merge_sm90`, same header | LSE merge with an optional fp32 per-head sink. Writes bf16 [1, H·D]. grid.x splits the heads. |
| index_logits (38) | yes | `v41_index_logits_sm90`, `v41_index_hopper.cuh` (213, shared) | E4M3 q [1, IH, ID], fp32 head weights [1, IH], E4M3 k [P, PS, ID] in logical page order, fp32 k_scale [P, PS]. Writes bf16 logits [1, P·PS]. One task per page; 49.5 KB of shared memory. |
| index_topk (38) | yes | `v41_index_topk_sm90`, same header | bf16 logits [B, N], of which the first `num_valid` are valid. Writes int32 logical positions [B, k] in highest-first order, ties going to the lower position, padded with −1. It is an exact radix select, not an approximation. |
| moe_combine (40) | yes, already before GLUE6 | `moe_mul_sum_add_sm100` | Reads fp32 `topk_weight`, which the new router now writes. |

All six tasks are SIMT CUDA: warp shuffles, `__syncthreads`, and shared memory. They use no wgmma and no TMA, so the same code runs on SM80+ as well. They are written for correctness first. **Their speed on an H200 is unmeasured.**

### Why three attention kernels and not a collapse into `paged_attention_hopper`

The owner asked whether these three could collapse into the registered `paged_attention_hopper`. They cannot; the reasons are recorded in the `wire.py` notes:

- **Sink and window are SM100-only.** Both run only at cc 100 (`persistent_kernel.py:1426`; native `task_register.cc:1345`, `:1348`), and V4.1 needs per-head sinks.
- **It cannot gather top-k rows.** The Hopper kernel static_asserts `PAGE_SIZE % 64 == 0` (`multitoken_paged_attention_hopper.cuh:80`, `:276`), so a page-size-1 table cannot gather the 512 top-k rows.
- **Wrong rotation.** It applies forward RoPE to Q/K (`:532`, `:552`), not the conjugate rotation of the output.

`router_topk` reuses the existing scalar router pattern (`glm_moe_router_sm100.cuh`). Only the score changes (sigmoid → √softplus); it needed no new reduction mode.

## Evidence

- **Maths on a device (not an H200).** `SUPERINFER_RUN_GPU=1 PYTHONPATH=$PWD:~/sglang-venv/lib/python3.12/site-packages .venv/bin/python -m pytest -q tests/mpk/test_glue6_device.py` gives **26 passed** on the local RTX 4070 Ti SUPER (SM89), at 128 and 256 threads. Each test compares against the numpy references:
  - router vs `v41_moe.route_tokens`;
  - split + merge vs `v41_attention._ref_attend_topk` and `attend_topk`, with and without the sink;
  - logits vs `_index_logits`;
  - top-k vs `_ordered_topk`, including ties and −0/+0;
  - logits → top-k end to end vs `index_topk`;
  - inverse RoPE vs a complex-multiply reference.
  - Five deliberate mutations (rope sign, tie order, bias dropped, scale off by 1%, sink dropped) each failed 4-6 tests.
- **Native codegen and nvcc sm_90a, no GPU.**
  - The build is `CUDA_HOME=<cuda 12.8> BUILD_ROOT=~/.cache/superinfer/glue6-native HOST_CXX=g++-14 HOST_CC=gcc-14 scripts/build-mirage-native.sh`. It applies the patch and builds core.so; a second run rebuilds nothing.
  - The proof is `NVCC_CCBIN=g++-14 PATH=$CUDA_HOME/bin:$PATH LD_LIBRARY_PATH=$CUDA_HOME/lib PYTHONPATH=/tmp/mpknative-z3 python -m superinfer.mpk.builders.wire --compile-only <syn4> --target-cc 90 --num-sms 132 --tokens 8 --glue`.
  - Result: `COMPILE-ONLY PASS` in 25 s. `test_rank0.cu` has 517 lines and instantiates all six impls (lines 251-299). The `.so` is 1013856 bytes.
  - Without `--glue`, B0 is unchanged: 411 lines and 821296 bytes, as in docs/boot-execution.md.
- **CPU tests.** `.venv/bin/python -m pytest -q tests` gives **93 passed, 47 skipped**: the skipped tests are the GPU-marked ones, here plus the earlier ones. `tests/mpk/test_wire.py` now checks, for each glue kind:
  - the header and its include;
  - the TaskType, in both the copied enum and the patch's enum;
  - the native branch and register function;
  - the `runtime.cc` name;
  - the layer method.

## Plan gaps (why `resolve` still refuses the full plan)

`wire --coverage` prints:

`{"ops": 841, "wired": 841, "unwired": {}, "plan_gaps": {"attend_merge": 40, "router_topk": 40, "index_logits": 38}, "refused": "MPK wiring: op attend_split#5 (layer 0) kernel v41_sparse_mla_split_sm90 input rows has no producer earlier in the plan"}`

`resolve` refuses on the CPU, before any upload, at the first of these. All of them are builder (`deepseek_v4_1.py` / `v41_attention.plan_sparse_mla_decode`) work, which is outside this brief:

1. **No producers.** `attend_split.rows` (the gathered, dequantized top-k + window rows), `index_logits.k` (the index-K pages) and `index_topk.candidates` have no producer. The logits op writes `out`, not `candidates`.
2. **`index_logits.q` resolves to the wrong tensor.** It resolves by name to the attention query that `q_b_proj` writes (1, 32768) bf16, not to an E4M3 index query (1, 32, 128). `resolve` now refuses any same-named tensor of a different size.
3. **`index_logits` lacks operands.** It has no head-weights input and no `k_scale` input.
4. **`router_topk` lacks the scale.** `plan.derived` has no `routed_scaling_factor`; `derive_dims` carries dimensions only.
5. **`attend_merge` lacks the sink.** It has no `attn_sink` weight, and V4.1 has per-head sinks.
6. **The tables are not supplied.** The `attn_inverse_rope` cos/sin tables, like the paged-attention ones, are expected in `weights[(op.index, "cos"/"sin")]`, and nothing fills them yet. They are V4.1's interleaved per-frequency tables with YaRN and the per-layer theta folded in; compressed layers use `compress_rope_theta`.

## Needs a device (commands recorded, not run)

- **On an SM90 node:** `SUPERINFER_RUN_GPU=1 pytest -q tests/mpk/test_glue6_device.py`. The fixture compiles the harness for `sm_90a` there. This is the first run of these tasks on Hopper.
- **Inside the persistent kernel:** none of the six tasks has been launched in the megakernel. That needs the plan gaps closed first, then `wire_plan` on a plan containing them.
- **Speed:** time each task in the megakernel profiler. The split's per-task cost (64 rows × 64 heads × 512, SIMT) is the likely hot spot; wgmma is the follow-up if it matters.

## Other things found on the way (not changed)

- **Wrong activation for V4.1.** V4.1 has `swiglu_limit: 10.0`. The wired `silu_mul` / `moe_silu_mul` are plain SiLU·up, not V4.1's clamped SwiGLU (`v41_moe_tasks.cuh` `v41_swiglu`).
- **Wrong norm epsilon.** `rmsnorm_hopper` codegen hardcodes `eps = 1e-6` (native `task_register.cc:1584`); V4.1 has `rms_norm_eps: 1e-20`.
- **Upstream bug.** Native `runtime.cc:338` has `(TASK_PAGED_ATTENTION_SPLIT_KV_MERGE_SM100) ||` with no `task_type ==`, so every task gets `request_id = bid.x`. The GLUE6 tasks do not read `request_id`.
- **Stale docs and labels.** These still describe the six kinds as having no task: `docs/CHANGE-REQUESTS.md` CR-WIRE-*, `docs/mpk-v41-run.md` (236 unwired ops), `deepseek_v4_1.SM90_ABSENT` blockers, and `v41_attention._device_tasks()`. The planning labels `v41_attention.SM90_TASKS` correspond to `v41_index_logits_sm90`, `v41_index_topk_sm90`, `v41_sparse_mla_split_sm90` and `v41_sparse_mla_merge_sm90`.

## Files touched beyond `wire.py`, the tests and `tasks/hopper/`

The lead's bar for "covered" (native branch, TaskType, layer method) required these:

- the TaskType enum and `task_header.cuh` includes;
- `persistent_kernel.py` (layer methods only; not `bind.py`);
- `scripts/build-mirage-native.sh` (applies the numbered patches, stamped so it stays idempotent);
- `scripts/mirage-native-patches/0001-v41-sm90-glue-tasks.patch`.

`deepinfer/` was not touched.

## Follow-up after the lead3 merge (lead's T1 rule: an op runs, or has a written reason)

**Fixed in the builder:**
- `plan.derived["routed_scaling_factor"]` is now set (1.5 for V4.1).
- `attend_merge` carries an `attn_sink` (heads,) weight. It maps to checkpoint `{p}.attn.attn_sink` and is kept fp32.
- `index_topk` reads index_logits' output as its candidates (`wire._DERIVED_INPUTS`). With page_size ≤ index_topk, every token of a page is a candidate.
- The stale "no SM90 task" blockers are reworded in port vocabulary.

**Left with a one-line reason in `wire.plan_gaps`:** both remaining gaps are the KV path the plan does not model.
- `attend_split` × 40: no op writes, compresses or gathers the top-k + window rows.
- `index_logits` × 38: no index-query projection, no index-key producer, no head weights, no key scales.

`wire --coverage` now: `{"ops": 841, "wired": 841, "unwired": {}, "plan_gaps": {"attend_split": 40, "index_logits": 38}, "refused": "MPK wiring: op attend_split#5 (layer 0) kernel v41_sparse_mla_split_sm90: input rows has no producer earlier in the plan: the plan has no op that writes the KV cache, compresses it, or gathers the top-k + window rows (dequantized FP8 records) the split attends over (78 plan ops with a gap)"}`

That is 841 of 841 ops mapped and 763 of 841 with no gap. `resolve` still refuses the full plan at `attend_split#5`, with the reason.
