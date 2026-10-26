# Task 1 — the packed operand path: the released checkpoint loads onto SM90 tasks

8card-design task 1 (`docs/reports/8card-design.md` §6, branch `lead3`): an SM90 FP8 linear that takes the release's
32×32 UE8M0 block scales, and an FP4 MoE with row-32 scales. Acceptance:
- per op, the device output equals deepinfer `dequantize_checkpoint_weight` followed by a BF16 GEMM, at BF16-ulp
  tolerance;
- `adapters/mirage/bind.py` no longer refuses a packed weight;
- `weights.py` accepts the release dtypes.

No GPU was rented. The numerics ran on the local RTX 4070 Ti SUPER (SM 8.9), and the H200 build ran as an sm_90a
compile-only.

## What was built

| piece | where |
|---|---|
| two SIMT task impls: `v41_linear_packed_hopper_impl` (FP8 or FP4 weight, BF16 activations, optional residual epilogue), `v41_moe_packed_hopper_impl` (routed experts, W13 or W2 input layout) | `superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_packed_linear_hopper.cuh` |
| native registration: TaskType 176/177, graph.cc branches, codegen, and `expert_offset = bid.x` for the MoE task | `scripts/mirage-native-patches/0004-v41-sm90-packed-operand-tasks.patch` |
| layer methods, with the operand contract checked in Python (the native core is a Release build, so its `assert()`s are compiled out; a wrong scale width registers silently there) | `persistent_kernel.py` `v41_linear_packed_layer`, `v41_moe_packed_layer`, `_v41_packed_operand` |
| registrars: `_linear`, `_linear_residual`, `_moe_w13`, `_moe_w2` take the packed task when `fuse_weights` kept the weight packed; o_group slices split codes and scales as the BF16 path splits rows; the shared gate/up codes and scales are interleaved per silu task by the same native shuffle as the BF16 rows | `wire.py` `_Wiring.packed`, `_linear_packed`, `_moe_packed`, `PACKED_KERNELS` |
| map-time: a checkpoint whose `quantization_config` is the release's (fp8, UE8M0, 32×32) maps packed by default; `release_index()` is a header-only index of the release (from `tensors.tsv`) | `weights.py` `releases_packed`, `map_parameters`, `release_index` |
| bind: refuses only a packed weight whose op has no packed task; the HBM check counts bytes as stored, not the 1102.93 GB BF16 widening; packed codes and scales upload as uint8 | `adapters/mirage/bind.py` `packed_refusal`, `device_weight_bytes`, `MirageRuntime.load_weight` |

## Design decisions

- **Weight-only dequantisation; activations stay BF16.** The acceptance is "equals dequantise + BF16 GEMM", which
  FP8 activations would break. At decode batch 1 the step is weight-bandwidth bound, and activations are KBs per step.
  An A8 path (FP8 activations into FP8 wgmma) would be a separate change with its own, lossy, acceptance.
- **Scales per row.** The tasks read one UE8M0 byte per row and per 32 values. The FP4 experts are stored that way.
  The FP8 32×32 grid is expanded at bind time (`PackedWeight.row_scales`): each block's byte is copied to its 32 rows.
  The expansion is **lossless** (the same exponent) and costs K/32 bytes per row, 1/32 of the codes, about 0.2 GiB
  over all dense FP8 weights. A task split or the gate/up interleave can then cut rows anywhere: the shared expert's
  48-row silu chunks do not fall on 32-row blocks.
- **No requantisation.** Mirage's FP8 tasks (128-column float32 scales, `persistent_kernel.py` `linear_fp8_layer`,
  `moe_w13_fp8_layer`) are SM100-only, so the 8-card design's interim "requantise to 128-block f32" would have no
  SM90 consumer. It is not used. Had it been used, it would have been **lossy**: wherever the 32-blocks inside one
  128-block have different exponents, the smaller blocks lose low mantissa bits to the shared scale
  (deepinfer `quantize_sm90_weight`, `requantize_engram_rows` say the same).
- **SIMT, not wgmma.** Each warp computes one output row and each lane one 32-value group, with 16-byte loads. This
  can be checked on any SM89+ card, which a TMA/wgmma kernel cannot. Its bandwidth on an H200 is unmeasured: that is
  η, design task 7.

## The proofs

1. **Device numerics (SM89).**
   `SUPERINFER_RUN_GPU=1 pytest -s tests/mpk/test_packed_device.py` gives `17 passed in 167.77s`. The reference is
   deepinfer `dequantize_checkpoint_weight`, widened to BF16, then a cuBLAS BF16 GEMM. The bound is one BF16 ulp of
   the result, plus 2^-24·√K·Σ|x·w| for FP32 summation order. The second term only matters under cancellation: one
   W13 row at K = 5120 has Σ|x·w| = 5939 and an exact value of −0.0015, and there two FP32 orders differ by
   1.4e-5 (2 ulps of the result, 2.3e-9 of the terms).

   | variant | shape | bit-equal to cuBLAS | worst / bound |
   |---|---|---:|---:|
   | 0 q_a_kv FP8 | 1792×5120 | 0.9994 | 0.41 |
   | 1 q_b FP8 on the q_a view (row stride 1792) | 32768×1280 | 0.9999 | 1.00 |
   | 2 wo_b FP8 + residual | 5120×8192 | 0.9996 | 0.33 |
   | 3 shared w2 FP8, batch 4 + residual | 5120×2304 | 0.9994 | 0.64 |
   | 4 FP4 dense, batch 2 | 4608×5120 | 0.9989 | 0.99 |

   The MoE checks use 16 FP4 experts at the release shapes (W13 4608×5120, W2 5120×2304), top-6, batch 1 and 3, a
   shuffled active list, and an expert stride of 5 or 4. Each is run with 128 and 256 threads, and every routed
   slot passes. A shard with no routed token completes and writes nothing (task 5's kernel half).
2. **Native build with 0001–0004.**
   `CUDA_HOME=~/.cache/superinfer/cuda-12.8 scripts/build-mirage-native.sh` reset the source and printed
   `applied ... 0004-v41-sm90-packed-operand-tasks.patch`. It built
   `core.cpython-312-x86_64-linux-gnu.so (CUDA 12.8)`.
3. **sm_90a megakernel.**
   `python -m superinfer.mpk.adapters.mirage.wire --compile-only ~/.cache/superinfer/glue6-syn4 --glue --target-cc 90 --num-sms 132`
   printed `kernel::v41_linear_packed_hopper_impl at line 499`, `kernel::v41_moe_packed_hopper_impl at line 517`
   and `COMPILE-ONLY PASS`. The probe registers q_a_kv and wo_b + residual on E4M3, and the routed w13 → w2 on
   E2M1 reading the router's routing and mask, all at release widths.
4. **Release plan registration.**
   `wire --register-only tests/server/models/checkpoints/deepseek_v4_1/config.json --packed --tokens 256` printed
   `46408 packed checkpoint tensors, 328 packed plan weights` and `REGISTER-ONLY PASS: 901 of 901 ops registered`.
   Without `--packed` (all BF16) it also gives 901 of 901.
5. **map_parameters on the release.**
   `map_parameters(release_index(), plan)` maps 46,408 tensors packed, with 0 unmapped ops and 277.68 GiB resident.
   It raises only with `packed_weights=False`.
6. **CPU suite.**
   `scripts/gate.sh` gives 190 passed, 90 skipped, and the three synthetic smokes PASS.
   `test_wire.py::test_every_weight_the_release_keeps_packed_registers_through_a_packed_task` drives every packed
   op of the release plan through its registrar. That is 528 packed linear calls and 80 packed MoE calls, and no
   BF16 task reads a packed weight.

## Not proven here

- Nothing has run on an H200. The sm_90a build compiles, and the SIMT numerics are architecture-independent. But the
  task inside the persistent kernel (task dependencies, the runtime's pointer offsets for a `(-1, 1, -1)` map on a
  uint8 tensor) is first exercised by the single-card smoke (G6).
- Throughput: unknown until η is measured (design task 7).
- Engram tables (188.83 GiB, layers 1 and 14) are still not emitted by the plan (`_UNMODELED`).
