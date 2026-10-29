# SM90 persistent MoE layer

Superseded 2026-10-29 by [LAYER_PATH.md](LAYER_PATH.md): on SM90 the layer now runs
through the dock (#460) and `AllReduceMHC` (#464), and one launch would save at most
about 0.5% of the step on top of that path (MODEL there, from measured gaps).

Status: full-layer design, 2026-10-29. Initial peer protocol helpers and a
single-GPU simulator are described in [PEER_PROTOCOL.md](PEER_PROTOCOL.md).
No complete layer kernel, serving switch, H200 correctness result, or speedup
is claimed here. The baseline is the pinned vLLM import in
`superinfer/pins.yaml`; the implementation will live in this directory, not in
`third_party/`. Build against the pinned image's torch/CUDA, not a replacement
package installed on the host.

## Contract and boundary

One CUDA launch per backbone MoE layer **per TP rank**, replacing routing,
shared and routed experts, local combine, and the MoE TP all-reduce. Initial
scope: SM90 H200, TP4 on one fully peer-connected NVLink node, DP1, PP1, no EP,
no sequence parallel, text routing, no EPLB, no overlapping microbatches.
Decode rows are replicated across ranks; intermediate channels are TP-sharded.

- Input: contiguous BF16 `x[M,5120]`, already normalized by the FFN mHC seam;
  initially `M=1..6`, then the same contract through `M=48` including graph
  padding. No assumption that six rows select the same experts.
- Model: 384 routed experts, top-6, one shared expert, intermediate width 2304
  globally / 576 logically per rank. Gate BF16 `[384,5120]`, correction bias
  FP32 `[384]`, sqrt-softplus, normalized weights times 1.5, SwiGLU limit 10.
  These are checkpoint/config facts, not benchmark measurements.
- Output: contiguous BF16 `[M,5120]`, replicated and **already TP-reduced**.
  Residual/mHC coefficients are neither consumed nor changed by this kernel.
- Peer reduction contract: convert each rank's BF16 local combined result to
  FP32, sum ranks 0,1,2,3 in that order, round once to BF16. This specifies our
  exact arithmetic; it is not a claim of bitwise identity to FlashInfer's
  internal reduction order. Compare to stock vLLM and report error separately.

The docking point is `DeepseekV4DecoderLayer.forward`, immediately after
`mhc_shifted_post_pre(... hc_ffn_fn ..., norm_weight=ffn_norm.weight)` and in
place of `self.ffn(x, input_ids, mega_gate_metadata)`
(`vllm/models/deepseek_v41/nvidia/model.py:599-625`). Do not call the stock
runner's final all-reduce on our already reduced output. The next layer's
attention mHC seam, Engram handling, decoder replay, and final model mHC stay
stock. Unsupported inputs take the complete stock path, not a mixture of the
two reductions.

Agreed with `si-attn` on 2026-10-29: its initial attention replacement also
returns a reduced BF16 tensor, so the stock intervening FFN seam stays intact.
A later, separately validated phase may transfer ownership of attention-output
reduction **and the FFN seam** to this kernel: attention publishes unreduced
`wo_b` partials, and our input additionally includes the residual and carried
mHC mixes. That phase needs a shared peer-buffer/epoch ABI and is not part of
the initial MoE replacement.

## Actual H200 reference chain

Useful source anchors (relative to the repository root):

| Operation | Owner / source | GPU work and boundary |
| --- | --- | --- |
| Attention output TP sum | `DeepseekV4Attention` / `wo_b`; `nvidia/model.py:327-337` | `wo_b.reduce_results` remains true on this H200 configuration. Its all-reduce precedes the FFN seam and is **not** removed by this first MoE kernel. |
| FFN mHC seam | `nvidia/ops/mhc.py:191-318`, `model_executor/kernels/mhc/tilelang.py` | Shifted post/pre and FFN RMSNorm produce the BF16 input; remain outside our timing/replacement boundary. |
| MoE wrapper | `models/deepseek_v41/nvidia/model.py:125-152`, `models/deepseek_v4/nvidia/model.py:661-795,873-912,996-1004` | `DeepseekV4MoE` uses `FusedMoEFactory`, not native MegaMoE; V4.1 sets `num_hash_layers=0`. |
| Router linear | `model_executor/layers/fused_moe/router/gate_linear.py` | BF16 input/weight, FP32 logits. Eligible small-M path is CuTe DSL `ll_bf16_gemm` (M <= 16); otherwise the BF16-to-FP32 cuBLAS path. Exact selected kernel needs the trace. |
| Route | `fused_moe/router/fused_topk_bias_router.py:173-199`, `router/dsv4_topk.py` | For contiguous FP32 logits/bias, 384 experts and top-6, dispatches Triton `_dsv4_topk_kernel`, not the generic `topk_hash_softplus_sqrt` CUDA fallback. |
| Shared branch | `models/deepseek_v4/nvidia/model.py:133-190,776-790`, `fused_moe/runner/shared_experts.py` | TP-sharded `gate_up_proj`, `SiluAndMulWithClamp`, `down_proj` with reduction disabled; optional stream overlap with routed branch. |
| Indexed scheduling | `fused_moe/experts/fused_humming_moe.py:688-758` | `moe_align_block_size`; a second alignment if W13 and W2 select different M-block sizes. This is device routing metadata work, not a GEMM. |
| Routed W13 | `HummingIndexedExperts.apply`, same file:760-820 | Input processing as selected by loaded config; indexed Humming GEMM, logical gate/up output BF16 `[M*6,1152]`. |
| Routed activation | same file:822-828; `quantization/utils/humming/activation.py:20-25,99-101` | Humming `process_input` runs clamped binary-split SiLU/multiply. Physical padded channels are layout-dependent. Logical output BF16 `[M*6,576]`. |
| Routed W2 | same file:830-838 | Indexed Humming GEMM returns **unweighted** BF16 expert outputs `[M*6,5120]`. |
| Top-k combine | same file:847-854; `fused_moe/moe_fused_mul_sum.py:65-73` | Triton `moe_fused_mul_sum_kernel`: FP32 multiply/accumulate in top-k slot order, store BF16 `[M,5120]`. Finalize delegate is a no-op, not a second reduction. |
| Shared addition / TP sum | `fused_moe/runner/moe_runner.py:750-795,482-515` | Add shared + routed BF16 outputs, yielding BF16 local output, then `tensor_model_parallel_all_reduce` once. |
| Next mHC seam | `models/deepseek_v41/nvidia/model.py:565-584` | Consumes the already reduced FFN output; stays outside this kernel. |

Paths abbreviated as `nvidia/...` above are under
`vllm/models/deepseek_v41/`; other table paths are under `vllm/`.

**Do not import the SM100 chain into this design.**
`supports_mhc_overlap` in `nvidia/ops/mhc.py:44-55` requires device family 100;
`nvidia/model.py:696-701` requires that overlap stream before enabling fused
all-reduce+mHC. `nvidia/ops/mega_mhc.py` is also SM100-gated. H200 therefore
uses the separate TileLang seam, not CuTe `AllReduceMHC` or deferred TRTLLM
MoE finalization. The CuTe implementation is a peer-memory reference only.

Baseline evidence: `/data/tmp/ix/ours/serve.log:38,46,49,143,145,310` records
FlashInfer-first TP dispatch, Humming MXFP8 selection, HUMMING MXFP4 selection,
an Emulation MXFP8 selection, `HummingIndexedExperts`, and FlashInfer norm
fusion workspace `backend=mnnvl`. Workspace initialization alone does not
prove each collective selected that backend. The reference TP call goes
through `CudaCommunicator` dispatch; its FlashInfer path invokes
`flashinfer_comm.allreduce_fusion` with `AllReduceFusionPattern.kAllReduce`
(`distributed/device_communicators/flashinfer_all_reduce.py:522-538`).

Launch inventory above is source-level, **not a measured launch count**.
Alignment, input processing, split-K GEMM reductions, shared-expert linears,
and all-reduce can each involve backend-dependent launches. The coordinator's
baseline nsys trace must identify actual symbol names, stream overlap, counts
and durations at each M. Do not sum overlapping durations as elapsed layer
latency. No speedup target can be justified from Python call counts alone.

### Numeric and layout requirements

Routing follows the selected CUDA Triton implementation: score
`sqrt(log(1+exp(logit)))`, with the `logit > 20` softplus shortcut; bias affects
selection only. Select six maxima in order, breaking equal values by lower
expert ID, with the source's NaN handling. Normalize the **unbiased** selected
scores with its zero-sum guard and FP32 reduction behavior, then multiply by
1.5. Gate accumulation differences that change selected IDs are failures, not
harmless output tolerance. Preserve slot order even when scheduling by expert.

Routed W4A16 consumes BF16 activations on the pinned H200 configuration;
software-dequantized MXFP4 weights are not native SM100 FP4 tensor operations.
The source chain is `models/deepseek_v41/quant_config.py:261` (no activation
key), `fused_moe/oracle/mxfp4.py:1547-1558` (no input schema absent an override),
then `quantization/utils/humming/moe.py:570-582` (empty input schema).
`quantization/utils/humming/moe.py:411-412` pads N to multiples of 256 and K to
multiples of 128: W13 N 1152 to 1280, W2 K 576 to 640. The pinned Humming
`transform.py` supplies BF16 from parameter dtype when a_dtype is unset.
Treat logical dimensions separately from physical padded strides;
never infer the gate/up split by dividing an arbitrary packed buffer in half.
The loaded descriptor is authoritative. MEASURED configuration selection on
H200 (`/data/tmp/ix/node2/humming_config.h200.json`, Humming 0.1.17) uses WGMMA:
at 36 token/slot rows, W13 selects 8x128x128, four stages, three CTAs/SM;
W2 selects 8x256x128, four stages, two CTAs/SM; neither uses stream-K there.
This is configuration evidence, not measured latency. The earlier fake-H200
heuristic's mma.sync claim is withdrawn: it accidentally queried the local
RTX 4070 Ti. See `si-gemm` PR #425 for the corrected source/config analysis.

Preserve these observable rounding boundaries:

1. W13 FP32 accumulation -> BF16 gate/up.
2. `g = min(gate,10)`, `u = clamp(up,-10,10)`,
   `g / (1+exp(-g)) * u` -> BF16 activation. There is no lower clamp on gate.
3. W2 accumulation -> BF16 per token/slot output **before routing weight**.
4. FP32 weighted sum in slot order -> BF16 routed output.
5. Add BF16 shared output -> BF16 rank-local combined output.
6. Rank-order FP32 peer sum -> BF16 final output.

Do not accumulate shared and all routed slots together in FP32 and round only
once. Do not quantize routed activation to MXFP8 just because AMD mono does.
The shared expert is a distinct dense MXFP8 path: inspect both loaded linears'
actual kernel/config, packing and input processing in the image. The log's
Humming and Emulation announcements do not identify each shared projection.
`kernels/linear/mxfp8/humming.py` supplies an MXFP8 input schema; the emulation
path can dequantize weights at load time and use BF16 linear. The implementation
must reproduce the selected shared path or refuse that configuration. Shared
work is owned by `si-moe`, not assumed to be an MXFP4 routed expert.

## Persistent task plan

Target H200 has 132 SMs. Start with a cooperative grid of 132 resident CTAs;
block size and dynamic shared memory come from the accepted GEMM descriptor,
not a guessed universal block size. Check the final linked kernel's occupancy
(including router/shared stages), cooperative-launch support, registers, spill
traffic and shared memory. Require the entire grid to fit concurrently; CUDA
does not promise one CTA is physically assigned to each SM. If it cannot fit,
use a validated smaller resident grid or decline the optimized path. Do not
spin in an oversubscribed ordinary grid hoping producer CTAs will be scheduled.

Each stage has a bounded task table. CTA b executes b, b+grid_size, ...;
all CTAs, including idle ones, participate in cooperative stage barriers.
Initial implementation uses full stage barriers, then may pipeline only
already proven earlier-stage dependencies. Table rows grouping multiple
operations are split into barrier-separated substages when one consumes
another's output (gate split reduction before routing, input processing before
a shared GEMM, and bucket construction after all routing rows). No runtime
device allocation, CUDA dynamic parallelism, Python callback or host task
scheduler.

| Stage | Task and ownership | Published output |
| --- | --- | --- |
| Begin | CTA 0 reads the device epoch; uniform grid rendezvous. Reuse safety comes from the previous launch's boundary. | Current epoch, fixed workspace views. |
| Gate / shared front | Gate tasks cover `(row group, expert-logit tile[, K split])`; independent shared input processing and shared W13 tasks can share this stage where dependencies allow. | FP32 gate partials/logits; BF16 shared gate/up. |
| Route / shared middle | Complete any fixed-order gate split reduction; one route task per row; build device expert buckets preserving `(token,slot)` identity. Shared clamp/activation and any required input processing. | IDs/weights `[M,6]`, expert-row ranges, BF16 shared intermediate. |
| W13 | One task per `(expert,row group,N tile[,K split])` via `run_w13`; empty buckets have no valid work. | BF16 routed gate/up after optional fixed-order split reduction. |
| Activation | Paired gate/up tile task, `run_act`; whole group available before any quantized shared operation that needs its amax. | BF16 routed intermediate, padded tail initialized according to descriptor. |
| W2 / shared down | `run_w2` by `(expert,row group,output tile[,K split])`; shared down projection is independent work. | BF16 unweighted per-slot routed outputs and BF16 shared output. |
| Combine / push | `(token,8-column chunk)` owns all six slots, then shared addition with the rounding above; no unordered floating atomics. Sanitize and multicast-store the chunk. | BF16 rank-local chunk in every rank's Lamport buffer `e mod 3`. |
| Clear / peer reduce | Any CTA clears buffer `(e-1) mod 3` over the previous chunk count; chunk owners poll local buffer `e mod 3` and sum ranks 0..3 in order. | Final BF16 output on each rank. |
| End | CTA 0 advances the epoch and stores the chunk count. The kernel boundary is the reuse guard. | Next epoch, previous chunk count. |

Expert bucketing groups repeated expert IDs to reuse weights, but row count is
device data; no host `.item()` or route-dependent launch count. Allocate for
worst-case `6*M` distinct token/slot entries and up to `min(384,6*M)` active
experts. W13/W2 split-K, if needed, gets explicit producer and reduction stages:
a callable must not wait for a sibling CTA while holding work that sibling needs.

## Expert plug point agreed with si-gemm

Scheduling contract agreed by both workers on 2026-10-29, not a performance
approval. Conceptual device-callable interface (not yet a C++ header):

```text
run_w13(task, weight_views, tensor_views, scratch)
run_act(task, tensor_views, scratch)
run_w2(task, weight_views, tensor_views, scratch)
```

- A task owns one resident CTA's `(expert,row_group,N_tile[,K_split])` work,
  with a stable mapping back to `(token,topk_slot)`. `run_act` owns paired
  gate/up channels rather than unrelated independent halves.
- Weight views are opaque, versioned descriptors: dtypes, scales, logical and
  padded dimensions, strides/layout, alignment, and TP shard identity. A custom
  repack is allowed **once at weight load**, with the original stock module
  retained as oracle. Humming's transformed bytes are not assumed row-major.
- Descriptors supply required threads, shared-memory size/alignment, register
  budget, tile extents, scratch capacity and split-K order. Numerical output
  rounding and logical layouts are as specified above.
- Callables perform no launches, grid barriers or polling. Drain outstanding
  WGMMA/cp.async/TMA work as applicable before returning or publishing data;
  the wrapper owns cross-task epoch flags and synchronization. The implementation
  may use mma.sync rather than WGMMA; the ABI does not choose the instruction.
- Optional split-K writes FP32 partials into uniquely owned scratch, with a
  fixed-order FP32 reduction before BF16 conversion. Routing weights stay out
  of W2. No unordered atomic accumulation into a shared BF16 output.
- Tile dimensions/instruction selection remain unresolved until `si-gemm`
  provides and validates the implementation descriptor. Standalone GEMM
  throughput does not prove the combined kernel's occupancy or speed.

Do not dock a slower expert GEMM just to obtain one launch. First require the
agreed real-shape cold-L2 comparison against pinned `HummingIndexedExperts`;
then validate the complete persistent layer against stock vLLM again.

### Related upstream work and reuse

The 2026-10-29 duplicate-work check found these relevant open upstream PRs:

- [vLLM #64061](https://github.com/vllm-project/vllm/pull/64061): DeepGEMM SM90
  FP8 x MXFP4 MegaMoE, depending on DeepGEMM #44. Candidate reuse: SM90
  software-dequantization/layout transforms, scale packing, small-M tiling and
  resident scheduling. Its described integration uses EP/DP, quantizes
  activations to FP8 and leaves the router outside the expert megakernel.
- [vLLM #64289](https://github.com/vllm-project/vllm/pull/64289): FlashInfer
  SM90 MXFP4 MoE-EP, depending on FlashInfer #4843 and vLLM #62603. Candidate
  reuse: packed E2M1/E8M0 weight transport, gate/up interleaving and SM90
  grouped expert execution. Its described kernel uses FP8 activations and
  weights the activation before fc2, unlike the pinned W4A16 reference here.
- [vLLM #64364](https://github.com/vllm-project/vllm/pull/64364): opt-in TP4 c1
  specialized decode on GB300, stacked on #63921 and #61869. Its publishing
  GEMM/boundary protocol and separate routing/expert stages are additional
  references, but its SM100 target and stacked changes are not the pinned
  SM90 implementation.

These are research leads, not code incorporated into this design or measured
against our baseline. None is a drop-in for replicated TP4 rows, BF16
activation/rounding boundaries, fused routing/shared branch and rank-order TP
sum. Audit their actual device primitives and licenses before borrowing; do
not update the pinned runtime or substitute their published EP benchmarks for
our comparison. This deliverable is a design in `cklxx/superinfer`, not another
upstream SM90 MegaMoE enablement PR. The sibling `si-gemm` Humming analysis
(#425 in that repository) covers the expert baseline, not this layer protocol.

## In-kernel TP reduction and replay safety

Use **a dedicated allocation through the pinned FlashInfer MNNVL allocator**:
`McastGPUBuffer` -> CUDA-VMM `SymmDeviceMemory`, with `TorchDistBackend` for
handle exchange. This is the allocation chain in
`flashinfer/comm/trtllm_mnnvl_ar.py:154` and `comm/mnnvl.py:729` used by the
baseline one-shot collective. Retain the allocation/handles for graph lifetime
and obtain each peer's unicast pointer with `get_unicast_ptr`. Do not borrow the
serving communicator's live workspace, Lamport flags, or epoch counters.

This supersedes the initial proposed PyTorch symmetric-memory allocator:
`torch.distributed._symmetric_memory` is used by vLLM's separate
`custom_all_reduce.py::_init_mnnvl_buffer`, not by the pinned FlashInfer MNNVL
one-shot allocator. Both are peer-mapping mechanisms, but the physical test
must validate the mechanism the layer will actually use.

Data moves by **multicast store**; the arithmetic stays local. Each rank stores
each 16-byte BF16 chunk once to the allocation's multicast address, and NVSwitch
delivers it to every rank's copy. Each rank then sums the four copies itself in
FP32 rank order. Multicast reduction (`multimem.ld_reduce`) is not used, because
it would lose that order. If allocation or the multicast mapping fails, decline
before capture; there is no silent fallback with different synchronization.
No NCCL or FlashInfer collective launch is hidden inside the replacement.

This is the pinned FlashInfer MNNVL one-shot design
(`flashinfer/comm/trtllm_mnnvl_allreduce.cuh:915`), which stock vLLM runs for
this all-reduce on H200. `VLLM_ALLREDUCE_USE_FLASHINFER` defaults to 1, and
FlashInfer picks one-shot while `M*5120*4*2` bytes is at most 1 MiB, i.e.
M <= 25. Its sum is also FP32 from +0.0 over ranks 0..3, rounded once, so the
fused stage can be bitwise-equal to stock. It replaces the first pull protocol
(two slots, ready and consumed epochs, `peer_protocol.cuh`). That protocol
passed the physical check (#441) but measured 25–42 us per 5120-element epoch
against FlashInfer's 2.6 us (#445, #449). The cost was serial peer-load round
trips at 0.85 us each; FlashInfer has none on its critical path. The pull
protocol stays only as a test harness.

Per workspace, reserve three Lamport buffers
`[3][4 source ranks][M_capacity*5120/8]` of 16-byte chunks, plus a local epoch
word and the chunk count of the previous epoch. Fill the buffers with BF16 -0.0
once before capture; nothing is cleared between epochs except by step 2 below.
Epoch e uses buffer `e mod 3`. The sentinel -0.0 is also a payload value, so
producers store -0.0 as +0.0. The sum starts at +0.0 and +0.0 + (-0.0) = +0.0,
so the result is unchanged (FlashInfer's `sanitizeLamportPayload` does the
same). +0.0, infinities and NaNs never match the sentinel.

Epoch e:

1. **Push.** The thread that owns chunk `(row, 8-column group)` sanitizes its
   rank-local BF16 combined result and stores it to slot `rank` of buffer
   `e mod 3` through the multicast address.
2. **Clear.** This rank's CTAs reset buffer `(e-1) mod 3`, all four source
   slots, over the chunk count of epoch e-1, to -0.0. Any CTA may clear any
   chunk.
3. **Poll and reduce.** The owner reads the three remote slots of its local
   buffer `e mod 3` with 16-byte volatile loads until no lane is -0.0. It takes
   its own value from registers, sums ranks 0..3 in FP32 from +0.0 and rounds
   once to BF16.
4. **Reuse guard.** Every clear and every read of steps 2–3 on this rank must
   complete, ordered at system scope, before this rank's first push of epoch
   e+1.

Why the guard is needed:

- Buffer `(e-1) mod 3` is written again at epoch e+2, and a peer can push e+2
  only after it has seen this rank's e+1 pushes. Clearing first therefore
  cannot erase a peer's e+2 data.
- This rank cannot poll e+2 before its own clear. Otherwise it would accept
  the stale e-1 contents as ready.
- Ordering reads before the next epoch's clears means a clearing CTA never
  erases a chunk that another CTA has not read yet.
- Three buffers let the clear of e-1 overlap the poll of e. With two buffers
  the clear would race the peers' e+1 pushes.

Ordering by chunk ownership alone is not enough. A row that is active in
epochs e-1 and e+2 but not in e+1 has no peer push linking its clear to its
reuse, so the guard is rank-wide.

How the guard is provided:

- **One cross-GPU sum per launch** (this design: one launch per MoE layer):
  the kernel boundary. Stream order completes every CTA of launch e before
  launch e+1 starts, which is FlashInfer's argument. If the layer kernel later
  uses programmatic dependent launch, steps 2–3 must precede
  `cudaTriggerProgrammaticLaunchCompletion`, as in FlashInfer.
- **Several sums in one launch:** `__threadfence_system()` plus a rank-local
  grid barrier after steps 2–3 of each epoch.

`lamport_sum.cu` implements the stage for both cases. Its pushes go through
the multicast mapping when one is given, or through one unicast store per rank
in the single-GPU simulation. It calls the in-launch guard only between epochs,
so a one-epoch launch relies on the kernel boundary alone. Its state words
(epoch, previous chunk count, CTA arrival count) are advanced by the last CTA
to finish, so there is no grid barrier at launch entry.

`superinfer/bench/moe_lamport_check.py` simulates it on one GPU: four ranks as
four cooperative launches, unicast stores standing in for multicast, two
push/poll CTAs per rank. It runs 1024 graph-replayed epochs, at 16 epochs per
launch (5120 and 245760 elements) and at one epoch per launch (5120), with
growing and shrinking lengths. Each case is bitwise against an FP32 rank-order
reference that includes -0.0 and cancellation inputs.

Its stress lets only one clearing CTA clear, delays that CTA in epoch 2, and
gates the other ranks' epoch-4 pushes until rank 0 has polled once. The
reference waits and returns 262. The generated `no_reuse_guard` mutant returns
118 at rank 0 epoch 4 with no timeout: the stale epoch-1 values,
64 + 17 + 18 + 19. Inside the pinned image, with the system-site `.venv`:

```bash
export TMPDIR=/data/tmp
.venv/bin/python -I superinfer/bench/moe_lamport_check.py \
  --build-dir /data/tmp/moe-lamport-build
```

Expected lines: three `LAMPORT_GRAPH_PASS`, `LAMPORT_REUSE_GUARD_PASS`,
`MUTANT_DATA_FAIL_EXPECTED: no_reuse_guard` and `SINGLE_GPU_SIM_ONLY`. The sim
proves no multicast, NVLink visibility or timing. Its bounded polls set an
error flag, and a timeout aborts the invocation; there is no fallback.

`superinfer/bench/moe_lamport_tp.py` is the TP4 H200 version, on a dedicated
`McastGPUBuffer` with multicast pushes and local polls:

- one-epoch (per-layer) launches over 1024 epochs at M = 1, 6 and 8 rows,
  bitwise against both vLLM's `FlashInferAllReduce` and the rank-order sum;
- the same stress and mutant inside one 4-epoch launch;
- per-epoch timing as in `moe_peer_timing.py` for per-layer launches, one
  multi-epoch launch, and FlashInfer.

Package with `pack_overlay.sh`. On the node, inside the pinned image:

```bash
export TMPDIR=/data/tmp
set -e
STAGE=$(mktemp -d /data/tmp/moe-lamport-stage.XXXXXX)
tar -xzf /data/tmp/moe-lamport-tp.tgz -C "$STAGE"
timeout --signal=TERM --kill-after=10s 290s \
  bash "$STAGE/superinfer/bench/run_peer_physical.sh" \
  /data/tmp/moe-lamport-results lamport
```

Expected lines: `ALIGN-NODE PASS`, `LAMPORT_BUILD_PASS arch=sm_90a`,
`LAMPORT_TP_BITWISE_PASS`, `LAMPORT_TP_REUSE_GUARD_PASS`,
`MUTANT_DATA_FAIL_EXPECTED: no_reuse_guard rank0_epoch4=...`, nine
`MEASURED_LAMPORT_TIMING` lines and `LAMPORT_TP_PASS`.

All ranks launch the same layer and padded shape sequence. Each workspace is
serialized on one stream across graph and eager calls; concurrent graphs need
separate workspaces. Capture and warmup invocations also consume epochs
consistently across ranks. A failed rank aborts the invocation or group and
never reuses stale data. The epoch word is 64-bit and only its value mod 3
selects a buffer. Reinitialize the buffers only while quiescent.

## Validation and enablement gates

Deliverable 2 will extend this design with
`superinfer/bench/moe_layer_check.py`: torchrun TP4 inside the pinned image,
real checkpoint weights for one backbone layer, identical BF16 seam inputs,
stock `DeepseekV4MoE` **including its all-reduce** versus this replacement.
First record loaded router/shared/routed kernel metadata so assumptions above
are checked. Do not accidentally all-reduce a reference configured with
`reduce_results=True` twice. For local diagnostics, a separate stock instance
with `reduce_results=False` can expose rank partials.

- Compare M=1..6, then through 48: max absolute error and relative error with
  an explicitly reported near-zero denominator floor; report per rank and
  routing IDs/weights. Tolerances must be fixed before claiming a pass, using
  stock repeatability and the model's numerical requirements, not widened to
  fit a candidate. Routing-ID disagreement fails independently of output error.
- Include repeated and disjoint expert routes, clamp extremes, graph padding,
  repeated graph replay with changed input, eager/graph switching and delayed
  peer progress. The cheapest synchronization check is a tiny TP4 black-box
  publish/reduce exercise before loading the full expert layer.
- Cold-L2 CUDA-event timing on every rank: flush a buffer larger than reported
  L2 before each timed invocation, outside the timed interval; synchronize the
  measurement setup consistently. Compare complete stock and candidate work,
  report samples/distribution and slowest-rank latency, not sums of overlapped
  kernel durations. Profile one candidate launch per rank/layer.
- Every node result needs `ALIGN-NODE PASS`; every branch needs
  `bash superinfer/align/check_tree.sh` -> `ALIGN-TREE PASS`. H200 time is requested
  from the coordinator with the exact script; RTX 4070 timings do not qualify.
- After per-layer correctness/performance, run model/serving evaluation on the
  pinned AgentX/DSpark recipe, report acceptance/output changes separately from
  synthetic acceptance throughput. Deliverable 1 changes no model behavior.

Planned switch: `SUPERINFER_MOE_LAYER=1`, default off, immutable after graph
capture. It is not implemented by this document. Validate SM90/TP topology,
loaded layouts, decode shape bounds, cooperative residency, peer protocol,
and uniform eligibility across ranks before installing the custom op. Reject
fused-mHC-all-reduce mode, EP/SP, vision/hash routing, DSpark draft experts and
unvalidated shared formats initially. A runtime device error must fail loudly,
not fall back independently on one rank after peers have entered the kernel.

Still unverified: exact H200 nsys launch list; per-projection shared kernel
selection; final GEMM tiles/resource usage; the multicast-store Lamport stage
on H200 (correctness, and time against FlashInfer's 2.6 us);
cooperative graph replay; tolerances; real-weight layer correctness; all
performance and end-to-end model results. These are implementation gates, not
results implied by this design.
