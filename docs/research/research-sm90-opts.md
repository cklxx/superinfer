# SM90 (H200) optimization inventory for MLA + MoE decoding

Target: `superinfer` serving **DeepSeek-V4.1-Flash** (763B, FP8 weights + FP4 routed
experts, DSA sparse attention, MLA, MoE/EP) and **GLM-5.3-Flash** (321B/18B, 34 KDA
linear-attention layers + 11 sparse-MLA layers, fp8 e4m3 128×128 block) on **H200
(SM90, Hopper, 141 GB HBM3e)**.

A Python+CUDA engine that does not own the kernels can only reach an optimization
through (a) a flag, (b) an adapter/wrapper it writes itself, or (c) by calling a
different library. Anything else is a kernel-library edit. Every row below is
tagged with that reachability.

**Evidence discipline.** `[P]` = published number, quoted from the linked page,
with the page's own benchmark hardware. `[F]` = first-principles bound I computed;
the formula is in the row so it can be re-derived. No number is invented; anything
I could not source is in §7.

---

## 1. Baseline facts

| Fact | Value | Source |
|---|---|---|
| H200 SXM HBM | 141 GB HBM3e, **4.8 TB/s** | https://www.nvidia.com/en-us/data-center/h200/ (spec table) |
| H200 SXM dense compute (÷2 of the "with sparsity" spec row) | BF16/FP16 **989 TFLOPS**, FP8 **1979 TFLOPS**, TF32 989 | same page: "BFLOAT16 Tensor Core² 1,979 TFLOPS" (² = with sparsity) |
| Machine balance | **412 FLOP/B (FP8)**, 206 FLOP/B (BF16) | [F] 1979/4.8, 989/4.8 |
| SM count / smem | 132 SMs; **228 KB** static smem per CTA on `sm_90a` | PTX ISA "Maximum statically allocated shared memory size: sm_90a 228 KB" |
| MLA KV, V4.1 format | **528 B/token/layer** (512B e4m3 + 16B e8m0 scales, RoPE quantized) | FlashMLA README @ `ba89a34` |
| MLA KV, V4 format | 584 B/token (RoPE kept bf16) | same |
| MLA KV, V3.2 format | 656 B/token (512B fp8 + 4 fp32 scales + 64 bf16 RoPE) | FlashMLA hopper deep-dive |
| KV bytes/token, all layers | 31.5 KB (V4.1 fp8), 17.2 KB (fp4), 68.6 KB (bf16) | [F] 528×61, 288×61, 1152×61 — assumes 61 layers (V3/V4 family), see §7 |
| KV capacity from 100 GB pool | 3.10 M tokens ≈ **23.7 × 128k seqs** (fp8); 1.42 M (bf16) | [F] 100e9 / (528×61) |
| Weights vs node HBM | DSV4.1F 763 GB = **68 %** of an 8×H200 node (1128 GB); GLM-5.3F 321 GB = 28 % | [F] |
| DeepSeek's own V3/R1 decode deployment | **EP144 + DP144** for MLA/shared experts, 18 nodes, 2 routed + 1 shared expert per GPU; prefill EP32+DP32 | https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md |
| DeepSeek production throughput on H800 | **73.7 k input tok/s** per node prefill, **14.8 k output tok/s** per node decode; 20–22 tok/s/user at 4989 avg KV | same |
| DeepSeek keeps core MLA in **BF16** in production (V3/R1) | "matrix multiplications and dispatch transmissions adopt the FP8 format … core MLA computations and combine transmissions use the BF16 format" | same |

Two consequences that drive most rows:

* At FP8, MLA decode with `h_q=128, s_q=1` has compute:memory ratio `2·h_q·s_q = 256`
  vs machine balance **412** → **memory-bound on H200**. The FlashMLA deep-dive's
  threshold (compute-bound when `h_q·s_q ≥ ½·FLOPs/BW = 128`) was computed for
  **BF16** (865/3.35). FP8 KV doubles the threshold, so on H200 the same kernel is
  bandwidth-bound until `s_q ≥ 2` (i.e. MTP). [F] + [P] mix — formula from
  https://github.com/deepseek-ai/FlashMLA/blob/ba89a34/docs/20250422-new-kernel-deep-dive.md
* MoE decode GEMMs are **weight-load bound below ~206 tokens/expert** [F:
  `AI = 2·M` FLOP/B, needs `2M ≥ 412`], so per-expert batching, not MMA shape, is
  the binding constraint on H200.

---

## 2. Master inventory

| # | Technique | What it saves | Number | Source | Exact code location | SM90-specific? | Reachable in Python+CUDA engine w/o owning kernels? |
|---|---|---|---|---|---|---|---|
| 1 | **TMA (bulk async tensor copies)** | Address-gen + register staging for every tile; frees warp issue slots | [P] FA3 reaches **740 TFLOPS / 75 % util** on H100 (vs FA2's 35 %) with TMA+asynchrony as 2 of 3 named techniques | arXiv 2407.08608 abstract | `Dao-AILab/flash-attention:hopper/flash_fwd_kernel_sm90.h` (`Use_TMA_Q/KV/O`, `prefetch_tma_descriptors`); `deepseek-ai/DeepGEMM:deep_gemm/include/deep_gemm/ptx/tma.cuh`, `common/tma_copy.cuh` | SM90+ (TMA introduced with Hopper; not 2-SM-related) | **Config only** if you call FA3/FlashInfer/DeepGEMM/FlashMLA. Not reachable if you write your own GEMM/attn in Triton-CUDA without TMA. |
| 2 | **Warp-specialized producer/consumer (warpgroup + `setmaxnreg` + mbarrier)** | Hides load latency; keeps tensor core busy while CUDA cores do softmax/dequant | [P] FA3 **1.5–2.0×** over FA2 on H100; FlashMLA "seesaw" schedule reaches **80 % of throttled TC peak** | 2407.08608; FlashMLA 20250422 deep-dive | FA3 `hopper/flash_fwd_kernel_sm90.h` (`NumProducerThreads`, `ThreadCategory::Producer/Consumer`, `LoadRegisterRequirement=24 / MmaRegisterRequirement=240`); FlashMLA `csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh` (`warpgroup_reg_alloc<192>()`, `NUM_THREADS = 128*3`); DeepGEMM `impls/sm90_fp8_gemm_1d2d.cuh` (`kNumTMAThreads`/`kNumMathThreads`, `warpgroup_reg_dealloc`) | SM90-specific idiom (SM100 replaces it with single-thread tcgen05 + TMEM) | **Kernel edit required** to gain; **config only** to use (all four libraries ship it). |
| 3 | **Threadblock clusters + distributed shared memory (CTA pair exchange)** | Halves dequant work per CTA in FP8 MLA decode: each CTA dequantizes half the KV and `st.async`s it to its peer | [P] **410 TFLOPS with crossover vs 250 TFLOPS without** (H800, bs=128, h=128, s_q=2, topk=2048) — 1.64× | https://github.com/deepseek-ai/FlashMLA/blob/ba89a34/docs/20250929-hopper-fp8-sparse-deep-dive.md | `FlashMLA:csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh` (`#include <cutlass/cluster_launch.hpp>`, `CLUSTER_SIZE = NUM_M_BLOCKS = NUM_HEADS/64`, `cutlass::launch_kernel_on_cluster`, `barrier_cluster_arrive_relaxed`, `sync_all_threads_in_cluster`); `csrc/kernels/sm90/decode/sparse/config.h` | **SM90-specific** (cluster + DSM is Hopper; SM100 keeps clusters but pairs CTAs into one MMA instead) | **Kernel edit required**. Only obtainable by using FlashMLA's SM90 sparse kernel as-is. **Caveat: `CLUSTER_SIZE = NUM_HEADS/64` → 1 for the h64 instantiations, i.e. no crossover at all** (see §3.2). |
| 4 | **TMA multicast within a cluster** | One DRAM read feeds 2 CTAs' smem | [F] halves A- or B-operand DRAM traffic for the pair; DeepGEMM caps it (`kNumTMAMulticast ≤ 2`, `DG_STATIC_ASSERT`) | `DeepGEMM:deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh` | same file: `kNumTMAMulticast`, `is_tma_multicast_valid(m_block_idx)`, `num_tma_multicast_a/b`; barrier init `empty_barriers[i]->init(kNumTMAMulticast * kNumMathThreads/32)` | SM90-specific | Kernel edit (or use DeepGEMM as-is). |
| 5 | **FP8 scaling: fp32 SFs on SM90 vs packed UE8M0 on SM100** | SM90 must carry 4 B/scale, transposed + TMA-aligned; SM100 packs 4 exponents per int32 | [P-normative] "SM90 requires scaling factors in FP32 … SM100 requires packed UE8M0 … 4 per torch.int"; `gran_k`: 32 **or** 128 on SM100, **128 only** on SM90; SM90 GEMM is **NT-layout only**, SM100 supports NT/TN/NN/TT | `DeepGEMM:docs/scaling-factor-format.md` §1.1, §4 dispatch table; `DeepGEMM:README.md` "Interfaces/Notices" | `DeepGEMM:csrc/apis/layout.hpp` (`transform_sf_into_required_layout`), `csrc/utils/layout.hpp` (`check_sf_layout`), `deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh` (fp32 `sfb` in smem, `kMustUseUniformedScaleB`) | **SM90-constrained** (a capability *deficit* vs SM100) | **Config only** (feed fp32 SFs). Cost is forced: an SF-transform kernel per call unless you pre-transform. |
| 5b | ↳ accuracy cost of the SM100 UE8M0 form (what H200 avoids) | power-of-2-only scale quantization | [F] rounding a scale to a power of 2 costs at most a factor 2^0.5 → **+41 %/−29 %**, ≤ **0.5 bit** of extra mantissa error on top of E4M3's 3 bits | derived from the `(value & 0x807fffff)==0` power-of-2 assertion in `DeepGEMM:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh` §7.1 | — | SM100-only cost, absent on SM90 | n/a |
| 6 | **2-SM / paired-CTA MMA (`tcgen05.mma.cta_group::2`)** | One MMA instruction spanning an M=256 tile across a CTA pair; doubles effective MMA tile and halves operand smem per CTA | [P-normative] `cta_group::2` exists **only** in `tcgen05` (SM100 UMMA); SM90's MMA is `wgmma.mma_async`, warpgroup-scoped, no cta_group | PTX ISA §"Data Path Layout … Layout B (M = 128 + cta_group::2)"; CUTLASS `include/cute/arch/mma_sm100_umma.hpp` (31 `cta_group::2` asm strings) vs `include/cute/arch/mma_sm90_gmma.hpp` (warpgroup sync only, no cta_group) | SM100. Hopper equivalents: **wgmma (64×N×K)** + **TMA multicast (§2.4)** + **DSM KV splitting (§2.3)** | **SM100-only; no Hopper analogue** | Not reachable, and **nothing is lost functionally**: on H200 the replacement stack is exactly rows 2–4. Do not budget for it. |
| 7 | **FlashMLA sparse decode on SM90 (DSA, FP8 KV)** | Skips 98 % of KV: only `topk` tokens per query | [P] **410 TFLOPS** decode (H800, topk 2048); **460 TFLOPS** at topk 32768; bf16 dense decode peak for comparison **640 TFLOPS** | FlashMLA hopper deep-dive | `FlashMLA:csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh` + `instantiations/{v32,v4}_persistent_h{64,128}.cu`; Python: `flash_mla/flash_mla_interface.py::flash_mla_with_kvcache` | **SM90 path exists but is frozen at `ba89a34`** — HEAD (2026-09-30 release) removed Hopper entirely | **Config only** *if* you pin `ba89a34`. Requires the old 656/584/528 B KV formats. |
| 8 | **FlashMLA sparse prefill on SM90** | Same sparsity in prefill (gather topk KV per query) | [P] **640 TFLOPS** prefill (H800, 2025.09.29 release); B200 comparison 1350 TFLOPS | FlashMLA README @ `ba89a34` + `docs/` | `FlashMLA:csrc/kernels/sm90/prefill/sparse/phase1.cuh`, `instantiations/phase1_k{512,576}[_topklen].cu` | SM90 path in `ba89a34` only | Config only with pin. |
| 9 | **SM100-only fused Q-norm/RoPE/attn/O-RoPE/cast** | Removes 4+ small kernels and 2 HBM round-trips of Q and O per layer | [P] fused kernel: up to **1460 TFLOPS prefill / 950 decode on B200** (§"Performance" of HEAD README) — but that is a B200 number. [F] cost when absent on H200: 2 extra passes over Q (604 MB) + O (537 MB) × 61 layers = **139 GB → 29 ms** per 8k-token chunk vs 223 ms of sparse-attn compute at 640 TFLOPS → **~13 %** | FlashMLA README (fused section) + `docs/20260930…`; support matrix in `ba89a34` README lists the fused kernel as **SM100 only** | HEAD: `FlashMLA:csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/` (all instantiations are `sm100/`); SM90 has **no** equivalent directory in `ba89a34` | **SM100-only** | **Not reachable on H200.** Budget the unfused path; the [F] 13 % is the honest upper bound on what you lose. |
| 10 | **DeepGEMM FP8 grouped GEMM, contiguous layout** | Batches all experts into one GEMM with fixed N,K and per-expert M offsets | [P] DeepGEMM "up to **1550 TFLOPS on H800**" (2025.04.18 note, pre-refactor) | `DeepGEMM:README.md` | `DeepGEMM:csrc/apis/gemm.hpp:239` → `sm90_m_grouped_fp8_gemm_contiguous_1d2d` in `csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp`; requires `set_mk_alignment_for_contiguous_layout()` (call `get_theoretical_mk_alignment_for_contiguous_layout()`; K alignment is exactly 128 for FP8 on SM90) | generic API, **SM90 branch is NT-only** | **Config only** (a Python call), but the *layout* (align each expert segment to 128 rows) is yours to produce. |
| 11 | **DeepGEMM masked grouped GEMM (decode + CUDA graph)** | Computes only valid rows per expert without a CPU sync, so it is graph-capturable | [F] without it, decode must sync D2H per step to size each expert's segment → 1 sync × ~5–10 µs + graph break | `DeepGEMM:README.md` ("when CUDA graph is enabled and the CPU is unaware of the number of tokens each expert receives") | `DeepGEMM:csrc/apis/gemm.hpp:269-312` (`m_grouped_fp8_fp4_gemm_nt_masked`, SM90 branch at line 309); BF16 variant line 635/665 | **SM90 branch exists** (`sm90_m_grouped_fp8_gemm_masked_1d2d`) — masked FP8 works on Hopper; **FP4 does not** | **Config only**. This is the single highest-value DeepGEMM call for an H200 decode engine. |
| 12 | **Lightning-indexer MQA logits kernels** | The DSA indexer's QK-score + ReLU + weighted sum, fused; paged variant for decode | [P-normative] SM90 accepts **only the non-MX mode**: `q_sf=None`, `kv_sf` = fp32 one scale/token, FP8 data; **FP4 Q/KV requires MX mode = SM100**; weights are **fp32 on SM90, bf16 on SM100** | `DeepGEMM:docs/scaling-factor-format.md` §6.1 (`csrc/apis/attention.hpp:92,123`) | `DeepGEMM:deep_gemm/include/deep_gemm/impls/sm90_fp8_mqa_logits.cuh`, `sm90_fp8_paged_mqa_logits.cuh`; schedulers `scheduler/sm90_paged_mqa_logits.cuh` | **SM90 variants exist** but are the *non-MX* subset | **Kernel edit** if V4.1's indexer is FP4 (then SM90 has no kernel — must dequantize or run bf16/fp8 indexer). Otherwise config only. |
| 13 | **DeepEP high-throughput mode (NVLink→RDMA forwarding)** | Full-bandwidth EP all-to-all for prefill; SM-count controlled | [P] H800, 4096 tok, 7168 hidden, top-4 groups/top-8 experts: **153 GB/s dispatch / 158 GB/s combine intranode NVLink; 43–58 GB/s internode RDMA** | https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/README.md (tables) | `DeepEP:csrc/kernels/ep/dispatch.hpp` (`num_notify_warps`, `num_scaleout_warps`, `num_forward_warps` = per-role warp counts); Python `deep_ep.EPBuffer.dispatch(..., num_sms=?)` | generic (Hopper or newer); the internode path is the SM90-era design | **Config only** (mode + `num_sms` + `do_cpu_sync=True`). |
| 14 | **DeepEP low-latency mode (pure RDMA)** | Per-step EP latency for decode; overlaps with compute via hooks | [P] H800 + CX7: dispatch **77 µs @ EP8 → 192 µs @ EP128**; combine **114 µs → 369 µs**; LL mode "will consume much more space than the normal mode"; **no SM-control API** in LL mode | same README (LL table + LL usage notes) | `DeepEP:deep_ep/buffer.py` (`low_latency_dispatch`/`low_latency_combine` at v1.2.1); HEAD unifies both under `EPBuffer` (`README`: "High-throughput and low-latency APIs unified into a single EPBuffer") | generic; LL is RDMA-only by construction | **Config only** *for calling it*; the overlap engineering (hook-based, no SM occupation) is library-internal. Current HEAD states "EP dispatch and combine require GPU SMs; zero-SM RDMA EP is not supported". |
| 15 | **Redundant-expert weight prefetch / grad reduce (dynamic replication primitives)** | Lets an engine replicate a hot expert on a second GPU without a custom comm kernel | [P] primitives motivated by MoonEP and UltraEP (arXiv 2606.04101): "prefetch expert weights and quantization scales over NVLink before expert computation" | `DeepEP` README §"Expert load balancing" (HEAD) | `DeepEP:csrc/kernels/ep/prefetch_weights.hpp`, `csrc/kernels/ep/reduce_grads.hpp`; Python `EPBuffer.lb_prefetch_weights`, `lb_reduce_grads` | generic | **Adapter change**: the *plan* (which expert to replicate, token rerouting) is yours; the transport is a library call. |
| 16 | **CUDA graphs (full vs piecewise)** | Per-kernel launch cost | [P] V100: a 2.9 µs kernel costs **9.6 µs** per launch with per-kernel sync, 3.8 µs overlapped, **3.4 µs with a graph** | https://developer.nvidia.com/blog/cuda-graphs/ | `vllm/v1/cudagraph_dispatcher.py`; modes `PIECEWISE / FULL / FULL_DECODE_ONLY / FULL_AND_PIECEWISE` in `vllm/docs/design/cuda_graphs.md` | generic | **Config only** in vLLM/SGLang. Constraint you inherit: "**only FlashAttention 3 supports full cudagraph; FlashInfer, FlashMLA, Mamba only support CUDA Graphs for pure decode batches**" (same doc). |
| 16b | ↳ why it matters on H200 | launches scale with layers | [F] ~750 kernels/step × 3.4 µs = **2.55 ms** of host time vs 0.75 ms at ~1 µs replay; at DSV4.1F decode step times of a few ms this is double-digit % | derived | — | generic | — |
| 17 | **Persistent / single-launch scheduling** | One CTA per SM, work pulled from a device-side queue → no launch per tile, balanced tail | [P] FlashMLA decode 20250422: "we implement a tile scheduler to allocate jobs (requests and blocks) to SMs … balanced load"; instantiations literally named `*_persistent_h64/h128` | `DeepGEMM:deep_gemm/include/deep_gemm/scheduler/gemm.cuh` (persistent, `kNumSMs`); FlashMLA `csrc/kernels/sm90/decode/sparse/instantiations/v4_persistent_h64.cu` | both SM90 & generic | **Config only** when calling those libs. A Python engine cannot make its *own* multi-kernel step persistent — that needs a megakernel. |
| 18 | **Programmatic Dependent Launch (PDL)** | Overlaps the epilogue of kernel N with the prologue of N+1 on the same stream | [P] FlashMLA: "We use programmatic dependent launch to overlap `splitkv_mla` and `combine` kernels" | FlashMLA 20250422 deep-dive | `DeepGEMM:deep_gemm.set_pdl/get_pdl` (`README` Utilities); PTX `griddepcontrol` | **SM90+** (Hopper PDL) | **Config only** (`set_pdl(True)`) for DeepGEMM; **kernel edit** to add `cudaGridDependencySynchronize` to your own kernels. |
| 19 | **Two-batch / dual-batch overlap (micro-batching)** | Hides EP all-to-all behind the other microbatch's compute | [P] DeepSeek: "dual-batch overlap … splitting a batch of requests into two microbatches"; decode splits the attention layer into **two steps** in a **5-stage pipeline** | DeepSeek inference-system overview (link in §1) | `sglang/python/sglang/srt/batch_overlap/two_batch_overlap.py` (+ `single_batch_overlap.py`, `operations.py`, `operations_strategy.py`) | generic | **Adapter change**: TBO is engine-level plumbing (split batch, two residual streams, ordered stream ops). You can implement it in Python — SGLang's version is ~1200 lines of exactly that. |
| 20 | **DP attention (vs TP) for MLA** | MLA's KV is per-token latent (`c_KV`+`k_R`), so TP replicates KV 8×; DP shards it | [P] DeepSeek decode runs **MLA DP144** with EP144 (no TP for decode: "we don't use Tensor Parallel for decoding instances, meaning h_q is 128"); prefill uses MLA/Shared-Expert DP32 | DeepSeek overview; FlashMLA 20250422 | `vllm/v1/worker/dp_utils.py` (+ `vllm/docs/serving/data_parallel_deployment.md`); `sglang` DP attention in `srt/managers/*` | generic | **Config only** (`--data-parallel-size`, MoE as EP). Cost you inherit: "empty 'dummy' forward passes … in all ranks that don't currently have any requests" (vLLM DP doc). |
| 21 | **EPLB + redundant experts (static) & dynamic replication** | Balances expert load across GPUs and nodes; removes the max-rank straggler | [P] V3: **32 redundant experts** in prefill, "each GPU … besides the original 8 experts it hosts, it will also host one additional redundant expert", re-planned "**every 10 minutes**"; decode (production): 32 redundant across 18 nodes, 2 routed/GPU | arXiv 2412.19437 §3.4.1 | `vllm/distributed/eplb/{eplb_state.py,async_worker.py,eplb_communicator.py}`; `sglang/python/sglang/srt/eplb/eplb_algorithms/deepseek.py` (+`eplb_manager.py`, `expert_location_updater.py`) | generic | **Adapter change**: the placement algorithm is Python and rewritable; the weight *movement* is a library call (`lb_prefetch_weights`) or your own NVLink copy. |
| 22 | **MTP / speculative decode (`s_q > 1`)** | More tokens per weight-read: turns decode from memory-bound to compute-bound | [P] V3: second-token acceptance **85–90 %**, giving **1.8× TPS** | arXiv 2412.19437 §5.4.3 | FlashMLA takes `s_q` directly ("`s_q` … should be 1 if MTP is disabled"); `vllm/v1/spec_decode/*`; `sglang/python/sglang/srt/speculative/*` | generic | **Config only** if the checkpoint ships MTP heads (`--speculative-config`) — but the *draft-loop + tree verify* is engine code you must write. |
| 23 | **FP8 KV cache on Hopper** | 2.18× more KV tokens in HBM vs bf16 (528 vs 1152 B/token/layer); +41 % capacity vs V3-style fp8-with-bf16-RoPE | [P] FlashMLA: "tile-level quantization (1×128) to the first 512 elements … the remaining 64 (RoPE) we do not apply quantization as they are sensitive to precision loss" | https://github.com/deepseek-ai/FlashMLA/blob/ba89a34/docs/20250929-hopper-fp8-sparse-deep-dive.md | `FlashMLA:csrc/kernels/sm90/decode/sparse/components/dequant.h` (`cvt_fp8x8_bf16x8`, fp8→f32→bf16 ×scale, 128-bit `ld.global.nc.L1::evict_first.L2::256B`); FlashInfer SM90 MLA: `flashinfer-ai/flashinfer:csrc/batch_mla_sm90_{plan,run}.cu` + `vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py` (fp8 e4m3, **per-tensor `k_scale`**; `ckv_scale_arr` "supported by the kernel but not wired yet") | Hopper path exists; SM100 has FP4 KV, H200 does not | **Config only** for the *per-tensor* form; per-token-group scales need a cache-write op you must add (the SM90 vLLM wrapper says exactly this). |
| 24 | **Paged KV & page size** | Page size trades fragmentation vs index-decode cost | [P] vLLM default block **16** (`DEFAULT_BLOCK_SIZE=16`); FlashInfer SM90 MLA backend requires `MultipleOf(64)`; sparse path with `page_size=1` makes the top-k slot list itself the page table | `vllm/config/cache.py:182`; `vllm/…/flashinfer_mla_sparse_sm90.py::get_supported_kernel_block_sizes → [MultipleOf(64)]`, docstring | `vllm/v1/attention/backends/mla/sparse_utils.py` (`align_blocks_to_rows`, `flat_kv_row_view`); FlashMLA `indices[i][j][k] = block*page_block_size + offset` | generic | **Config only** (block size), but 16→64 is forced by the backend: [F] worst-case internal fragmentation 7.7 KB → **32.5 KB** per sequence, and prefix-cache hit granularity becomes 64 tokens. |
| 25 | **Stream-K / split-K for low-M GEMM** | Restores SM occupancy when `M·N / tile` < #SMs | [F] at `M=1`, `BLOCK_N=128`: N=7168 → **56/132 CTAs (42 %)**, N=2048 → **16/132 (12 %)**, N=512 → **4/132 (3 %)**. Split-K=4 turns 12 % into 48 %. [P] FlashMLA instead splits **KV** (`tile_scheduler_metadata`, `num_splits`) and FA3 ships `flash_fwd_combine` for the reduction | `flash-attention:hopper/flash_fwd_combine.{cu,kernel.h}`; FlashMLA `get_mla_metadata` / `FlashMLASchedMeta` | `DeepGEMM:deep_gemm/include/deep_gemm/scheduler/gemm.cuh` — **no K-splitting at all** (grep: no `stream`/`split_k`); DeepGEMM instead relies on the grouped/masked layout for parallelism | generic | **Kernel edit** if you want split-K inside a GEMM lib. **Adapter change** if you split the *problem* (e.g. per-expert tiles, split-KV in attention) in Python. |
| 26 | **Reuse FA3-Hopper / FlashInfer-SM90 attention instead of rewriting** | The whole warp-spec+TMA+FP8 stack, maintained | [P] FA3 FP16 **740 TFLOPS (75 %)**; FP8 **~1.2 PFLOPS**; FP8 numerical error **2.6× lower** than baseline FP8 attention (block quant + incoherent processing) | arXiv 2407.08608 | `flash-attention:hopper/flash_fwd_kernel_sm90.h`, `hopper/flash_api.cpp`, `hopper/flash_fwd_combine.cu`; FlashInfer `include/flashinfer/attention/hopper/{prefill_sm90.cuh,mainloop.cuh,sparse_mainloop.cuh,tile_scheduler.cuh}` + `csrc/batch_mla_sm90_run.cu` | **SM90-specific implementations, SM90-maintained** | **Config only** — this is the "don't rewrite" row. |
| 27 | **KDA / linear-attention layers (GLM-5.3's 34 of 45 layers)** | Recurrent state instead of KV: O(1) memory, chunked-parallel prefill | no SM90-specific claim found (see §7) | `flashinfer-ai/flashinfer:flashinfer/jit/_kda_jit_common.py`, `benchmarks/routines/kda.py`, `csrc/kda/bf16/cake_kda_*` | FlashInfer JIT ("cake") KDA kernels; no DeepGEMM equivalent | generic | **Config only** if you call FlashInfer's KDA routine; **kernel edit** if you need a fused KDA+MLA schedule. |

---

## 3. Detail on the rows that decide H200 throughput

### 3.1 What the Hopper stack actually is (rows 1, 2, 4, 17)

Hopper's fast path is four primitives used together, and every DeepSeek kernel uses
all four:

1. **TMA** — `cp.async.bulk.tensor` into smem with an mbarrier; one instruction per
   tile, no per-thread address math. DeepGEMM wraps it in
   `deep_gemm/include/deep_gemm/ptx/tma.cuh`; FlashMLA issues **9 TMA copies per
   64×576 K block** so the first GEMM starts after the first 64×64 arrives
   (20250422 deep-dive, "fine-grained TMA copy – GEMM pipelining").
2. **Warp specialization + `setmaxnreg`** — producer warps get ~24–56 registers,
   MMA warps get ~232–256 (FA3 `LoadRegisterRequirement`/`MmaRegisterRequirement`,
   `hopper/flash_fwd_kernel_sm90.h:82-83`); FlashMLA does
   `warpgroup_reg_alloc<192>()` in warpgroup 0 with `NUM_THREADS = 128*3`.
3. **Cluster + multicast** — `kNumTMAMulticast ≤ 2` in DeepGEMM's SM90 GEMM, with
   barriers initialized as `init(kNumTMAMulticast * kNumMathThreads/32)` so the
   consumer waits on a multicast-completion count.
4. **Persistent tile scheduler** — `sched::Scheduler<…, kNumSMs>` in DeepGEMM;
   FlashMLA's `*_persistent_*` instantiations plus `get_mla_metadata`.

**What a Python engine gets for free:** all four, by calling these libraries.
**What it does not get:** any of them in *its own* glue kernels (RMSNorm, RoPE,
quantize, scatter). That glue is where an unfused SM90 engine loses its time — see
row 9's 13 % estimate.

### 3.2 The DSM crossover is conditional on 128 heads — check this before you count it

`FlashMLA:csrc/kernels/sm90/decode/sparse/config.h`:

```cpp
static constexpr int NUM_M_BLOCKS = NUM_HEADS / 64;
static constexpr int CLUSTER_SIZE = NUM_M_BLOCKS;
```

and `splitkv_mla.cuh:93` uses `idx_in_cluster = CLUSTER_SIZE == 1 ? 0 :
head_block_idx % 2`, with `if constexpr (CLUSTER_SIZE == 1)` fallbacks in the
dequant path. So the 410-vs-250 TFLOPS crossover number applies to the
**h128** instantiations. If the model you serve runs an h64 kernel
(`v4_persistent_h64.cu` exists), **CLUSTER_SIZE is 1 and you get none of it**.
Whether DSV4.1-Flash's attention uses 64 or 128 heads has to be read off the
checkpoint config, not assumed — see §7.

This is the single most mis-cited optimization in Hopper MLA write-ups.

### 3.3 The FP8 scale-format trap (row 5)

On SM90 you must hand DeepGEMM `float32` scale factors, **transposed, MN-major and
TMA-aligned**, and `gran_k` can only be **128**. On SM100 you can pass `int32`
packed UE8M0 and use `gran_k=32`. Three practical consequences:

* A **1×128 per-token** quantization is the only block granularity DeepGEMM's SM90
  path supports — a GLM-5.3-style **128×128 block** weight quantization is *not*
  the same thing and has to be reshaped to `(1,128)`-style SF tensors per row block
  before the call, or you must dequantize.
* Untransformed fp32 SFs cost **one extra transform kernel launch per GEMM call**
  (`docs/scaling-factor-format.md` §2, "Path A"). Pre-transform weights once and
  cache; produce activation SFs directly from the cast kernel (`Path B`) — but Path
  B's `int32` form is **SM100-only** for `gran_k=128` in the k-grouped case
  (§5.2: "int32 pre-packed … ONLY accepted on SM100 with gran_k = 32").
* SM90 GEMM is **NT only**. Any TN/TT layout in your model (e.g. a Wᵀ-only
  checkpoint) forces a transpose kernel you must pay for.

### 3.4 What replaces `tcgen05` on Hopper (row 6) — and what it costs

There is no paired-CTA MMA on Hopper: `wgmma.mma_async` is defined at *warpgroup*
scope, with `m64nNk16` (f16/bf16) and `m64nNk32` (fp8) shapes, and its accumulator
lives in registers (which is exactly why FlashMLA's 64×512 output "occupies 32,768
32-bit registers … we can store only one output matrix per SM"). SM100's
`tcgen05.mma` moves the accumulator to TMEM and lets one instruction span a CTA
pair (`cta_group::2`, M=256 layouts).

The Hopper substitute stack, in order of measured value:

| SM100 mechanism | Hopper substitute | Measured/derived value |
|---|---|---|
| paired-CTA MMA (M=256 tile) | wgmma m64 tiles + **2×CTA cluster with TMA multicast** | [F] halves operand DRAM traffic per pair |
| TMEM accumulator | register accumulator + warpgroup `setmaxnreg` | [P] 80 % TC utilization (FlashMLA seesaw) |
| single-thread MMA issue | 1 MMA warpgroup + N producer warps | [P] FA3 75 % util vs FA2 35 % |
| `cta_group::2` dequant sharing (implicit) | explicit DSM `st.async` (crossover) | [P] 410 vs 250 TFLOPS (h128 only) |

So "we are missing 2-SM MMA" is the wrong conclusion for H200. The right one is:
**budget for wgmma + cluster multicast + DSM sharing, and verify the head count
that enables DSM.**

### 3.5 FlashMLA on SM90: what is real, and what the SM100-only pieces cost

Verified against `ba89a34` (the last commit with Hopper support):

| Kernel | SM90 at `ba89a34` | Path |
|---|---|---|
| Sparse decode (V3.2/V4/V4.1, MQA) | **yes** | `csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh` |
| Sparse prefill | **yes** | `csrc/kernels/sm90/prefill/sparse/phase1.cuh` |
| Dense decode | yes | `csrc/kernels/sm90/decode/dense/splitkv_mla.cuh` |
| Dense prefill (MHA) | **no** (SM100 only) | — |
| Fused norm/RoPE/attn/RoPE/cast | **no** (SM100 only) | — |

HEAD (`2e5429f` and later) has **no `sm90/` directory at all** — the tree only
contains `csrc/cuda_kernels/sm100/…`, and `README` requires "SM100 / SM103 GPU,
CUDA 13.1+". So an H200 engine must pin `ba89a34`, which in turn fixes the KV cache
format to 656/584/528 B. The SM90 vLLM wrapper's own docstring
(`flashinfer_mla_sparse_sm90.py`) documents the consequence: on SM90 the reachable
sparse path is **FlashInfer's `BatchMLAPagedAttentionWrapper`** (FA2/FA3 paths,
`head_dim_kpe=0` support, FP8 E4M3 KV dequantized in smem, bf16 queries), *not*
FlashMLA.

Cost of the two missing SM100 kernels, honestly:

* **Dense prefill**: irrelevant for a DSA model *if* the sparse prefill kernel is
  used for all prompts; it only matters for the "short prompt, dense attention"
  fast path some engines take. Losing it means running sparse prefill with
  `topk ≥ seq_len` (i.e. wasted indexer work) or an FA3 dense prefill.
* **Fused norm/RoPE/attn/RoPE/cast**: [F] ~13 % of sparse-prefill time in extra Q/O
  HBM passes at 8k tokens, h_q=64, 640 TFLOPS achieved, plus 4 kernel launches per
  layer per chunk. It does **not** break anything — the unfused path exists — but a
  naive unfused implementation (separate norm, rope, cast, plus a separate output
  cast before the Wv `fp8_einsum`) can easily cost more than 13 %.

### 3.6 DeepGEMM on H200: the three calls that matter and the one that does not exist

```python
# prefill / large batch: contiguous grouped
deep_gemm.m_grouped_fp8_gemm_nt_contiguous(a=(x, sfa), b=(w, sfw), d=out,
    grouped_layout=..., recipe=(1, 1, 128))          # SM90 branch: gemm.hpp:239

# decode under CUDA graph: masked grouped (no D2H sync)
deep_gemm.m_grouped_fp8_gemm_nt_masked(a=(x, sfa), b=(w, sfw), d=out,
    masked_m=..., expected_m=...)                    # SM90 branch: gemm.hpp:309
```

* Both need SM90-shaped SFs (§3.3) and `set_mk_alignment_for_contiguous_layout()`
  set to DeepGEMM's answer. `docs/scaling-factor-format.md` §5 fixes only the
  **K** side: "a multiple of the kernel's `BLOCK_K`: 128 for FP8 on SM100 (SM90:
  exactly 128) and 256 for FP4"; the **M** alignment must come from
  `deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()`.
* **`m_grouped_fp4_*` is SM100-only**; DeepGEMM's SM90 branch dispatches
  `sm90_m_grouped_fp8_gemm_masked_1d2d` — so FP4 routed experts (DSV4.1-Flash) must
  be dequantized to FP8 on H200. That is a load-time cost and a permanent ~2×
  weight-footprint penalty vs B200, and it is the one model-level fact that cannot
  be optimized around in an engine.
* **There is no split-K/stream-K in DeepGEMM.** `scheduler/gemm.cuh` has no K
  partitioning (grep for `stream`/`split_k`/`k_blocks` finds nothing). Parallelism
  comes from tiles × groups. For a dense projection at M=1..8 with N=7168 that is
  56 CTAs on 132 SMs (§2 row 25) — 42 % of the machine. If your dense-path
  projections are the bottleneck, that must be fixed outside DeepGEMM (cuBLASLt
  split-K, or fuse them into the MoE grouped GEMM's shape).

### 3.7 DeepEP: pick the mode per phase, and note the SM cost

* **Prefill / large batch** → high-throughput mode. H800 + CX7 numbers:
  153–158 GB/s intranode, 43–58 GB/s internode. SMs are explicitly budgeted
  (`num_sms`), traffic forwarded NVLink→RDMA for group-limited gating.
* **Decode** → low-latency mode: 77 µs dispatch at EP8 up to 192 µs at EP128
  (H800+CX7). LL "consumes much more space" in the buffer, and has **no SM-control
  API**. It is compatible with CUDA graphs ("compatible with CUDA graph (but you
  may restore some buffer status once you replay)" — v1.2.1 README), which is
  exactly the constraint a decode engine cares about.
* On HEAD both modes are one `EPBuffer`; DeepEP explicitly says "EP dispatch and
  combine require GPU SMs; zero-SM RDMA EP is not supported", so an engine cannot
  assume communication is free of SM budget.
* Redundant-expert support is now a first-class primitive (`lb_prefetch_weights`,
  `lb_reduce_grads`), which means **EPLB in an inference engine no longer needs a
  custom comm kernel** — only a placement plan.

### 3.8 CUDA graphs: the attention backend decides how much you get

From `vllm/docs/design/cuda_graphs.md`:

* `PIECEWISE` — everything except attention is in the graph (attention stays eager).
* `FULL` / `FULL_DECODE_ONLY` / `FULL_AND_PIECEWISE` (default).
* "only FlashAttention 3 supports [full cudagraph] currently … Flashinfer, FlashMLA,
  and Mamba … only support CUDA Graphs for pure decode batches".

For an H200 engine this means: **full graphs are only available if the attention
backend is FA3-shaped.** FlashInfer's SM90 MLA wrapper explicitly cannot be
captured for `plan()` — its own comment: "`plan()` copies its inputs to host
unconditionally, so it must stay outside graph capture", and it works around the
resulting D2H sync with `_PLAN_SLACK = 32` planned upper bounds plus a device-side
`_clamp_work_kv_end` Triton kernel. If your engine plans attention metadata on the
host per step, you have that same 1-sync-per-step cost and a graph break at every
batch-size change.

### 3.9 DP attention for MLA (row 20) — why it is not optional

MLA's cache is a latent per token, not per head, so TP attention gives you nothing
but an 8× duplication of the same KV. DeepSeek's production decode runs
**EP144 + DP144 with no TP for decode**, which also fixes `h_q = 128` (the value
that makes the attention kernel compute-bound on BF16). An H200 engine that TP-splits
attention:
* multiplies KV footprint by TP (against a 31.5 KB/token budget, §1),
* drops `h_q` per GPU, and [F] the compute:memory ratio `2·h_q·s_q` falls below the
  412 balance — you land on the memory-bound side of the roofline and lose the
  FlashMLA-oriented kernel's whole design point,
* and pays the DP cost anyway: vLLM's DP doc notes every DP rank must run "empty
  'dummy' forward passes" when it has no requests, so DP is not free either.

### 3.10 FP8 KV accuracy (row 23): what is actually published

FlashMLA's only statement of the accuracy trade-off is qualitative: 1×128 tile
quantization on the 512 non-RoPE dims, and the **64 RoPE dims deliberately left
unquantized** "as they are sensitive to precision loss". V4.1 then quantizes the
RoPE dims too (528 B/token, e8m0 scales every 32 values) — so V4.1's own author
believes RoPE is quantizable at 1/32 granularity. No end-to-end accuracy delta is
published anywhere I could find (see §7).

First-principles bound for E4M3 + 1×128 block scale: relative step 2⁻³ mantissa →
per-element error ≤ 2⁻⁴ = **6.25 %**, but the block scale makes the block max exact;
a 576-dim dot with independent errors gives ~2⁻⁴/√576 ≈ **0.26 %** rms. Per-tensor
`k_scale` (the only mode wired in vLLM's SM90 wrapper) removes the block-max
protection, so worst-case per-token error scales with the token's max/mean ratio —
that is the form **not** to ship.

### 3.11 Page size (row 24)

vLLM defaults to 16 (`vllm/config/cache.py:182 DEFAULT_BLOCK_SIZE = 16`), but the
SM90 FlashInfer MLA backend declares `get_supported_kernel_block_sizes() →
[MultipleOf(64)]`, so MLA forces 64. Consequences [F]: worst-case per-sequence
internal fragmentation goes from 15×528 B = **7.7 KB** to 63×528 B = **32.5 KB**,
and every prefix-cache hit/eviction granularity becomes 64 tokens. For a 1k-request
server that is ~30 MB of waste — irrelevant. For prefix caching it is not
irrelevant: 64-token granularity is a coarser unit than 16, which is why vLLM's
`prefix_match_unit` exists as a separate knob.

The `page_size=1` trick in the SM90 sparse path (top-k slot indices *are* the page
table, `causal=False`, one varlen row per query token) is a different thing — it
buys exact per-token sparsity at the cost of one work item per query token, and it
is the only way to express DSA top-k on a paged backend that has no native sparse
support.

---

## 4. Top 5 gaps a new engine most likely ships without

1. **Masked grouped GEMM for decode (row 11).** Without it, decode MoE needs a
   per-step D2H sync to learn per-expert token counts, which breaks CUDA graph
   capture and adds a sync per layer-batch. It exists on SM90 —
   `gemm.hpp:309 → sm90_m_grouped_fp8_gemm_masked_1d2d` — and almost nobody calls it
   because the *contiguous* API is the one in every tutorial.
2. **CUDA graphs as the default path, with a graph-capturable attention backend
   (row 16/§3.8).** 750 launches × 3.4 µs ≈ 2.55 ms/step of pure overhead. Full
   graphs require an FA3-shaped backend; FlashInfer/FlashMLA SM90 only capture pure
   decode. A Python engine that plans attention metadata on the host per step
   forfeits this permanently.
3. **EP communication-compute overlap: low-latency mode + two-batch overlap
   (rows 14, 19).** 192 µs of EP dispatch per decode step (EP128, H800) is
   comparable to the whole step's compute if left un-overlapped. DeepSeek's own
   answer is a 5-stage pipeline over two microbatches with the attention layer split
   in two; SGLang's `batch_overlap/` is the reference implementation.
4. **DP attention for MLA rather than TP (row 20).** Ships as TP because the model
   "fits" and TP is easier; costs NV× KV duplication and halves `h_q`, which moves
   the attention kernel to the memory-bound side of H200's 412 FLOP/B roofline.
5. **Pinning FlashMLA to `ba89a34` and therefore budgeting the missing SM100
   kernels (rows 7–9).** HEAD has zero Hopper code. Engineers pull `main`, hit a
   build/arch failure or a KV-format mismatch, and then rebuild an attention path
   from scratch — usually without warp specialization or the DSM crossover, at
   250 TFLOPS instead of 410.

Runner-up worth naming: **`set_maxnreg`/warp-specialized glue**. The engine's own
elementwise kernels (norm, rope, cast, scatter) run at ~1 warp per block with no
async pipelining; on H200 those are the kernels that serialize with the TMA-driven
GEMMs instead of overlapping them.

---

## 5. Measurable on H200 vs needs B200 / SM100

| Item | H200-measurable? | Why |
|---|---|---|
| TMA, warp specialization, clusters/DSM, PDL | **yes** | all SM90 features |
| FP8 GEMM (DeepGEMM SM90), masked + contiguous | **yes** | `sm90_*` impls present |
| FP8 sparse MLA decode/prefill (FlashMLA `ba89a34`) | **yes** | `csrc/kernels/sm90/**` |
| FP8 KV cache accuracy (per-tensor vs per-128-channel) | **yes** | SM90 kernels accept both layouts (one not wired in vLLM) |
| CUDA graphs, DP attention, TBO, EPLB, MTP | **yes** | engine-level |
| DeepEP LL/HT latency and bandwidth | **yes** | needs ≥2 nodes + RDMA to be meaningful |
| UE8M0 packed scales, `gran_k=32`, TN/NN/TT GEMM | **no — SM100** | `docs/scaling-factor-format.md` §4 dispatch table |
| `tcgen05` / `cta_group::2` / 2-SM MMA | **no — SM100** | PTX + CUTLASS |
| FP4 routed-expert GEMM (`m_grouped_fp4_*`) | **no — SM100** | DeepGEMM SM90 branch is FP8-only |
| FP4 KV cache (V4.1 288 B/token) | **no — SM100** | FlashMLA HEAD only |
| Fused norm/RoPE/attn/RoPE/cast | **no — SM100** | HEAD instantiations are `sm100/` only |
| MX-mode indexer logits (FP4 Q/KV) | **no — SM100** | `attention.hpp:92,123` |
| Anything measured at 1350–1460 TFLOPS in current FlashMLA READMEs | **no — B200** | those README numbers are B200/CUDA 13.3 |

---

## 6. How to spend the first H200 hour (falsifiable checks)

1. `python -c "import flash_mla; print(flash_mla.__version__)"` at pin `ba89a34`,
   then run `tests/test-sparse-decode.py` and confirm ~410 TFLOPS-class numbers on
   H200 (they were measured on H800; H200 has 1.43× the bandwidth and the same
   compute, so a *bandwidth-bound* kernel should beat H800 while a compute-bound one
   should not).
2. Read the checkpoint config for `num_attention_heads` and confirm which
   instantiation (`h64` vs `h128`) runs → tells you whether DSM crossover is real
   (§3.2). This flips ~1.6× on the attention kernel.
3. `DG_PRINT_CONFIGS=1` on a decode-shaped `m_grouped_fp8_gemm_nt_masked` call and
   check `block_m`: if M per expert < 206 the kernel is weight-bound (§1) and the
   fix is batching, not tile tuning.
4. Nsight-Systems one decode step and count kernels + measure gap between them;
   multiply gaps by launches to price the CUDA-graph row (16b) on your own graph.
5. Run the same step with `deep_gemm.set_pdl(True/False)` and with the EP LL/HT
   modes swapped; PDL and EP mode are the two cheapest single-flag wins.

---

## 7. Claims I could not verify

| Claim | Status |
|---|---|
| **DSV4.1-Flash layer count / head count / topk** | Not verified. All KV-capacity and roofline numbers in §1/§3.2 assume **61 layers** (V3/V4 family) and are written so the formula is visible. If V4.1 uses 64 heads, DSM crossover (row 3) does not apply. |
| **End-to-end accuracy cost of FP8 KV on Hopper** | **No published number exists** that I could find. FlashMLA gives only the qualitative "RoPE is sensitive to precision loss". The 6.25 %/0.26 % figures are my first-principles bounds, not measurements. |
| **GLM-5.3-Flash KDA on SM90** | FlashInfer ships KDA routines (`flashinfer/jit/_kda_jit_common.py`, `benchmarks/routines/kda.py`) and pre-generated `csrc/kda/bf16/cake_kda_*` kernels, but I found **no architecture statement** for them and no published SM90 KDA number. Must be built and run on the target. |
| **`sm90_fp8_paged_mqa_logits` matching V4.1's indexer numerics** | The SM90 indexer kernels are **non-MX only** (fp32 per-token KV scale, fp8 data). V4.1's indexer is FP4 per the model config; whether an fp8/bf16 indexer preserves index quality is unmeasured. |
| **FlashMLA SM90 `page_block_size` requirement** | The `ba89a34` Python interface exposes `page_block_size` without asserting a value; I could not fetch `tests/test-sparse-decode.py` at that ref (404) to confirm whether 64 is enforced. The 64 constraint I *did* verify is on the FlashInfer/vLLM SM90 path (`MultipleOf(64)`). |
| **H200 SMs = 132** | Standard Hopper SXM spec, not read off a datasheet table in this session (the H200 page lists only TFLOPS/bandwidth). All occupancy percentages assume 132. |
| **DeepGEMM's 1550 TFLOPS on H800** | From the README's 2025.04.18 news item — predates the 2025.07 refactor and the SM90 `1d2d` impls, so treat as an upper reference, not a current SM90 number. |
| **"2.6× lower numerical error" for FA3 FP8** | Published in the FA3 paper abstract; I did not read the measurement methodology (block quantization + incoherent processing are both required for it). |
| **Which exact vLLM/SGLang commit the paths belong to** | Paths verified against `main` as fetched today (2026-10-24) for vLLM/SGLang/FlashInfer/FA3/DeepGEMM/DeepEP; FlashMLA paths verified against `ba89a34` because `main` no longer has `sm90/`. Line numbers drift. |

---

## 8. Reproduction

```bash
# tree listings (exact paths, at the commit I cite)
gh api 'repos/deepseek-ai/DeepGEMM/git/trees/HEAD?recursive=1' --jq '.tree[].path'
gh api 'repos/deepseek-ai/FlashMLA/git/trees/ba89a3466e9470ad08ab39738d4e7bb66989e1e7?recursive=1'
gh api 'repos/vllm-project/vllm/git/trees/HEAD?recursive=1'
# normative scale-format doc
gh api 'repos/deepseek-ai/DeepGEMM/contents/docs/scaling-factor-format.md' -H 'Accept: application/vnd.github.raw'
# Hopper FP8 sparse deep-dive (410 vs 250 TFLOPS)
gh api 'repos/deepseek-ai/FlashMLA/contents/docs/20250929-hopper-fp8-sparse-deep-dive.md?ref=ba89a34' -H 'Accept: application/vnd.github.raw'
# DeepSeek production shape: EP144/DP144, 73.7k / 14.8k tok/s per node
gh api 'repos/deepseek-ai/open-infra-index/contents/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md' -H 'Accept: application/vnd.github.raw'
```

First-principles numbers in this file were computed with
`BW = 4.8e12`, `FP8 = 1979e12`, `BF16 = 989e12`, `L = 61`, `topk = 2048`,
`528 B/token/layer`, `h_q = 128`, `d_k = 576`, `d_v = 512`, `BLOCK_N = 128`,
`132` SMs. Every derived figure in §2 reproduces from those constants alone.
