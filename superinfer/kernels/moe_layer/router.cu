// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Fused DeepSeek-V4 router for decode: BF16 gate GEMM to FP32 logits, then the
// sqrtsoftplus / noaux_tc top-6 of vLLM's _dsv4_topk_kernel, in one launch.
// The top-6 math reproduces that Triton kernel's PTX (ex2.approx exp,
// libdevice log, sqrt.approx, min-index ties, div.full scale) so equal logits
// give equal ids and weights.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {
constexpr int kExperts = 384;
constexpr int kHidden = 5120;
constexpr int kTopK = 6;
constexpr int kMaxRows = 8;
// Gate GEMM on tensor cores: a warp's m16n8k16 MMAs take 8 experts (n) by up
// to 8 rows (m; rows 8-15 are zero) over a K slice. A CTA's 8 warps split its
// slice; kSplits CTAs split K, so 48 expert groups x 4 = 192 CTAs.
constexpr int kGroupExperts = 8;
constexpr int kSplits = 4;
constexpr int kWarps = 8;
constexpr int kCtas = kExperts / kGroupExperts * kSplits;
constexpr int kSteps = kHidden / 32 / kSplits / kWarps;  // 32-wide K steps: 5.
constexpr int kPerLane = kExperts / 32;  // Experts per lane in the top-6.

__device__ inline void wait_previous_grid() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ inline void launch_dependents() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

__device__ inline uint4 load_stream(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// Reads another CTA's same-launch writes from L2: a volatile asm with a memory
// clobber so it stays after the arrival barrier.
__device__ inline float load_l2(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}

// d += A * B for rows a (row g = lane / 4; rows 8-15 zero) and experts b.
__device__ inline void mma(float (&d)[4], uint32_t a0, uint32_t a2, uint32_t b0,
                           uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}

__device__ inline float ex2_approx(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ inline float sqrt_approx(float x) {
  float y;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ inline float div_full(float a, float b) {
  float y;
  asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

// sqrt(softplus) as _dsv4_topk_kernel computes it.
__device__ inline float route_weight(float logit) {
  float e = ex2_approx(__fmul_rn(logit, 1.44269502f));
  float soft = logit > 20.0f ? logit : logf(__fadd_rn(1.0f, e));
  return sqrt_approx(soft);
}

// Unsigned key with the order of non-NaN floats; -0.0 and +0.0 compare equal
// as in Triton. 0 is below every key.
__device__ inline uint32_t order_key(float v) {
  uint32_t b = __float_as_uint(__fadd_rn(v, 0.0f));
  return b & 0x80000000u ? ~b : b | 0x80000000u;
}

// bias_vl for the five image sentinel ids, else bias.
__device__ inline const float* row_bias(const float* bias, const float* bias_vl,
                                        const void* input_ids, bool ids64,
                                        int64_t sentinel_lo, int row) {
  if (!bias_vl) return bias;
  int64_t token = ids64 ? static_cast<const int64_t*>(input_ids)[row]
                        : static_cast<const int32_t*>(input_ids)[row];
  return token >= sentinel_lo && token < sentinel_lo + 5 ? bias_vl : bias;
}

// Route weight and selection key of one expert.
__device__ inline void score(float logit, float bias, float& weight,
                             uint32_t& key) {
  weight = route_weight(logit);
  float c = __fadd_rn(weight, bias);
  key = order_key(c == c ? c : -1e30f);
}

// One warp selects one row's top-6; key/weight[j] is expert lane + 32 j.
__device__ void select_row(uint32_t (&key)[kPerLane],
                           const float (&weight)[kPerLane], float scale,
                           int row, float* topk_weights, int* topk_ids) {
  const int lane = threadIdx.x & 31;
  float picked[kTopK];
  int ids[kTopK];
  for (int slot = 0; slot < kTopK; ++slot) {
    uint32_t best = key[0];
    for (int j = 1; j < kPerLane; ++j) best = max(best, key[j]);
    best = __reduce_max_sync(~0u, best);
    unsigned candidate = kExperts;
    for (int j = kPerLane - 1; j >= 0; --j)
      if (key[j] == best) candidate = lane + 32 * j;
    const int id = static_cast<int>(__reduce_min_sync(~0u, candidate));
    float w = 0.0f;
    for (int j = 0; j < kPerLane; ++j)
      if (j == id >> 5) {
        w = weight[j];
        if (lane == (id & 31)) key[j] = 0;
      }
    picked[slot] = __shfl_sync(~0u, w, id & 31);
    ids[slot] = id;
  }
  // Triton's 8-slot butterfly (offsets 4, 2, 1); slots 6 and 7 are zero.
  float sum = __fadd_rn(__fadd_rn(__fadd_rn(picked[0], picked[4]), picked[2]),
                        __fadd_rn(__fadd_rn(picked[1], picked[5]), picked[3]));
  float factor = div_full(scale, sum > 0.0f ? sum : 1.0f);
  if (lane < kTopK) {
    float mine = picked[0];
    int id = ids[0];
    for (int s = 1; s < kTopK; ++s)
      if (lane == s) {
        mine = picked[s];
        id = ids[s];
      }
    topk_weights[row * kTopK + lane] = __fmul_rn(factor, mine);
    topk_ids[row * kTopK + lane] = id;
  }
}

// scratch: FP32 partial logits [kSplits][kMaxRows][kExperts], then a uint32
// arrival counter that the last CTA resets.
__global__ void __launch_bounds__(kWarps * 32)
    fused_router(const __nv_bfloat16* x, const __nv_bfloat16* gate,
                 const float* bias, const float* bias_vl, const void* input_ids,
                 bool ids64, int64_t sentinel_lo, float scale, int rows,
                 float* scratch, float* topk_weights, int* topk_ids) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int group = blockIdx.x / kSplits, split = blockIdx.x % kSplits;
  // Lane (g, t) holds K columns 8t..8t+7 of each 32-wide step for expert g
  // and row g: one consistent permutation of K for both MMA operands.
  const size_t k = size_t(split * kWarps + warp) * kSteps * 32 + 8 * t;
  const uint4* w = reinterpret_cast<const uint4*>(
      gate + size_t(group * kGroupExperts + g) * kHidden + k);
  uint4 weights[kSteps];
  for (int i = 0; i < kSteps; ++i) weights[i] = load_stream(w + 4 * i);
  wait_previous_grid();
  const uint4* xr = reinterpret_cast<const uint4*>(x + size_t(g) * kHidden + k);
  float d[4] = {};
#pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    uint4 v = g < rows ? __ldg(xr + 4 * i) : make_uint4(0, 0, 0, 0);
    mma(d, v.x, v.y, weights[i].x, weights[i].y);
    mma(d, v.z, v.w, weights[i].z, weights[i].w);
  }
  __shared__ float part[kWarps][kMaxRows][kGroupExperts];
  part[warp][g][2 * t] = d[0];
  part[warp][g][2 * t + 1] = d[1];
  __syncthreads();
  if (threadIdx.x < kMaxRows * kGroupExperts) {
    const int r = threadIdx.x / kGroupExperts, e = threadIdx.x % kGroupExperts;
    float sum = part[0][r][e];
    for (int i = 1; i < kWarps; ++i) sum = __fadd_rn(sum, part[i][r][e]);
    if (r < rows)
      scratch[(split * kMaxRows + r) * kExperts + group * kGroupExperts + e] =
          sum;
    __threadfence();
  }
  __shared__ bool last;
  __syncthreads();
  if (threadIdx.x == 0) {
    auto* arrived =
        reinterpret_cast<unsigned*>(scratch + kSplits * kMaxRows * kExperts);
    last = atomicAdd(arrived, 1u) == kCtas - 1;
    if (last) *arrived = 0;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int r = warp; r < rows; r += kWarps) {
    const float* use =
        row_bias(bias, bias_vl, input_ids, ids64, sentinel_lo, r);
    float logit[kPerLane], weight[kPerLane];
    uint32_t key[kPerLane];
    for (int j = 0; j < kPerLane; ++j) {
      const float* p = scratch + r * kExperts + lane + 32 * j;
      logit[j] = load_l2(p);
      for (int i = 1; i < kSplits; ++i)
        logit[j] = __fadd_rn(logit[j], load_l2(p + i * kMaxRows * kExperts));
    }
    for (int j = 0; j < kPerLane; ++j)
      score(logit[j], use[lane + 32 * j], weight[j], key[j]);
    select_row(key, weight, scale, r, topk_weights, topk_ids);
  }
  launch_dependents();
}

// Test entry: route precomputed FP32 logits with the same top-6 code.
__global__ void route_logits(const float* logits, const float* bias,
                             const float* bias_vl, const void* input_ids,
                             bool ids64, int64_t sentinel_lo, float scale,
                             int rows, float* topk_weights, int* topk_ids) {
  const int row = blockIdx.x * kWarps + (threadIdx.x >> 5);
  if (row >= rows) return;
  const float* use =
      row_bias(bias, bias_vl, input_ids, ids64, sentinel_lo, row);
  float weight[kPerLane];
  uint32_t key[kPerLane];
  for (int j = 0; j < kPerLane; ++j) {
    const int e = (threadIdx.x & 31) + 32 * j;
    score(logits[row * kExperts + e], use[e], weight[j], key[j]);
  }
  select_row(key, weight, scale, row, topk_weights, topk_ids);
}
}  // namespace

extern "C" size_t router_scratch_bytes() {
  return (kSplits * kMaxRows * kExperts + 1) * sizeof(float);
}

// bias_vl and input_ids may be null (no image routing); ids64 selects int64
// input ids, else int32. pdl sets programmatic stream serialization so the
// weight stream overlaps the previous kernel.
extern "C" int launch_fused_router(const void* x, const void* gate,
                                   const void* bias, const void* bias_vl,
                                   const void* input_ids, int ids64,
                                   int64_t sentinel_lo, float scale, int rows,
                                   void* scratch, void* topk_weights,
                                   void* topk_ids, int pdl, void* stream) {
  if (rows < 1 || rows > kMaxRows || (bias_vl && !input_ids))
    return cudaErrorInvalidValue;
  cudaLaunchConfig_t config = {};
  config.gridDim = kCtas;
  config.blockDim = kWarps * 32;
  config.stream = static_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attribute;
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = pdl ? 1 : 0;
  return cudaLaunchKernelEx(
      &config, fused_router, static_cast<const __nv_bfloat16*>(x),
      static_cast<const __nv_bfloat16*>(gate), static_cast<const float*>(bias),
      static_cast<const float*>(bias_vl), input_ids, bool(ids64), sentinel_lo,
      scale, rows, static_cast<float*>(scratch),
      static_cast<float*>(topk_weights), static_cast<int*>(topk_ids));
}

extern "C" int launch_route_logits(const void* logits, const void* bias,
                                   const void* bias_vl, const void* input_ids,
                                   int ids64, int64_t sentinel_lo, float scale,
                                   int rows, void* topk_weights, void* topk_ids,
                                   void* stream) {
  if (rows < 1 || (bias_vl && !input_ids)) return cudaErrorInvalidValue;
  route_logits<<<(rows + kWarps - 1) / kWarps, kWarps * 32, 0,
                 static_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(logits), static_cast<const float*>(bias),
      static_cast<const float*>(bias_vl), input_ids, bool(ids64), sentinel_lo,
      scale, rows, static_cast<float*>(topk_weights),
      static_cast<int*>(topk_ids));
  return cudaGetLastError();
}
