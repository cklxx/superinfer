// Microbench: cycles per 16-row W8A16 GEMV tile (K = 5120, T = 6) from shared memory.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
using bf16 = __nv_bfloat16;
constexpr int kThreads = WARPS * 32, kWarps = WARPS, kK = KK, kStride = kK + 8;

__device__ __forceinline__ float e8m0_to_float(uint8_t e) {
  return e == 0 ? __uint_as_float(0x00400000u) : __uint_as_float(uint32_t(e) << 23);
}
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t v16) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v16 & 0xFFFFu), __NV_E4M3);
  float2 f = __half22float2(*reinterpret_cast<__half2*>(&h));
  __nv_bfloat162 b = __float22bfloat162_rn(f);
  return *reinterpret_cast<uint32_t*>(&b);
}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v16) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v16 & 0xFFFFu), __NV_E4M3);
  return *reinterpret_cast<uint32_t*>(&h);
}
template <bool kF16, bool kVol = true>
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  if constexpr (!kVol)
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  else if constexpr (kF16)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// kVar 0: current (bf16 via f16->f32->bf16). 1: f16 weights (one cvt) x f16 act.
template <int kVar>
__device__ __forceinline__ void gemv(const uint8_t* tile, const uint16_t* act, float* red, float* out) {
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, cq = lane % 4;
  const uint8_t* wsc = tile + 16 * kK;
  const uint16_t* arow = act + g * kStride + 2 * cq;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  constexpr int kPerWarp = kK / 32 / kWarps;
#pragma unroll 4
  for (int qq = warp * kPerWarp; qq < (warp + 1) * kPerWarp; ++qq) {
    const uint4 w = *reinterpret_cast<const uint4*>(tile + qq * 512 + lane * 16);
    const float sg = e8m0_to_float(wsc[qq * 16 + g]);
    const float sg8 = e8m0_to_float(wsc[qq * 16 + g + 8]);
    const uint16_t* ak = arow + qq * 32;
    float tmp[4] = {0.f, 0.f, 0.f, 0.f};
    constexpr bool f16 = kVar == 1;
    auto cv = [](uint32_t x) { return f16 ? e4m3x2_to_f16x2(x) : e4m3x2_to_bf16x2(x); };
    const uint32_t a[4] = {cv(w.x), cv(w.x >> 16), cv(w.y), cv(w.y >> 16)};
    mma<f16, kVar < 2>(tmp, a, *reinterpret_cast<const uint32_t*>(ak), *reinterpret_cast<const uint32_t*>(ak + 8));
    const uint32_t a2[4] = {cv(w.z), cv(w.z >> 16), cv(w.w), cv(w.w >> 16)};
    mma<f16, kVar < 2>(tmp, a2, *reinterpret_cast<const uint32_t*>(ak + 16), *reinterpret_cast<const uint32_t*>(ak + 24));
    acc[0] += tmp[0] * sg; acc[1] += tmp[1] * sg; acc[2] += tmp[2] * sg8; acc[3] += tmp[3] * sg8;
  }
  if (kVar == 4) { out[tid] += acc[0] + acc[1] + acc[2] + acc[3]; return; }
  *reinterpret_cast<float4*>(red + (warp * 32 + lane) * 4) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  if (tid < 128) {
    const int row = tid / 8, tok = tid % 8, ln = (row % 8) * 4 + tok / 2, r = (row / 8) * 2 + (tok & 1);
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) sum += red[(w * 32 + ln) * 4 + r];
    out[tok * 16 + row] += sum;
  }
  __syncthreads();
}

template <int kVar>
__global__ void bench(const uint8_t* tile_g, const uint16_t* act_g, float* out, long long* cyc, int reps) {
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* tile = smem;
  uint16_t* act = reinterpret_cast<uint16_t*>(smem + 16 * kK + 16 * kK / 32);
  float* red = reinterpret_cast<float*>(act + 8 * kStride);
  for (int i = threadIdx.x; i < (16 * kK + 16 * kK / 32) / 16; i += kThreads)
    reinterpret_cast<uint4*>(tile)[i] = reinterpret_cast<const uint4*>(tile_g)[i];
  for (int i = threadIdx.x; i < 8 * kK; i += kThreads) act[(i / kK) * kStride + i % kK] = act_g[i];
  __syncthreads();
  for (int r = 0; r < reps; ++r) {
    long long t0 = clock64();
    gemv<kVar>(tile, act, red, out + blockIdx.x * 128);
    long long t1 = clock64();
    if (threadIdx.x == 0) cyc[blockIdx.x * reps + r] = t1 - t0;
  }
}

void run(int var, torch::Tensor tile, torch::Tensor act, torch::Tensor out, torch::Tensor cyc, int reps, int blocks) {
  const int smem = 16 * kK + 16 * kK / 32 + 8 * kStride * 2 + kThreads * 16;
  auto st = c10::cuda::getCurrentCUDAStream();
  #define V(n) if (var == n) { cudaFuncSetAttribute(bench<n>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); bench<n><<<blocks, kThreads, smem, st>>>(tile.data_ptr<uint8_t>(), (const uint16_t*)act.data_ptr(), out.data_ptr<float>(), reinterpret_cast<long long*>(cyc.data_ptr<int64_t>()), reps); return; }
  V(2) V(4)
  if (var == 0) {
    cudaFuncSetAttribute(bench<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    bench<0><<<blocks, kThreads, smem, st>>>(tile.data_ptr<uint8_t>(), (const uint16_t*)act.data_ptr(), out.data_ptr<float>(), reinterpret_cast<long long*>(cyc.data_ptr<int64_t>()), reps);
  } else {
    cudaFuncSetAttribute(bench<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    bench<1><<<blocks, kThreads, smem, st>>>(tile.data_ptr<uint8_t>(), (const uint16_t*)act.data_ptr(), out.data_ptr<float>(), reinterpret_cast<long long*>(cyc.data_ptr<int64_t>()), reps);
  }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }
