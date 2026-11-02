// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host launcher for DeepGEMM's unchanged SM90 paged MQA logits kernel at
// next_n = 6: 3 rows a CTA on 2-CTA clusters (CLAIMS.md record 1). Mirrors
// sm90_fp8_paged_mqa_logits() in DeepGEMM's
// csrc/jit_kernels/impls/sm90_fp8_mqa_logits.hpp, whose compiled form only
// takes next_n in {1, 2, 4}. next_n6.py checks the header bytes before build.

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <deep_gemm/impls/sm90_fp8_paged_mqa_logits.cuh>

namespace {

constexpr int kNextN = 6, kNumHeads = 32, kHeadDim = 128;
constexpr int kNumKVMulticast = 2, kNextNPerCTA = kNextN / kNumKVMulticast;
constexpr int kNumQStages = 3, kNumKVStages = 3, kSplitKV = 256;
constexpr int kNumTMAThreads = 128, kMMAM = 64, kComputeBlockKV = 64;
constexpr int kNumMathThreads = kSplitKV / kMMAM * 128;

template <int kBlockKV>
void* kernel_ptr() {
  return reinterpret_cast<void*>(
      &deep_gemm::sm90_fp8_paged_mqa_logits<
          kNextN, kNumHeads, kHeadDim, kBlockKV, true, false, kNumQStages,
          kNumKVStages, kSplitKV, kNumTMAThreads, kNumMathThreads,
          kNumKVMulticast, float>);
}

int align_up(int x, int a) { return (x + a - 1) / a * a; }

CUtensorMapSwizzle swizzle_of(int mode) {
  switch (mode) {
    case 0:
      return CU_TENSOR_MAP_SWIZZLE_NONE;
    case 128:
      return CU_TENSOR_MAP_SWIZZLE_128B;
    default:
      TORCH_CHECK(false, "unsupported swizzle ", mode);
  }
}

// DeepGEMM's make_tma_{2,3}d_desc: dims inner first, strides in elements,
// smem inner dim forced to swizzle / elem size when swizzled.
CUtensorMap tma_desc(void* ptr, CUtensorMapDataType dtype, int elem, int rank,
                     const uint64_t* gdims, const uint64_t* gstrides,
                     uint32_t* sdims, int swizzle) {
  TORCH_CHECK(reinterpret_cast<uintptr_t>(ptr) % 16 == 0, "TMA base unaligned");
  cuuint64_t dims[3], strides[2];
  cuuint32_t box[3], estr[3] = {1, 1, 1};
  if (swizzle != 0) sdims[0] = swizzle / elem;
  for (int i = 0; i < rank; ++i) {
    dims[i] = gdims[i];
    box[i] = sdims[i];
  }
  for (int i = 0; i + 1 < rank; ++i) {
    strides[i] = gstrides[i] * elem;
    TORCH_CHECK(strides[i] % 16 == 0, "TMA stride not 16 B aligned");
  }
  CUtensorMap m;
  const CUresult r = cuTensorMapEncodeTiled(
      &m, dtype, rank, ptr, dims, strides, box, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle_of(swizzle),
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", int(r));
  return m;
}

}  // namespace

// q [B, 6, 32, 128] e4m3; kv_cache [blocks, block_kv, 1, 132] uint8 (K then
// fp32 scale per key, as vLLM's indexer cache); weights [B * 6, 32] fp32;
// context_lens [B, 6] int32; block_table [B, W] int32 with stride(1) == 1;
// schedule [num_sms / 2 + 1, 2] int32. Returns logits [B * 6, max_len] fp32,
// the same shape and row stride as DeepGEMM's fp8_fp4_paged_mqa_logits.
torch::Tensor paged_logits(torch::Tensor q, torch::Tensor kv_cache,
                           torch::Tensor weights, torch::Tensor context_lens,
                           torch::Tensor block_table, torch::Tensor schedule,
                           int64_t max_context_len, int64_t num_sms) {
  int dev = q.get_device();
  cudaDeviceProp prop;
  C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  TORCH_CHECK(prop.major == 9, "next_n6 launcher is SM90 only");
  TORCH_CHECK(q.dim() == 4 && q.size(1) == kNextN && q.size(2) == kNumHeads &&
                  q.size(3) == kHeadDim && q.is_contiguous() &&
                  q.scalar_type() == torch::kFloat8_e4m3fn,
              "q must be contiguous [B, 6, 32, 128] e4m3");
  const int batch = static_cast<int>(q.size(0));
  TORCH_CHECK(context_lens.dim() == 2 && context_lens.size(0) == batch &&
                  context_lens.size(1) == kNextN &&
                  context_lens.is_contiguous() &&
                  context_lens.scalar_type() == torch::kInt,
              "context_lens must be contiguous [B, 6] int32");
  TORCH_CHECK(weights.dim() == 2 && weights.size(0) == batch * kNextN &&
                  weights.size(1) == kNumHeads && weights.stride(1) == 1 &&
                  weights.scalar_type() == torch::kFloat,
              "weights must be [B * 6, 32] fp32");
  TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == batch &&
                  block_table.stride(1) == 1 &&
                  block_table.scalar_type() == torch::kInt,
              "block_table must be [B, W] int32, stride(1) == 1");
  TORCH_CHECK(kv_cache.dim() == 4 && kv_cache.size(2) == 1 &&
                  kv_cache.size(3) == kHeadDim + 4 &&
                  kv_cache.stride(1) == kHeadDim + 4 &&
                  kv_cache.stride(3) == 1 &&
                  kv_cache.scalar_type() == torch::kByte,
              "kv_cache must be [blocks, block_kv, 1, 132] uint8");
  const int num_kv_blocks = static_cast<int>(kv_cache.size(0));
  const int block_kv = static_cast<int>(kv_cache.size(1));
  TORCH_CHECK(block_kv == 32 || block_kv == 64, "block_kv must be 32 or 64");
  const int64_t kv_stride_bytes = kv_cache.stride(0);
  TORCH_CHECK(kv_stride_bytes % 4 == 0, "kv page stride not 4 B aligned");
  TORCH_CHECK(num_sms % kNumKVMulticast == 0, "num_sms must be even");
  TORCH_CHECK(schedule.dim() == 2 &&
                  schedule.size(0) == num_sms / kNumKVMulticast + 1 &&
                  schedule.size(1) == 2 && schedule.is_contiguous() &&
                  schedule.scalar_type() == torch::kInt,
              "schedule must be [num_sms / 2 + 1, 2] int32");

  const int stride_align = 1024 / 4;
  const int logits_stride = align_up(
      align_up(static_cast<int>(max_context_len), kSplitKV), stride_align);
  auto logits = torch::empty({batch * kNextN, logits_stride},
                             q.options().dtype(torch::kFloat));

  const uint64_t q_dims[2] = {
      kHeadDim, static_cast<uint64_t>(batch) * kNextN * kNumHeads};
  const uint64_t q_str[1] = {kHeadDim};
  uint32_t q_box[2] = {kHeadDim, kNextNPerCTA * kNumHeads};
  auto tm_q = tma_desc(q.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, 2,
                       q_dims, q_str, q_box, kHeadDim);

  uint8_t* kv = kv_cache.data_ptr<uint8_t>();
  const uint64_t kv_dims[3] = {kHeadDim, static_cast<uint64_t>(block_kv),
                               static_cast<uint64_t>(num_kv_blocks)};
  const uint64_t kv_str[2] = {kHeadDim, static_cast<uint64_t>(kv_stride_bytes)};
  uint32_t kv_box[3] = {kHeadDim, static_cast<uint32_t>(block_kv), 1};
  auto tm_kv = tma_desc(kv, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, 3, kv_dims,
                        kv_str, kv_box, kHeadDim);

  const uint64_t sc_dims[2] = {static_cast<uint64_t>(block_kv),
                               static_cast<uint64_t>(num_kv_blocks)};
  const uint64_t sc_str[1] = {static_cast<uint64_t>(kv_stride_bytes / 4)};
  uint32_t sc_box[2] = {static_cast<uint32_t>(block_kv), 1};
  auto tm_sc =
      tma_desc(kv + block_kv * kHeadDim, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, 2,
               sc_dims, sc_str, sc_box, 0);

  const uint64_t w_dims[2] = {kNumHeads, static_cast<uint64_t>(batch) * kNextN};
  const uint64_t w_str[1] = {static_cast<uint64_t>(weights.stride(0))};
  uint32_t w_box[2] = {kNumHeads, kNextNPerCTA};
  auto tm_w = tma_desc(weights.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4,
                       2, w_dims, w_str, w_box, 0);

  const int swz = kHeadDim * 8;
  const int q_stage = kNextNPerCTA * kNumHeads * kHeadDim;
  const int w_stage = align_up(kNextNPerCTA * kNumHeads * 4, swz);
  const int q_pipe =
      kNumQStages * (q_stage + w_stage) + align_up(kNumQStages * 8 * 2, swz);
  const int kv_stage = kComputeBlockKV * kHeadDim;
  const int sc_stage = align_up(kComputeBlockKV * 4, swz);
  const int kv_pipe = kNumKVStages * (kv_stage + sc_stage) +
                      align_up(kNumKVStages * 8 * 2, swz);
  const int num_math_wg = kNumMathThreads / 128;
  const int smem = q_pipe + num_math_wg * kv_pipe + num_math_wg * 2 * 8 + 4;
  TORCH_CHECK(smem <= prop.sharedMemPerBlockOptin, "smem ", smem, " too big");

  void* fn = block_kv == 32 ? kernel_ptr<32>() : kernel_ptr<64>();
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(num_sms), 1, 1);
  cfg.blockDim = dim3(kNumTMAThreads + kNumMathThreads, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = kNumKVMulticast;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;

  uint32_t b = batch, ls = logits_stride,
           bts = static_cast<uint32_t>(block_table.stride(0));
  const uint32_t* cl =
      reinterpret_cast<const uint32_t*>(context_lens.data_ptr<int>());
  float* out = logits.data_ptr<float>();
  const uint32_t* bt =
      reinterpret_cast<const uint32_t*>(block_table.data_ptr<int>());
  const uint32_t* idx = nullptr;
  const uint32_t* sm =
      reinterpret_cast<const uint32_t*>(schedule.data_ptr<int>());
  void* args[] = {&b,   &ls, &bts,  &cl,    &out,   &bt,
                  &idx, &sm, &tm_q, &tm_kv, &tm_sc, &tm_w};
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, fn, args));
  return logits.slice(-1, 0, max_context_len);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("paged_logits", &paged_logits);
}
