// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Torch binding of router.cu's fused router for the serving flag.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

extern "C" size_t router_scratch_bytes();
extern "C" int launch_fused_router(const void* x, const void* gate,
                                   const void* bias, const void* bias_vl,
                                   const void* input_ids, int ids64,
                                   int64_t sentinel_lo, float scale, int rows,
                                   void* scratch, void* topk_weights,
                                   void* topk_ids, int pdl, void* stream);

namespace {
const void* ptr(const std::optional<torch::Tensor>& t) {
  return t ? t->data_ptr() : nullptr;
}

void fused_router(const torch::Tensor& x, const torch::Tensor& gate,
                  const torch::Tensor& bias,
                  const std::optional<torch::Tensor>& bias_vl,
                  const std::optional<torch::Tensor>& input_ids,
                  int64_t sentinel_lo, double scale, torch::Tensor& scratch,
                  torch::Tensor& topk_weights, torch::Tensor& topk_ids,
                  bool pdl) {
  TORCH_CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(gate.is_contiguous() && gate.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(scratch.nbytes() >= router_scratch_bytes());
  TORCH_CHECK(topk_weights.scalar_type() == torch::kFloat32);
  TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32);
  bool ids64 = input_ids && input_ids->scalar_type() == torch::kInt64;
  int status = launch_fused_router(
      x.data_ptr(), gate.data_ptr(), bias.data_ptr(), ptr(bias_vl),
      ptr(input_ids), ids64, sentinel_lo, static_cast<float>(scale),
      static_cast<int>(x.size(0)), scratch.data_ptr(), topk_weights.data_ptr(),
      topk_ids.data_ptr(), pdl, c10::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(status == 0, "launch_fused_router failed: ", status);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("scratch_bytes", &router_scratch_bytes);
  m.def("fused_router", &fused_router);
}
