// Standalone check of the production argmax and optional diagnostic capture.
// The cache tasks run on SM80+. CUTLASS's argmax named barrier requires SM90+.
#include "tasks/blackwell/argmax_sm100.cuh"
#include "tasks/ampere/argmax.cuh"
#include "tasks/hopper/v41_index_hopper.cuh"
#include "tasks/hopper/v41_kv_gather_hopper.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { auto e = (call); if (e != cudaSuccess) { \
  fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(1); } } while (0)

constexpr int V = 512, ROWS = 256, START = 2048;
using BF = kernel::bfloat16;

__global__ void index_logits(uint8_t const *q, float const *w, uint8_t const *k, float const *sf, BF *logits) {
  kernel::v41_index_logits_hopper_impl<BF, 32, 128, 64>(
      q, w, k + blockIdx.x * 64 * 128, sf + blockIdx.x * 64, logits + blockIdx.x * 64);
}

__global__ void index_topk(BF const *logits, int *selected) {
  kernel::v41_index_topk_hopper_impl<BF, 1152, 512, 1152>(logits, selected);
}

__global__ void gather(uint8_t const *swa, int const *selected, uint8_t const *cache, BF *rows, int const *meta) {
  kernel::v41_kv_gather_hopper_impl<BF, 512, 128, 128, 512, 1152, 64>(
      swa, selected, cache, rows, meta, meta + 2, meta + 4);
}

void stale_cache_regression() {
  uint8_t *q, *k, *cache, *swa;
  float *weights, *scales;
  BF *logits, *rows;
  int *selected, *meta;
  CHECK(cudaMalloc(&q, 32 * 128)); CHECK(cudaMalloc(&k, 1152 * 128));
  CHECK(cudaMalloc(&cache, 1152 * 528)); CHECK(cudaMalloc(&swa, 128 * 528));
  CHECK(cudaMalloc(&weights, 32 * sizeof(float))); CHECK(cudaMalloc(&scales, 1152 * sizeof(float)));
  CHECK(cudaMalloc(&logits, 1152 * sizeof(BF))); CHECK(cudaMalloc(&rows, 640 * 512 * sizeof(BF)));
  CHECK(cudaMalloc(&selected, 512 * sizeof(int))); CHECK(cudaMalloc(&meta, 5 * sizeof(int)));
  // First token of a new request: no ratio-2 compressed row has been written.
  int host_meta[] = {0, 1, 0, 1, 1};
  std::vector<float> host_weights(32, 1.0f);
  CHECK(cudaMemcpy(meta, host_meta, sizeof(host_meta), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(weights, host_weights.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemset(q, 0x38, 32 * 128)); // E4M3 1.0
  CHECK(cudaMemset(swa, 0, 128 * 528));
  constexpr int smem = (32 * 129 + 64 * 128) * 4;
  CHECK(cudaFuncSetAttribute(index_logits, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  std::vector<BF> fresh(640 * 512), stale(640 * 512), reset(640 * 512);
  for (int request = 0; request < 3; request++) {
    if (request != 1) { // reset all sequence-owned caches, including request 0
      CHECK(cudaMemset(k, 0, 1152 * 128));
      CHECK(cudaMemset(scales, 0, 1152 * sizeof(float)));
      CHECK(cudaMemset(cache, 0, 1152 * 528));
    } else {
      // A previous request's future row survives the allocator-only reset.
      CHECK(cudaMemset(k + 1000 * 128, 0x38, 128));
      float one = 1.0f;
      CHECK(cudaMemcpy(scales + 1000, &one, sizeof(one), cudaMemcpyHostToDevice));
      CHECK(cudaMemset(cache + 1000 * 528, 0x38, 512));
      CHECK(cudaMemset(cache + 1000 * 528 + 512, 127, 16)); // UE8M0 1.0
    }
    index_logits<<<18, 128, smem>>>(q, weights, k, scales, logits);
    index_topk<<<1, 128, 256 * 4 + 32 * 4 + 512 * 8 + 16>>>(logits, selected);
    gather<<<1, 128>>>(swa, selected, cache, rows, meta);
    CHECK(cudaGetLastError());
    auto &result = request == 0 ? fresh : request == 1 ? stale : reset;
    CHECK(cudaMemcpy(result.data(), rows, result.size() * sizeof(BF), cudaMemcpyDeviceToHost));
  }
  bool changed = false;
  for (int i = 0; i < 640 * 512; i++) {
    changed |= fresh[i].storage != stale[i].storage;
    if (fresh[i].storage != reset[i].storage) std::exit(5);
  }
  if (!changed) std::exit(6);
  CHECK(cudaFree(q)); CHECK(cudaFree(k)); CHECK(cudaFree(cache)); CHECK(cudaFree(swa));
  CHECK(cudaFree(weights)); CHECK(cudaFree(scales)); CHECK(cudaFree(logits)); CHECK(cudaFree(rows));
  CHECK(cudaFree(selected)); CHECK(cudaFree(meta));
  printf("stale index cache changes gathered rows; request reset restores fresh rows bit for bit\n");
}

template<int TASKS>
__global__ void partial(BF const *in, BF *val, long long *idx) {
  constexpr int C = V / TASKS;
  kernel::argmax_partial_sm100_kernel<BF, 1, C, TASKS, V>(
      in + blockIdx.x * C, val + blockIdx.x, idx + blockIdx.x, 1, blockIdx.x * C);
}

template<int TASKS>
__global__ void reduce(BF const *val, long long const *idx, long long *out) {
  kernel::argmax_reduce_kernel<BF, 1, V / TASKS, TASKS>(val, idx, out, 1);
}

template<int TASKS>
void run(int threads) {
  BF *in, *val;
  long long *idx, *out;
  int *step;
  CHECK(cudaMalloc(&in, ROWS * V * sizeof(BF)));
  CHECK(cudaMalloc(&val, TASKS * sizeof(BF)));
  CHECK(cudaMalloc(&idx, TASKS * sizeof(long long)));
  CHECK(cudaMalloc(&out, ROWS * sizeof(long long)));
  CHECK(cudaMalloc(&step, sizeof(int)));
  std::vector<BF> logits(ROWS * V);
  std::vector<long long> expected(ROWS), first(ROWS), second(ROWS);
  for (int r = 0; r < ROWS; r++) {
    for (int c = 0; c < V; c++) logits[r * V + c] = BF(-2.0f);
    expected[r] = (r * 13 + 7) % V;
    logits[r * V + expected[r]] = BF(1.0078125f);
    logits[r * V + (expected[r] + 19) % V] = BF(1.0f);
  }
  CHECK(cudaMemcpy(in, logits.data(), logits.size() * sizeof(BF), cudaMemcpyHostToDevice));
#ifdef MPK_CAPTURE_LOGITS
  uint16_t *trace;
  CHECK(cudaMalloc(&trace, ROWS * V * sizeof(BF)));
  CHECK(cudaMemcpyToSymbol(kernel::v41_diagnostic_logits, &trace, sizeof(trace)));
  CHECK(cudaMemcpyToSymbol(kernel::v41_diagnostic_step, &step, sizeof(step)));
#endif
  for (int request = 0; request < 2; request++) {
#ifdef MPK_CAPTURE_LOGITS
    CHECK(cudaMemset(trace, 0xff, ROWS * V * sizeof(BF)));
#endif
    for (int r = 0; r < ROWS; r++) {
      int pos = START + r - 1;
      CHECK(cudaMemcpy(step, &pos, sizeof(pos), cudaMemcpyHostToDevice));
      partial<TASKS><<<TASKS, threads, 1024>>>(in + r * V, val, idx);
      CHECK(cudaGetLastError());
      reduce<TASKS><<<1, 128, 1024>>>(val, idx, out + r);
      CHECK(cudaGetLastError());
    }
    auto &ids = request == 0 ? first : second;
    CHECK(cudaMemcpy(ids.data(), out, ROWS * sizeof(long long), cudaMemcpyDeviceToHost));
    if (ids != expected) std::exit(2);
#ifdef MPK_CAPTURE_LOGITS
    std::vector<BF> captured(ROWS * V);
    CHECK(cudaMemcpy(captured.data(), trace, ROWS * V * sizeof(BF), cudaMemcpyDeviceToHost));
    for (int i = 0; i < ROWS * V; i++) {
      if (captured[i].storage != logits[i].storage) std::exit(3);
    }
#endif
  }
  if (first != second) std::exit(4);
  CHECK(cudaFree(in)); CHECK(cudaFree(val)); CHECK(cudaFree(idx));
  CHECK(cudaFree(out)); CHECK(cudaFree(step));
#ifdef MPK_CAPTURE_LOGITS
  CHECK(cudaFree(trace));
#endif
  printf("tasks=%d threads=%d: 0/256 differing ids", TASKS, threads);
#ifdef MPK_CAPTURE_LOGITS
  printf("; logits checked bit for bit");
#endif
  printf("\n");
}

int main() {
  stale_cache_regression();
#ifndef MPK_CACHE_ONLY
  run<1>(128); run<128>(128);
  run<1>(256); run<128>(256); // Hopper's worker has 256 threads, argmax uses 128
#endif
}
