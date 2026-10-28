// Actual Engram task implementations, launched through the MPK TaskDesc pointer boundary.
#include "v41_engram_hopper.cuh"
#include "mirage/persistent_kernel/runtime_header.h"
#include "harness_launch.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

using mirage::runtime::FullTaskDesc;
using mirage::runtime::TaskDesc;
using kernel::bfloat16;

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return int(e); } } while (0)

__global__ void ngram_kernel(TaskDesc task, int const *qo, int const *kv, int const *last) {
  kernel::v41_engram_ngram_hopper_impl<1, 3, 2, 64>(
      task.input_ptrs[0], task.input_ptrs[1], task.output_ptrs[0], qo, kv, last);
}
__global__ void hash_kernel(TaskDesc task) {
  kernel::v41_engram_hash_hopper_impl<1, 3, 2>(task.input_ptrs[0], task.input_ptrs[1], task.output_ptrs[0]);
}
__global__ void gather_kernel(TaskDesc task) {
  kernel::v41_engram_gather_host_hopper_impl<bfloat16, 1, 4, 256, true, ENGRAM_START, ENGRAM_ROWS>(
      task.input_ptrs[0], task.input_ptrs[1], task.input_ptrs[2], task.output_ptrs[0]);
}

TaskDesc descriptor(void *a, void *b, void *c, void *out) {
  FullTaskDesc full{};
  full.num_inputs = c ? 3 : 2;
  full.num_outputs = 1;
  full.inputs[0].base_ptr = a;
  full.inputs[1].base_ptr = b;
  if (c) full.inputs[2].base_ptr = c;
  full.outputs[0].base_ptr = out;
  return TaskDesc(full);
}

static int probe(void *host, size_t bytes, size_t codes_offset, size_t scales_offset,
                 int alias_mode, int known, int id, int sliced, void *capture) {
  int ro, same, tables;
  CHECK(cudaDeviceGetAttribute(&ro, cudaDevAttrHostRegisterReadOnlySupported, 0));
  CHECK(cudaDeviceGetAttribute(&same, cudaDevAttrCanUseHostPointerForRegisteredMem, 0));
  CHECK(cudaDeviceGetAttribute(&tables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, 0));
  printf("ENGRAM-ATTR: read_only=%d host_va=%d host_page_tables=%d\n", ro, same, tables);
  if (!same && !alias_mode) return 100;
  void *reg1 = host, *reg2 = nullptr;
  size_t reg1_bytes = bytes, reg2_bytes = 0;
  if (sliced) {
    size_t code = size_t(host) + codes_offset + size_t(id - ENGRAM_START) * 256;
    size_t scale = size_t(host) + scales_offset + size_t(id - ENGRAM_START) * 8;
    size_t lo1 = code / 4096 * 4096, hi1 = (code + 256 + 4095) / 4096 * 4096;
    size_t lo2 = scale / 4096 * 4096, hi2 = (scale + 8 + 4095) / 4096 * 4096;
    reg1 = (void *)lo1;
    reg1_bytes = hi1 - lo1;
    if (lo2 <= hi1 && lo1 <= hi2) {
      size_t lo = lo1 < lo2 ? lo1 : lo2, hi = hi1 > hi2 ? hi1 : hi2;
      reg1 = (void *)lo;
      reg1_bytes = hi - lo;
    } else {
      reg2 = (void *)lo2;
      reg2_bytes = hi2 - lo2;
    }
  }
  CHECK(cudaHostRegister(reg1, reg1_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
  if (reg2) CHECK(cudaHostRegister(reg2, reg2_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
  void *alias1, *alias2;
  CHECK(cudaHostGetDevicePointer(&alias1, reg1, 0));
  if (reg2) { CHECK(cudaHostGetDevicePointer(&alias2, reg2, 0)); } else alias2 = alias1;
  char *codes = (char *)host + codes_offset, *scales = (char *)host + scales_offset;
  if (alias_mode) {
    codes = (char *)(size_t(alias1) + size_t(codes) - size_t(reg1));
    scales = (char *)(size_t(alias2) + size_t(scales) - size_t(reg2 ? reg2 : reg1));
  }
  printf("ENGRAM-POINTER: host=%p device=%p alias=%d sliced=%d\n", reg1, alias1, alias_mode, sliced);
  fflush(stdout);
  long long ht[] = {5}, hc[] = {3, 5, 7, 11, 13, 17, 19,
                               ENGRAM_START, ENGRAM_START + 11, ENGRAM_START + 24, ENGRAM_START + 41};
  int hl[16]; for (int i = 0; i < 16; i++) hl[i] = i;
  int hq[] = {0, 1}, hk[] = {0, 1}, hp[] = {1};
  long long *tokens, *windows, *constants;
  int *lut, *qo, *kv, *last, *ids;
  bfloat16 *out;
#define COPY(p, h) CHECK(cudaMalloc(&p, sizeof(h))); CHECK(cudaMemcpy(p, h, sizeof(h), cudaMemcpyHostToDevice))
  COPY(tokens, ht); COPY(constants, hc); COPY(lut, hl); COPY(qo, hq); COPY(kv, hk); COPY(last, hp);
#undef COPY
  CHECK(cudaMalloc(&windows, 3 * sizeof(long long)));
  CHECK(cudaMalloc(&ids, 4 * sizeof(int)));
  CHECK(cudaMalloc(&out, 4 * 256 * sizeof(bfloat16)));
  SI_CUDA_LAUNCH(ngram_kernel<<<1, 256>>>(descriptor(tokens, lut, nullptr, windows), qo, kv, last));
  CHECK(cudaDeviceSynchronize());
  long long hw[3]; CHECK(cudaMemcpy(hw, windows, sizeof(hw), cudaMemcpyDeviceToHost));
  if (hw[0] != 5 || hw[1] != 2 || hw[2] != 2) return 101;
  SI_CUDA_LAUNCH(hash_kernel<<<1, 256>>>(descriptor(windows, constants, nullptr, ids)));
  CHECK(cudaDeviceSynchronize());
  int hi[4]; CHECK(cudaMemcpy(hi, ids, sizeof(hi), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 4; i++) {
    long long h = hw[0] * hc[0];
    for (int j = 1; j <= i / 2 + 1; j++) h ^= hw[j] * hc[j];
    if (hi[i] != h % hc[3 + i] + hc[7 + i]) return 102;
  }
  if (known) {
    for (int i = 0; i < 4; i++) hi[i] = id;
    CHECK(cudaMemcpy(ids, hi, sizeof(hi), cudaMemcpyHostToDevice));
  }
  SI_CUDA_LAUNCH(gather_kernel<<<1, 256>>>(descriptor(ids, codes, scales, out)));
  CHECK(cudaDeviceSynchronize());
  bfloat16 ho[4 * 256]; CHECK(cudaMemcpy(ho, out, sizeof(ho), cudaMemcpyDeviceToHost));
  if (capture) std::memcpy(capture, ho, sizeof(ho));
  else for (int i = 0; i < 4 * 256; i++) if (float(ho[i]) != (known && id == -1 ? 0.0f : 1.0f)) return 103;
  CHECK(cudaHostUnregister(reg1));
  if (reg2) CHECK(cudaHostUnregister(reg2));
  for (auto p : {(void *)tokens, (void *)windows, (void *)constants, (void *)lut,
                 (void *)qo, (void *)kv, (void *)last, (void *)ids, (void *)out}) CHECK(cudaFree(p));
  puts("ENGRAM-DEVICE-CASE: PASS ngram/hash/gather via TaskDesc");
  return 0;
}

extern "C" int engram_probe(void *host, size_t bytes, size_t codes_offset, size_t scales_offset,
                             int alias_mode, int known, int id, int sliced) {
  return probe(host, bytes, codes_offset, scales_offset, alias_mode, known, id, sliced, nullptr);
}

extern "C" int engram_probe_rows() { return ENGRAM_START == 0 ? ENGRAM_ROWS : 0; }

extern "C" int engram_probe_capture(void *host, size_t bytes, size_t codes_offset, size_t scales_offset,
                                     int alias_mode, int id, void *capture) {
  if (!capture || id < ENGRAM_START || (long long)id - ENGRAM_START >= ENGRAM_ROWS) return 104;
  size_t row = size_t(id - ENGRAM_START);
  if (codes_offset > bytes || scales_offset > bytes ||
      (row + 1) * 256 > bytes - codes_offset || (row + 1) * 8 > bytes - scales_offset) return 105;
  return probe(host, bytes, codes_offset, scales_offset, alias_mode, 1, id, 1, capture);
}
