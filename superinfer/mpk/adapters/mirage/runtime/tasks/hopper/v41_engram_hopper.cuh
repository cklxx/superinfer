// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/utils.cuh"
#include "v41_kv_common_hopper.cuh"
#include <cuda_fp8.h>
#include <stdint.h>

// ============ DeepSeek-V4.1 Engram, host-resident tables (docs/reports/engram-host-resident.md) ============
//
// Three tasks; the fourth Engram op, the KV projection, runs on the existing linear tasks. A fourth task makes the
// decoder's windows.
//
// ngram   the request's token buffer int64 [requests, MAX_SEQ_LEN] (the runtime's `tokens`: the prompt, then each
//         sampled token at its position, this step's at step ..) and the tokenizer's compression lut int32 [vocab]
//         ->  windows int64 [ROWS, ORDER]: row t of the step at pos = kv_len - num_tokens + t (request 0's paged-KV
//         metadata, as the store tasks), window[r] = lut[tokens[pos - r]], lut[PAD] where pos - r < 0 (DeepInfer
//         prepare_tensor_input_zos.py:188). Rows past num_tokens are left as they are. builders/engram.py
//         build_ngram_op; the CPU twin is adapters/cpu/runtime.py _engram_ngram.
// hash    windows int64 [BATCH, ORDER] (compressed token ids, newest first) and the layer's constants int64
//         [ORDER multipliers | (ORDER-1)*HEADS primes | (ORDER-1)*HEADS row offsets]  ->  ids int32
//         [BATCH, (ORDER-1)*HEADS]. builders/engram.py NgramHashMapping.hash_ids: products token*multiplier,
//         a running XOR from order 2 up, each order's XOR modulo each head's prime, plus that head's row offset.
//         Text tokens only: the host path's image mask (-1 rows) has no device producer.
// gather  ids int32 [BATCH, IDS]; a table of ROWS rows in PINNED HOST MEMORY, read zero-copy through its mapped
//         address (cudaHostRegisterMapped): FP8 E4M3 codes [ROWS, DIM] with UE8M0 scales [ROWS, DIM/32] (the
//         release's fp8_row32 storage), or BF16 [ROWS, DIM]  ->  rows bf16 [BATCH, IDS, DIM]. Id -1 gives a zero
//         row. ROW_START is the table's first row id (0 for a whole host table).
// gate    hidden bf16 [BATCH, HC, HIDDEN], kv bf16 [BATCH, HC+1, HIDDEN], q/k weights bf16 [HC, HIDDEN]  ->
//         bf16 [BATCH, HC, HIDDEN]: tile_kernels engram_gate_ref, as adapters/cpu/runtime.py engram_gate (fp32
//         reductions; unweighted norms; sign(0) = 0, so gate(0) = 1/2).
// One task each, any blockDim.x that is a multiple of 32. The gate uses 3 * 32 floats of dynamic shared memory.

namespace kernel {

template <int BATCH, int ORDER, int HEADS>
__device__ __forceinline__ void v41_engram_hash_hopper_impl(void const *windows_ptr,
                                                            void const *constants_ptr,
                                                            void *ids_ptr) {
  static_assert(ORDER >= 2 && HEADS >= 1, "Engram hash needs order >= 2 and a head");
  long long const *windows = static_cast<long long const *>(windows_ptr);
  long long const *mult = static_cast<long long const *>(constants_ptr);
  long long const *primes = mult + ORDER;
  long long const *offsets = primes + (ORDER - 1) * HEADS;
  int *ids = static_cast<int *>(ids_ptr);
  constexpr int OUT = (ORDER - 1) * HEADS;
  for (int i = threadIdx.x; i < BATCH * OUT; i += blockDim.x) {
    int const b = i / OUT, slot = i % OUT, order = slot / HEADS + 1; // order-th XOR, 1-based
    long long h = windows[b * ORDER] * mult[0];
    for (int j = 1; j <= order; j++) {
      h ^= windows[b * ORDER + j] * mult[j];
    }
    ids[i] = static_cast<int>(h % primes[slot] + offsets[slot]);
  }
}

__device__ __forceinline__ float v41_engram_e4m3(uint8_t code) {
  __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
  return __half2float(*reinterpret_cast<__half *>(&h));
}

// 2^(s - 127); s = 0 is the FP32 subnormal 2^-127 (v41_packed_ue8m0's rule).
__device__ __forceinline__ float v41_engram_ue8m0(uint32_t s) {
  return s ? __int_as_float(static_cast<int>(s << 23)) : __int_as_float(0x00400000);
}

template <typename T, int BATCH, int IDS, int DIM, bool PACKED, int ROW_START, int TABLE_ROWS>
__device__ __forceinline__ void v41_engram_gather_host_hopper_impl(void const *ids_ptr,
                                                                   void const *table_ptr,
                                                                   void const *scale_ptr,
                                                                   void *rows_ptr) {
  static_assert(!PACKED || DIM % 32 == 0, "an FP8 row has one scale per 32 columns");
  static_assert(TABLE_ROWS > 0 && ROW_START >= 0, "a gather needs a nonempty table range");
  int const *ids = static_cast<int const *>(ids_ptr);
  T *rows = static_cast<T *>(rows_ptr);
  for (int i = threadIdx.x; i < BATCH * IDS * DIM; i += blockDim.x) {
    int const id = ids[i / DIM], col = i % DIM;
    float value = 0.0f;
    if (id != -1 && (id < ROW_START || static_cast<long long>(id) - ROW_START >= TABLE_ROWS)) {
      // Always active under -DNDEBUG; trap avoids an unchecked read or a silent zero row.
      asm volatile("trap;");
    }
    if (id >= 0) {
      size_t const row = static_cast<size_t>(id - ROW_START);
      if (PACKED) {
        uint8_t const *codes = static_cast<uint8_t const *>(table_ptr);
        uint8_t const *scales = static_cast<uint8_t const *>(scale_ptr);
        value = v41_engram_e4m3(codes[row * DIM + col]) * v41_engram_ue8m0(scales[row * (DIM / 32) + col / 32]);
      } else {
        value = static_cast<float>(static_cast<T const *>(table_ptr)[row * DIM + col]);
      }
    }
    rows[i] = T(value);
  }
}

// Sums of three per-thread partials over the block; every thread gets the totals. red: 3 * 32 floats.
__device__ __forceinline__ float3 v41_engram_block_sum3(float a, float b, float c, float *red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    a += __shfl_xor_sync(0xffffffff, a, o);
    b += __shfl_xor_sync(0xffffffff, b, o);
    c += __shfl_xor_sync(0xffffffff, c, o);
  }
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
  if (lane == 0) {
    red[warp] = a;
    red[32 + warp] = b;
    red[64 + warp] = c;
  }
  __syncthreads();
  float3 total = make_float3(0.0f, 0.0f, 0.0f);
  for (int w = 0; w < warps; w++) {
    total.x += red[w];
    total.y += red[32 + w];
    total.z += red[64 + w];
  }
  __syncthreads(); // red is reused by the next stream
  return total;
}

template <typename T, int BATCH, int HC, int HIDDEN, int EPS_BITS, int CLAMP_BITS>
__device__ __forceinline__ void v41_engram_gate_hopper_impl(void const *hidden_ptr,
                                                            void const *kv_ptr,
                                                            void const *q_weight_ptr,
                                                            void const *k_weight_ptr,
                                                            void *out_ptr) {
  T const *hidden = static_cast<T const *>(hidden_ptr);
  T const *kv = static_cast<T const *>(kv_ptr);
  T const *qw = static_cast<T const *>(q_weight_ptr);
  T const *kw = static_cast<T const *>(k_weight_ptr);
  T *out = static_cast<T *>(out_ptr);
  extern __shared__ char smem[];
  float *red = reinterpret_cast<float *>(smem);
  float const eps = __int_as_float(EPS_BITS), clamp = __int_as_float(CLAMP_BITS);
  for (int stream = 0; stream < BATCH * HC; stream++) {
    int const b = stream / HC, s = stream % HC;
    T const *x = hidden + static_cast<size_t>(stream) * HIDDEN;
    T const *k = kv + (static_cast<size_t>(b) * (HC + 1) + s) * HIDDEN;
    T const *v = kv + (static_cast<size_t>(b) * (HC + 1) + HC) * HIDDEN;
    float xx = 0.0f, kk = 0.0f, dot = 0.0f;
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
      float const xi = static_cast<float>(x[i]), ki = static_cast<float>(k[i]);
      xx += xi * xi;
      kk += ki * ki;
      dot += (xi * static_cast<float>(qw[s * HIDDEN + i])) * (ki * static_cast<float>(kw[s * HIDDEN + i]));
    }
    float3 const sums = v41_engram_block_sum3(xx, kk, dot, red);
    float const d = sums.z * rsqrtf(sums.x / HIDDEN + eps) * rsqrtf(sums.y / HIDDEN + eps) * rsqrtf(float(HIDDEN));
    float const sign = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
    float const gate = 1.0f / (1.0f + __expf(-sign * sqrtf(fmaxf(fabsf(d), clamp))));
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
      out[static_cast<size_t>(stream) * HIDDEN + i] = T(static_cast<float>(x[i]) + gate * static_cast<float>(v[i]));
    }
  }
}

template <int ROWS, int ORDER, int PAD, int PAGE_SIZE>
__device__ __forceinline__ void
    v41_engram_ngram_hopper_impl(void const *tokens_ptr,
                                 void const *lut_ptr,
                                 void *windows_ptr,
                                 int const *qo_indptr_buffer_ptr,
                                 int const *paged_kv_indptr_buffer_ptr,
                                 int const *paged_kv_last_page_len_buffer_ptr) {
  static_assert(ORDER >= 2 && ROWS >= 1, "Engram windows need order >= 2 and a row");
  long long const *tokens = static_cast<long long const *>(tokens_ptr); // request 0's row
  int const *lut = static_cast<int const *>(lut_ptr);
  long long *windows = static_cast<long long *>(windows_ptr);
  int num_tokens, kv_len;
  v41_step<PAGE_SIZE>(qo_indptr_buffer_ptr, paged_kv_indptr_buffer_ptr,
                      paged_kv_last_page_len_buffer_ptr, num_tokens, kv_len);
  int const rows = num_tokens < ROWS ? num_tokens : ROWS;
  for (int i = threadIdx.x; i < rows * ORDER; i += blockDim.x) {
    int const t = i / ORDER, r = i % ORDER;
    int const pos = kv_len - num_tokens + t - r;
    windows[i] = lut[pos >= 0 ? tokens[pos] : PAD];
  }
}

} // namespace kernel
