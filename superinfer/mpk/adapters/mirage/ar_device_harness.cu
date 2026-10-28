// Standalone launcher for the oneshot allreduce's tile task (ar_device_check.py): tasks/hopper/allreduce.cuh's
// nvshmem_oneshot_allreduce (AR_HCPOST 0) or nvshmem_oneshot_allreduce_hc_post (1) at AR_WORLD ranks emulated on one
// card. Rank r is CTAs [r * AR_TILES, (r + 1) * AR_TILES), tile t its CTA t, each running the task with RANK = r
// over its tile's AR_COLS columns of a [AR_BATCH, AR_TILES * AR_COLS] partial. NVSHMEM is a shim: the symmetric heap
// is one allocation of AR_WORLD copies (ar_heap + pe * ar_stride); nvshmem_ptr maps an address of the calling rank's
// copy into the peer's, and nvshmemx_putmem_signal_nbi_warp is NVSHMEM's P2P path (nvshmemi_common_device.cuh:
// the warp copies into the peer, syncs, and lane 0 runs __threadfence_system and atomicAdd_system on the peer's
// signal). MPK_AR_STAMP records thread 0's clock64 at each phase boundary. AR_BATCH, AR_TILES, AR_HCPOST, AR_WORLD
// and MPK_MAX_NUM_BATCHED_TOKENS come from -D; -DMPK_AR_LL builds the LL exchange (patch 0056).
#include <cuda_runtime.h>

#include <cstdint>

#include "device_host/nvshmem_types.h"
#include "device_host_transport/nvshmem_common_transport.h"
#include "harness_launch.cuh"

#define AR_COLS 128
#define AR_HIDDEN (AR_TILES * AR_COLS)
#define AR_HC 4
#define AR_PHASES 6
#define AR_CTAS (AR_WORLD * AR_TILES)

__device__ char *ar_heap;
__device__ size_t ar_stride;
__device__ long long ar_t[AR_CTAS * AR_PHASES];

__device__ int ar_hold_cta = -1, ar_site[AR_CTAS];  // the chain's held CTA (ar_chain) and each CTA's site
__device__ long long ar_hold_ns;

__device__ __forceinline__ void ar_stamp(int phase) {
  if (threadIdx.x == 0) {
    ar_t[blockIdx.x * AR_PHASES + phase] = clock64();
  }
  // the chain's hold: the held CTA, at site a, waits between its stores and its reads (every thread)
  if (phase == 2 && blockIdx.x == ar_hold_cta && ar_site[blockIdx.x] == 0) {
    unsigned long long g0, g1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
    do {
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
    } while (g1 - g0 < static_cast<unsigned long long>(ar_hold_ns));
  }
}
#define MPK_AR_STAMP(phase) ar_stamp(phase)

__device__ __forceinline__ void *nvshmem_ptr(void const *mine, int pe) {
  int const me = blockIdx.x / AR_TILES;
  return ar_heap + pe * ar_stride + (static_cast<char const *>(mine) - (ar_heap + me * ar_stride));
}

__device__ __forceinline__ void nvshmemx_putmem_signal_nbi_warp(void *dest, void const *src, size_t bytes,
                                                                uint64_t *sig, uint64_t value, int op, int pe) {
  int const lane = threadIdx.x % 32;
  uint16_t *d = static_cast<uint16_t *>(nvshmem_ptr(dest, pe));
  uint16_t const *s = static_cast<uint16_t const *>(src);
  for (size_t i = lane; i < bytes / 2; i += 32) {
    d[i] = s[i];
  }
  __syncwarp();
  if (lane == 0) {
    __threadfence_system();
    atomicAdd_system(static_cast<unsigned long long *>(nvshmem_ptr(sig, pe)), static_cast<unsigned long long>(value));
  }
  __syncwarp();
}

// the NVLS tile allreduce's names, which allreduce.cuh's nvshmem_tile_allreduce parses and this harness never runs
template <int N> struct ConstInt {};
namespace nvshmemx {
enum class tile_coll_algo_t { NVLS_ONE_SHOT_PULL_NBI };
template <class... A> __device__ int make_shape(A...) { return 0; }
template <class... A> __device__ int make_stride(A...) { return 0; }
template <class... A> __device__ int make_layout(A...) { return 0; }
template <class T, class L> struct Tensor {
  __device__ Tensor(T *, L) {}
};
template <class S, class D, class X, tile_coll_algo_t ALGO, class... R> __device__ int tile_sum_reduce_block(R...) {
  return 0;
}
}  // namespace nvshmemx

#include "tasks/hopper/allreduce.cuh"

using kernel::bfloat16;
constexpr int SLOT = AR_BATCH * AR_COLS;
// one tile's buffer in T, as wire.py sizes it: the WORLD slots, 32 trailing T (the signal or the LL epoch), and with
// MPK_AR_LL the WORLD * SLOT LL words
#ifdef MPK_AR_LL
constexpr int TILE_T = AR_WORLD * SLOT * 5 + 32;
#else
constexpr int TILE_T = AR_WORLD * SLOT + 32;
#endif

struct Args {
  bfloat16 const *partial;         // [WORLD][BATCH, HIDDEN]
  bfloat16 *out;                   // [WORLD][BATCH, HIDDEN]: x, or with AR_HCPOST the pre_apply's y
  bfloat16 const *trunk;           // [WORLD][BATCH * HC, HIDDEN]
  float const *post, *comb, *pre;  // [BATCH, HC], [BATCH, HC * HC], [BATCH, HC]
  bfloat16 *trunk_out;             // [WORLD][BATCH * HC, HIDDEN]
  int rows;
};

template <int RANK> __device__ void tile_task(Args const &a, int tile) {
  bfloat16 *buffer = reinterpret_cast<bfloat16 *>(ar_heap + RANK * ar_stride) + tile * TILE_T;
  size_t const plane = static_cast<size_t>(AR_BATCH) * AR_HIDDEN;
  bfloat16 const *in = a.partial + RANK * plane + tile * AR_COLS;
#if AR_HCPOST
  size_t const tplane = plane * AR_HC;
  kernel::nvshmem_oneshot_allreduce_hc_post<bfloat16, AR_BATCH, AR_COLS, AR_HIDDEN, AR_WORLD, RANK, AR_HC, AR_HIDDEN>(
      in, buffer, a.trunk + RANK * tplane + tile * AR_COLS, a.post, a.comb, a.pre,
      a.trunk_out + RANK * tplane + tile * AR_COLS, a.out + RANK * plane + tile * AR_COLS, a.rows, a.rows);
#else
  kernel::nvshmem_oneshot_allreduce<bfloat16, AR_BATCH, AR_COLS, AR_HIDDEN, AR_WORLD, RANK>(
      in, buffer, a.out + RANK * plane + tile * AR_COLS, a.rows);
#endif
}

__global__ void ar_kernel(Args a) {
  static_assert(AR_WORLD == 4, "the rank dispatch below");
  int const rank = blockIdx.x / AR_TILES, tile = blockIdx.x % AR_TILES;
  switch (rank) {
    case 0: tile_task<0>(a, tile); break;
    case 1: tile_task<1>(a, tile); break;
    case 2: tile_task<2>(a, tile); break;
    case 3: tile_task<3>(a, tile); break;
  }
}

// The chain (ar_chain): two oneshot sites, a and b (own buffers), `passes` times in ONE launch, no host barrier
// between them, ordered only as the step graph orders them on each rank: a rank's site s of pass p starts when that
// rank's tasks of the site before it (b of pass p - 1, or a of pass p) have all finished (its event: AR_TILES tile
// tasks). So a rank's lap p + 1 stores into a site's buffer come after every rank's lap p reads of it (each rank's
// next site needs every rank's stores, which follow that rank's own reads). Rank r's CTA k runs tile k of a but tile
// (k + r) % AR_TILES of b, so (as the graph's workers) the CTA that reads a tile of a and the CTAs whose stores into
// b release the next lap of it differ across ranks, and hold_rank's CTA of tile 0 waits hold_ns at site a between
// its stores and its reads (ar_stamp phase 2): only the per-rank site ordering keeps the other ranks' lap p + 1
// stores into that tile after its lap p reads. Plain allreduce only.
__device__ unsigned int ar_done[2 * AR_WORLD];  // per site and rank: tile tasks finished

struct ChainArgs {
  bfloat16 const *partial;  // [passes][2][WORLD][BATCH, HIDDEN]
  bfloat16 *out;            // [passes][2][WORLD][BATCH, HIDDEN]
  int const *rows;          // [passes]
  int passes;
};

template <int RANK> __device__ void chain_task(ChainArgs const &a, int tile) {
  size_t const plane = static_cast<size_t>(AR_BATCH) * AR_HIDDEN;
  for (int p = 0; p < a.passes; p++) {
    for (int s = 0; s < 2; s++) {
      if (threadIdx.x == 0) {
        unsigned int const need = AR_TILES * (s == 0 ? p : p + 1);
        while (atomicAdd(&ar_done[(1 - s) * AR_WORLD + RANK], 0u) < need) {
        }
        ar_site[blockIdx.x] = s;
      }
      __syncthreads();
      int const t = s == 0 ? tile : (tile + RANK) % AR_TILES;  // see above: no CTA alone chains a's reuse
      bfloat16 *buffer = reinterpret_cast<bfloat16 *>(ar_heap + RANK * ar_stride) + (s * AR_TILES + t) * TILE_T;
      size_t const at = (static_cast<size_t>(p * 2 + s) * AR_WORLD + RANK) * plane + t * AR_COLS;
      kernel::nvshmem_oneshot_allreduce<bfloat16, AR_BATCH, AR_COLS, AR_HIDDEN, AR_WORLD, RANK>(
          a.partial + at, buffer, a.out + at, a.rows[p]);
      __syncthreads();
      if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(&ar_done[s * AR_WORLD + RANK], 1u);
      }
    }
  }
}

__global__ void chain_kernel(ChainArgs a) {
  int const rank = blockIdx.x / AR_TILES, tile = blockIdx.x % AR_TILES;
  switch (rank) {
    case 0: chain_task<0>(a, tile); break;
    case 1: chain_task<1>(a, tile); break;
    case 2: chain_task<2>(a, tile); break;
    case 3: chain_task<3>(a, tile); break;
  }
}

__global__ void clock_kernel(long long *clk, long long *ns, long long spin_ns) {
  unsigned long long g0, g1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  long long const c0 = clock64();
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  } while (g1 - g0 < static_cast<unsigned long long>(spin_ns));
  *clk = clock64() - c0;
  *ns = static_cast<long long>(g1 - g0);
}

static void *up(void const *host, size_t bytes) {
  void *dev = nullptr;
  cudaMalloc(&dev, bytes);
  if (host != nullptr) {
    cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice);
  } else {
    cudaMemset(dev, 0, bytes);
  }
  return dev;
}

// The ranks' CTAs spin on each other, so every launch is cooperative: all AR_CTAS resident at once, or the launch
// fails (cudaErrorCooperativeLaunchTooLarge) instead of hanging.
// `passes` launches on one zeroed heap, as consecutive passes of the step graph: pass p reads partial[p] and
// rows[p] (its pass rows) and writes out[p] and trunk_out[p] (the trunk, post, comb and pre are the same every pass).
// flush_mb > 0: memset that many MB before each launch (cold L2). stamps [passes][CTAS][PHASES] clock64; *mhz the SM
// clock measured right after (a 200 ms busy kernel first). Returns the CUDA error.
extern "C" int ar_run(int passes, int const *rows, void const *partial, void *out, void const *trunk,
                      void const *post, void const *comb, void const *pre, void *trunk_out, int flush_mb,
                      long long *stamps, double *mhz) {
  size_t const plane = static_cast<size_t>(AR_BATCH) * AR_HIDDEN, n = AR_WORLD * plane, tn = n * AR_HC;
  size_t const stride = static_cast<size_t>(AR_TILES) * TILE_T * sizeof(bfloat16);
  char *heap = static_cast<char *>(up(nullptr, AR_WORLD * stride));
  cudaMemcpyToSymbol(ar_heap, &heap, sizeof(heap));
  cudaMemcpyToSymbol(ar_stride, &stride, sizeof(stride));
  int const no_hold = -1;
  cudaMemcpyToSymbol(ar_hold_cta, &no_hold, sizeof(no_hold));
  void *dp = up(nullptr, n * 2), *dout = up(nullptr, n * 2), *dtrunk = up(trunk, tn * 2), *dtout = up(nullptr, tn * 2);
  void *dpost = up(post, AR_BATCH * AR_HC * 4), *dcomb = up(comb, AR_BATCH * AR_HC * AR_HC * 4);
  void *dpre = up(pre, AR_BATCH * AR_HC * 4);
  void *flush = flush_mb > 0 ? up(nullptr, static_cast<size_t>(flush_mb) << 20) : nullptr;
  long long *dc = static_cast<long long *>(up(nullptr, 16)), clk = 0, ns = 1;
  // 200 ms busy first: the SM clock up from idle before the passes
  SI_CUDA_LAUNCH(clock_kernel<<<1, 1>>>(dc, dc + 1, 200000000));
  int rc = 0;
  for (int p = 0; p < passes && rc == 0; p++) {
    cudaMemcpy(dp, static_cast<char const *>(partial) + p * n * 2, n * 2, cudaMemcpyHostToDevice);
    if (flush != nullptr) {
      cudaMemset(flush, p & 0xff, static_cast<size_t>(flush_mb) << 20);
    }
    Args a{static_cast<bfloat16 const *>(dp), static_cast<bfloat16 *>(dout), static_cast<bfloat16 const *>(dtrunk),
           static_cast<float const *>(dpost), static_cast<float const *>(dcomb), static_cast<float const *>(dpre),
           static_cast<bfloat16 *>(dtout), rows[p]};
    void *args[] = {&a};
    rc = cudaLaunchCooperativeKernel(reinterpret_cast<void const *>(ar_kernel), AR_CTAS, 128, args);
    if (rc == 0) {
      rc = cudaDeviceSynchronize();
    }
    cudaMemcpyFromSymbol(stamps + static_cast<size_t>(p) * AR_CTAS * AR_PHASES, ar_t,
                         sizeof(long long) * AR_CTAS * AR_PHASES);
    cudaMemcpy(static_cast<char *>(out) + p * n * 2, dout, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(static_cast<char *>(trunk_out) + p * tn * 2, dtout, tn * 2, cudaMemcpyDeviceToHost);
  }
  SI_CUDA_LAUNCH(clock_kernel<<<1, 1>>>(dc, dc + 1, 2000000));
  cudaMemcpy(&clk, dc, 8, cudaMemcpyDeviceToHost);
  cudaMemcpy(&ns, dc + 1, 8, cudaMemcpyDeviceToHost);
  *mhz = 1e3 * static_cast<double>(clk) / static_cast<double>(ns);
  for (void *q : {static_cast<void *>(heap), dp, dout, dtrunk, dtout, dpost, dcomb, dpre, static_cast<void *>(dc)}) {
    cudaFree(q);
  }
  if (flush != nullptr) {
    cudaFree(flush);
  }
  return rc != 0 ? rc : static_cast<int>(cudaDeviceSynchronize());
}

// The chain above on a zeroed heap of two sites: one cooperative launch. partial and out [passes][2][WORLD][BATCH,
// HIDDEN] bf16; rows [passes]. Returns the CUDA error.
extern "C" int ar_chain(int passes, int const *rows, void const *partial, void *out, int hold_rank,
                        long long hold_ns) {
  size_t const plane = static_cast<size_t>(AR_BATCH) * AR_HIDDEN, n = static_cast<size_t>(passes) * 2 * AR_WORLD * plane;
  size_t const stride = 2 * static_cast<size_t>(AR_TILES) * TILE_T * sizeof(bfloat16);
  char *heap = static_cast<char *>(up(nullptr, AR_WORLD * stride));
  cudaMemcpyToSymbol(ar_heap, &heap, sizeof(heap));
  cudaMemcpyToSymbol(ar_stride, &stride, sizeof(stride));
  unsigned int zero[2 * AR_WORLD] = {};
  cudaMemcpyToSymbol(ar_done, zero, sizeof(zero));
  int const hold = hold_rank * AR_TILES;
  cudaMemcpyToSymbol(ar_hold_cta, &hold, sizeof(hold));
  cudaMemcpyToSymbol(ar_hold_ns, &hold_ns, sizeof(hold_ns));
  void *dp = up(partial, n * 2), *dout = up(nullptr, n * 2), *drows = up(rows, passes * sizeof(int));
  ChainArgs a{static_cast<bfloat16 const *>(dp), static_cast<bfloat16 *>(dout), static_cast<int const *>(drows),
              passes};
  void *args[] = {&a};
  int rc = cudaLaunchCooperativeKernel(reinterpret_cast<void const *>(chain_kernel), AR_CTAS, 128, args);
  if (rc == 0) {
    rc = cudaDeviceSynchronize();
  }
  if (rc == 0) {
    cudaMemcpy(out, dout, n * 2, cudaMemcpyDeviceToHost);
  }
  for (void *q : {static_cast<void *>(heap), dp, dout, drows}) {
    cudaFree(q);
  }
  return rc;
}

extern "C" char const *ar_error_name(int rc) { return cudaGetErrorName(static_cast<cudaError_t>(rc)); }
