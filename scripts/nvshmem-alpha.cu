// NVSHMEM allreduce latency (alpha) on the node, for the bench's collective share of ITL (scripts/nvshmem-alpha.sh).
// Times the megakernel's own collectives at WORLD PEs, set up as the megakernel sets them up (scripts/nvshmem-selftest.cu):
//   nvls      kernel::nvshmem_tile_allreduce<bf16, 1, 128, 5120>: 40 tile blocks, block k on teams[k], as the 80
//             hidden-stream allreduces of a decode token (tasks/hopper/allreduce.cuh, NVLS_ONE_SHOT_PULL_NBI)
//   argmax    kernel::nvshmem_tile_allreduce<bf16, 1, 32, 32> on teams[0]: the slotted argmax's one allreduce
//   allgather MPK_ALLREDUCE=allgather (wire.py _allreduce): per tile, WORLD - 1 blocks each run
//             kernel::nvshmem_allgather_strided_put to one peer (signal ADD on the peer's counter), and one block
//             waits for the WORLD - 1 signals (>=, persistent_kernel.cuh) and runs kernel::reduction_kernel
//             (tasks/ampere/allreduce.cuh), as the put subtasks and the reduction task run on separate workers
//   oneshot   MPK_ALLREDUCE=oneshot (patch 0030): 40 tile blocks, block k runs kernel::nvshmem_oneshot_allreduce
//             <bf16, 1, 128, 5120, WORLD, PE> on its own [WORLD * 128 + 32] slice of a symmetric buffer per row, as
//             the megakernel's tile tasks: put to every peer with a signal, an inline wait, the local sum of WORLD
// Each timed launch runs ALLREDUCES (81) allreduces on their own symmetric rows (row it of src and dst), as a token's
// plan ops do, and one round's time / ALLREDUCES is one alpha sample. Two schedules per collective:
//   latency    (alpha_us) row it + 1's src is computed from row it's dst, as a token's next layer is from this
//              layer's output: a serial dependency on every PE, so a sample is one allreduce's latency
//   pipelined  every src filled before the launch and the allreduces issued back to back: the NVLS pull has an entry
//              barrier and no exit barrier, and the allgather puts do not wait, so this is steady-state throughput
// No src row is written while a peer may read it: a row is written before its allreduce's entry barrier (or, for
// allgather, before its puts), and every PE has finished the round before the next (nvshmem_barrier_all between).
// ROUNDS rounds after WARMUP; a sample is the slowest PE's; reported: the p50 over rounds. Every round checks every
// element of dst against the exact sum. Output: one NVSHMEM-ALPHA-JSON line (the report the bench reads) and the
// NVSHMEM-ALPHA verdict line, rank 0.
// `split` (argv[1], nvshmem-alpha.sh --variant split) times only the oneshot's phases instead, back to back in this
// launch with the same schedules: put (each tile put straight from src to every peer with a signal, the wait, the
// reset: no pack, no sum), pack-put (the oneshot's pack, put, wait and reset, no sum) and full (the oneshot), one
// `NVSHMEM-ALPHA <variant>: <us> p50 (<us> pipelined)` line each, then `NVSHMEM-ALPHA-SPLIT: PASS|FAIL ...` with
// pack = pack-put - put and sum = full - pack-put; full's sums are checked, put and pack-put write no dst.
// `ll` (argv[1], nvshmem-alpha.sh --variant ll) times only the oneshot, with this build's exchange: built with
// -DMPK_AR_LL (patch 0056) it is the LL protocol, else put + signal. One `NVSHMEM-ALPHA oneshot-<ll|put>: <us> p50
// (<us> pipelined), max |err| <e> ...` line; nvshmem-alpha.sh runs both builds and prints NVSHMEM-ALPHA-LL.
#include "../superinfer/mpk/adapters/mirage/harness_launch.cuh"

#include <mpi.h>
#include <nvshmem.h>
#include <nvshmemx.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "tasks/ampere/allreduce.cuh"
#include "tasks/hopper/allreduce.cuh"

constexpr int HIDDEN = 5120;          // the allreduce row, 10,240 B of bf16
#ifndef ALPHA_TILE
#define ALPHA_TILE 128                // wire.py ALLREDUCE_TILE_COLS; nvshmem-alpha.sh ALPHA_TILES builds others
#endif
constexpr int TILE = ALPHA_TILE;
static_assert(HIDDEN % TILE == 0, "whole tiles");
constexpr int TEAMS = HIDDEN / TILE;  // 40 tile tasks at 128 columns, task_offset 0..TEAMS - 1
constexpr int SLOTS = 32;             // the argmax allreduce row: WORLD * 1 * 8 lanes at world 4
constexpr int ALLREDUCES = 81;        // per decode token on a world-4 rank
constexpr int THREADS = 128;
constexpr int WARMUP = 3;
constexpr int ROUNDS = 20;

__host__ __device__ inline float value(int pe, int it, int col) {  // small integers: every bf16 sum is exact
  return float((pe + 1) * (1 + col % 4) + it % 5);
}

__global__ void fill(__nv_bfloat16 *src, int pe, int cols) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < ALLREDUCES * cols; i += gridDim.x * blockDim.x) {
    src[i] = __float2bfloat16(value(pe, i / cols, i % cols));
  }
}

__global__ void check(__nv_bfloat16 const *dst, int npes, int cols, float *max_err) {
  float err = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < ALLREDUCES * cols; i += gridDim.x * blockDim.x) {
    float want = 0.f;
    for (int p = 0; p < npes; p++) want += value(p, i / cols, i % cols);
    err = fmaxf(err, fabsf(__bfloat162float(dst[i]) - want));
  }
  atomicMax(reinterpret_cast<int *>(max_err), __float_as_int(err));  // err >= 0: int order is float order
}

// The latency schedule's dependency: row it + 1's src (n columns from col0) from row it's allreduce output, exactly
// value(pe, it + 1, col) when that output is right (a wrong sum carries into the next row and fails the check).
__device__ inline void chain(__nv_bfloat16 *next, __nv_bfloat16 const *out, int pe, int npes, int it, int col0, int n) {
  __syncthreads();
  for (int c = threadIdx.x; c < n; c += blockDim.x) {
    float sum = 0.f;
    for (int p = 0; p < npes; p++) sum += value(p, it, col0 + c);
    next[c] = __float2bfloat16(__bfloat162float(out[c]) - sum + value(pe, it + 1, col0 + c));
  }
  __syncthreads();
}

// block k on teams[k] reduces columns k * T .. k * T + T of each COLS-wide row: nvls <HIDDEN, TILE> on TEAMS blocks,
// argmax <SLOTS, SLOTS> on one
template <int COLS, int T, bool CHAIN>
__global__ void tile_allreduce(__nv_bfloat16 *src, __nv_bfloat16 *dst, nvshmem_team_t *teams, int pe, int npes) {
  int k = blockIdx.x;  // task_offset
  for (int it = 0; it < ALLREDUCES; it++) {
    size_t row = size_t(it) * COLS + k * T;
    kernel::nvshmem_tile_allreduce<__nv_bfloat16, 1, T, COLS>(src + row, dst + row, teams, k, 1);
    if (CHAIN && it + 1 < ALLREDUCES) chain(src + row + COLS, dst + row, pe, npes, it, k * T, T);
  }
}

// grid TEAMS * WORLD: block (k, j), j < WORLD - 1 puts tile k to the j-th other PE; j = WORLD - 1 reduces tile k.
// `launch` counts allgather launches from 1: the signal counters reach launch * (WORLD - 1), the done flags launch.
// CHAIN: the reducer writes row it + 1's src tile from its output and raises done[it][k]; the puts of row it + 1
// wait for it, as the kernel's put tasks wait on the previous layer.
template <int WORLD, int ME, bool CHAIN>
__global__ void allgather(__nv_bfloat16 *src, __nv_bfloat16 *dst, __nv_bfloat16 *buf, uint64_t *sig,
                          unsigned *done, unsigned launch) {
  int k = blockIdx.x / WORLD, j = blockIdx.x % WORLD;
  uint64_t expected = uint64_t(launch) * (WORLD - 1);
  for (int it = 0; it < ALLREDUCES; it++) {
    __nv_bfloat16 *s = src + size_t(it) * HIDDEN, *d = dst + size_t(it) * HIDDEN;
    __nv_bfloat16 *b = buf + size_t(it) * WORLD * HIDDEN;  // [WORLD, 1, HIDDEN]: slot p holds PE p's row
    uint64_t *counter = sig + it * TEAMS + k;
    if (j < WORLD - 1) {
      int peer = j < ME ? j : j + 1;
      if (CHAIN && it > 0) {
        if (threadIdx.x == 0)
          while (*reinterpret_cast<unsigned volatile *>(done + (it - 1) * TEAMS + k) < launch) {
          }
        __syncthreads();
        __threadfence();
      }
      kernel::nvshmem_allgather_strided_put<__nv_bfloat16, 1, TILE, HIDDEN>(b + ME * HIDDEN + k * TILE,
                                                                            s + k * TILE, counter, 0, peer, 1);
    } else {
      if (threadIdx.x == 0) nvshmem_signal_wait_until(counter, NVSHMEM_CMP_GE, expected);
      __syncthreads();
      kernel::reduction_kernel<__nv_bfloat16, WORLD, ME, 1, TILE, HIDDEN>(s + k * TILE, b + k * TILE, d + k * TILE, 1);
      if (CHAIN && it + 1 < ALLREDUCES) {
        chain(s + HIDDEN + k * TILE, d + k * TILE, ME, WORLD, it, k * TILE, TILE);
        __threadfence();
        if (threadIdx.x == 0) *reinterpret_cast<unsigned volatile *>(done + it * TEAMS + k) = launch;
      }
    }
  }
}

template <int WORLD, bool CHAIN>
static void launch_allgather(int pe, __nv_bfloat16 *src, __nv_bfloat16 *dst, __nv_bfloat16 *buf, uint64_t *sig,
                             unsigned *done, unsigned launch) {
  dim3 grid(TEAMS * WORLD);
  switch (pe) {
#define MPK_AG_CASE(P) \
  case P:                                                                                                \
    if constexpr (P < WORLD) SI_CUDA_LAUNCH(allgather<WORLD, P, CHAIN><<<grid, THREADS>>>(src, dst, buf, sig, done, launch)); \
    break;
    MPK_AG_CASE(0) MPK_AG_CASE(1) MPK_AG_CASE(2) MPK_AG_CASE(3)
    MPK_AG_CASE(4) MPK_AG_CASE(5) MPK_AG_CASE(6) MPK_AG_CASE(7)
#undef MPK_AG_CASE
  }
}

// oneshot: block k on tile k of each row, (row, tile)'s buffer slice [WORLD * TILE + 32] (the signal last, zeroed once:
// the task resets it after its wait).
#ifdef MPK_AR_LL
constexpr int ONESHOT_SLOTS = 5;  // the slots, then the LL words (wire.py _oneshot_buffer: 1 + AR_LL_WORDS)
#else
constexpr int ONESHOT_SLOTS = 1;
#endif
constexpr size_t oneshot_slice(int world) { return size_t(world) * TILE * ONESHOT_SLOTS + 32; }

template <int WORLD, int ME, bool CHAIN>
__global__ void oneshot(__nv_bfloat16 *src, __nv_bfloat16 *dst, __nv_bfloat16 *obuf) {
  int k = blockIdx.x;
  for (int it = 0; it < ALLREDUCES; it++) {
    size_t row = size_t(it) * HIDDEN + k * TILE;
    kernel::nvshmem_oneshot_allreduce<__nv_bfloat16, 1, TILE, HIDDEN, WORLD, ME>(
        src + row, obuf + (size_t(it) * TEAMS + k) * oneshot_slice(WORLD), dst + row, 1);
    if (CHAIN && it + 1 < ALLREDUCES) chain(src + row + HIDDEN, dst + row, ME, WORLD, it, k * TILE, TILE);
  }
}

// split's phases of the oneshot (kernel::nvshmem_oneshot_allreduce's exchange, then no sum): PACK 0 puts the src
// tile itself into the peers' slot ME, PACK 1 packs it into slot ME first, as the oneshot does
template <int WORLD, int ME, bool PACK, bool CHAIN>
__global__ void oneshot_exchange(__nv_bfloat16 *src, __nv_bfloat16 *dst, __nv_bfloat16 *obuf) {
  int k = blockIdx.x;
  for (int it = 0; it < ALLREDUCES; it++) {
    size_t row = size_t(it) * HIDDEN + k * TILE;
    __nv_bfloat16 *buffer = obuf + (size_t(it) * TEAMS + k) * oneshot_slice(WORLD), *mine = buffer + ME * TILE;
    auto *signal = reinterpret_cast<unsigned long long *>(buffer + WORLD * TILE);
    __nv_bfloat16 const *from = src + row;
    if (PACK) {
      for (int i = threadIdx.x; i < TILE; i += blockDim.x) mine[i] = src[row + i];
      __syncthreads();
      from = mine;
    }
    for (int j = threadIdx.x / 32; j < WORLD - 1; j += blockDim.x / 32)
      nvshmemx_putmem_signal_nbi_warp(mine, from, TILE * sizeof(__nv_bfloat16), reinterpret_cast<uint64_t *>(signal),
                                      1, NVSHMEM_SIGNAL_ADD, j < ME ? j : j + 1);
    if (threadIdx.x == 0) {
      while (kernel::oneshot_ld_acquire_sys_u64(signal) < WORLD - 1) __nanosleep(10);
      *signal = 0;
      __threadfence();
    }
    __syncthreads();
    if (CHAIN && it + 1 < ALLREDUCES) chain(src + row + HIDDEN, dst + row, ME, WORLD, it, k * TILE, TILE);
  }
}

template <int WORLD, bool PACK, bool CHAIN>
static void launch_exchange(int pe, __nv_bfloat16 *src, __nv_bfloat16 *dst, __nv_bfloat16 *obuf) {
  switch (pe) {
#define MPK_EX_CASE(P) \
  case P:                                                                                                  \
    if constexpr (P < WORLD) SI_CUDA_LAUNCH(oneshot_exchange<WORLD, P, PACK, CHAIN><<<TEAMS, THREADS>>>(src, dst, obuf)); \
    break;
    MPK_EX_CASE(0) MPK_EX_CASE(1) MPK_EX_CASE(2) MPK_EX_CASE(3)
    MPK_EX_CASE(4) MPK_EX_CASE(5) MPK_EX_CASE(6) MPK_EX_CASE(7)
#undef MPK_EX_CASE
  }
}

template <int WORLD, bool CHAIN>
static void launch_oneshot(int pe, __nv_bfloat16 *src, __nv_bfloat16 *dst, __nv_bfloat16 *obuf) {
  switch (pe) {
#define MPK_OS_CASE(P) \
  case P:                                                                                      \
    if constexpr (P < WORLD) SI_CUDA_LAUNCH(oneshot<WORLD, P, CHAIN><<<TEAMS, THREADS>>>(src, dst, obuf));   \
    break;
    MPK_OS_CASE(0) MPK_OS_CASE(1) MPK_OS_CASE(2) MPK_OS_CASE(3)
    MPK_OS_CASE(4) MPK_OS_CASE(5) MPK_OS_CASE(6) MPK_OS_CASE(7)
#undef MPK_OS_CASE
  }
}

static char const *verdict_tag = "NVSHMEM-ALPHA";  // NVSHMEM-ALPHA-ONESHOT once the main verdict is out

static int fail(int rank, const std::string &why) {
  if (rank == 0) printf("%s: FAIL %s\n", verdict_tag, why.c_str());
  fflush(stdout);
  MPI_Abort(MPI_COMM_WORLD, 1);
  return 1;
}

#define CHECK_CUDA(call)                                                                   \
  do {                                                                                     \
    cudaError_t e_ = (call);                                                               \
    if (e_ != cudaSuccess) return fail(rank, std::string(#call) + ": " + cudaGetErrorString(e_)); \
  } while (0)

struct Result {
  double p50_us = 0, min_us = 0;
  float err = 0;
};

// ROUNDS timed launches of `run` after WARMUP; per round the slowest PE's time / ALLREDUCES; then the p50.
template <typename Run>
static int timed(int rank, int npes, int cols, __nv_bfloat16 *dst, Run run, Result &out) {
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  float *max_err;
  CHECK_CUDA(cudaMalloc(&max_err, sizeof(float)));
  std::vector<double> samples;
  float err_all = 0.f;
  for (int round = 0; round < WARMUP + ROUNDS; round++) {
    CHECK_CUDA(cudaMemset(dst, 0, size_t(ALLREDUCES) * cols * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(max_err, 0, sizeof(float)));
    CHECK_CUDA(cudaDeviceSynchronize());
    nvshmem_barrier_all();
    CHECK_CUDA(cudaEventRecord(start));
    run(round);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    SI_CUDA_LAUNCH(check<<<64, 256>>>(dst, npes, cols, max_err));
    float err;
    CHECK_CUDA(cudaMemcpy(&err, max_err, sizeof(float), cudaMemcpyDeviceToHost));
    double us = 1000.0 * ms / ALLREDUCES, slowest;
    float worst;
    MPI_Allreduce(&us, &slowest, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&err, &worst, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);
    err_all = fmaxf(err_all, worst);
    if (round >= WARMUP) samples.push_back(slowest);
  }
  std::sort(samples.begin(), samples.end());
  out.p50_us = samples[samples.size() / 2];
  out.min_us = samples.front();
  out.err = err_all;
  cudaFree(max_err);
  return 0;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, world;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  MPI_Comm local;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
  int local_rank;
  MPI_Comm_rank(local, &local_rank);
  CHECK_CUDA(cudaSetDevice(local_rank));
  setenv("NVSHMEM_MAX_TEAMS", std::to_string(TEAMS + 6 + 32).c_str(), 1);
  setenv("NVSHMEM_MAX_CTAS", "1", 1);

  MPI_Comm mpi_comm = MPI_COMM_WORLD;
  nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
  attr.mpi_comm = &mpi_comm;
  nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);
  nvshmem_barrier_all();
  int pe = nvshmem_my_pe(), npes = nvshmem_n_pes();
  if (npes > 8) return fail(rank, std::to_string(npes) + " PEs: the allgather timing instantiates up to 8");

  std::vector<nvshmem_team_t> teams_host(TEAMS);
  for (int i = 0; i < TEAMS; i++) {
    if (nvshmem_team_split_strided(NVSHMEM_TEAM_WORLD, 0, 1, npes, nullptr, 0, &teams_host[i]) != 0 ||
        teams_host[i] == NVSHMEM_TEAM_INVALID)
      return fail(rank, "nvshmem_team_split_strided failed for team " + std::to_string(i));
  }
  size_t row_bytes = size_t(ALLREDUCES) * HIDDEN * sizeof(__nv_bfloat16);
  size_t slot_bytes = size_t(ALLREDUCES) * SLOTS * sizeof(__nv_bfloat16);
  auto *teams = static_cast<nvshmem_team_t *>(nvshmem_malloc(TEAMS * sizeof(nvshmem_team_t)));
  auto *src = static_cast<__nv_bfloat16 *>(nvshmem_malloc(row_bytes));
  auto *dst = static_cast<__nv_bfloat16 *>(nvshmem_malloc(row_bytes));
  auto *src32 = static_cast<__nv_bfloat16 *>(nvshmem_malloc(slot_bytes));
  auto *dst32 = static_cast<__nv_bfloat16 *>(nvshmem_malloc(slot_bytes));
  auto *buf = static_cast<__nv_bfloat16 *>(nvshmem_malloc(row_bytes * npes));
  auto *sig = static_cast<uint64_t *>(nvshmem_malloc(size_t(ALLREDUCES) * TEAMS * sizeof(uint64_t)));
  size_t obuf_bytes = size_t(ALLREDUCES) * TEAMS * oneshot_slice(npes) * sizeof(__nv_bfloat16);
  auto *obuf = static_cast<__nv_bfloat16 *>(nvshmem_malloc(obuf_bytes));
  if (!teams || !src || !dst || !src32 || !dst32 || !buf || !sig || !obuf) return fail(rank, "nvshmem_malloc failed");
  unsigned *done;  // local: the allgather reducer's per (row, tile) launch number (CHAIN)
  CHECK_CUDA(cudaMalloc(&done, size_t(ALLREDUCES) * TEAMS * sizeof(unsigned)));
  CHECK_CUDA(cudaMemset(done, 0, size_t(ALLREDUCES) * TEAMS * sizeof(unsigned)));
  CHECK_CUDA(cudaMemcpy(teams, teams_host.data(), TEAMS * sizeof(nvshmem_team_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(sig, 0, size_t(ALLREDUCES) * TEAMS * sizeof(uint64_t)));
  CHECK_CUDA(cudaMemset(obuf, 0, obuf_bytes));  // the signals; timed()'s barrier precedes any put
  int nvls_ok = 1;
  for (int i = 0; i < TEAMS; i++) nvls_ok &= nvshmemx_mc_ptr(teams_host[i], src) != nullptr;
  int nvls_all;
  MPI_Allreduce(&nvls_ok, &nvls_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  // No NVLS (H200 NVL: NVLink bridges, no NVSwitch): nvls and argmax n/a; the report's alpha is oneshot's, the
  // collective such a node runs (MPK_ALLREDUCE=oneshot), timed with allgather in the main pass.
  bool const nvls_here = nvls_all != 0;
  SI_CUDA_LAUNCH(fill<<<64, 256>>>(src, pe, HIDDEN));
  SI_CUDA_LAUNCH(fill<<<64, 256>>>(src32, pe, SLOTS));
  CHECK_CUDA(cudaDeviceSynchronize());
  if (argc > 1 && std::string(argv[1]) == "split") {  // the oneshot's phases only (nvshmem-alpha.sh --variant split)
    verdict_tag = "NVSHMEM-ALPHA-SPLIT";
    if (npes != 2 && npes != 4 && npes != 8) return fail(rank, std::to_string(npes) + " PEs: split times 2, 4 or 8");
    char const *names[3] = {"put", "pack-put", "full"};
    Result r[3][2];  // [variant][schedule]
    for (int v = 0; v < 3; v++) {
      for (int pipelined = 0; pipelined < 2; pipelined++) {
        auto run = [&](int) {
#define MPK_SPLIT_WORLD(W)                                                                         \
  case W:                                                                                          \
    if (v == 2 && pipelined) launch_oneshot<W, false>(pe, src, dst, obuf);                         \
    else if (v == 2) launch_oneshot<W, true>(pe, src, dst, obuf);                                  \
    else if (v == 1 && pipelined) launch_exchange<W, true, false>(pe, src, dst, obuf);             \
    else if (v == 1) launch_exchange<W, true, true>(pe, src, dst, obuf);                           \
    else if (pipelined) launch_exchange<W, false, false>(pe, src, dst, obuf);                      \
    else launch_exchange<W, false, true>(pe, src, dst, obuf);                                      \
    break;
          switch (npes) { MPK_SPLIT_WORLD(2) MPK_SPLIT_WORLD(4) MPK_SPLIT_WORLD(8) }
#undef MPK_SPLIT_WORLD
        };
        if (timed(rank, npes, HIDDEN, dst, run, r[v][pipelined])) return 1;
        if (v < 2) {  // no sum, so no dst: the chained src rows are refilled for the next schedule
          SI_CUDA_LAUNCH(fill<<<64, 256>>>(src, pe, HIDDEN));
          CHECK_CUDA(cudaDeviceSynchronize());
        }
      }
      nvshmem_barrier_all();
    }
    if (rank == 0) {
      for (int v = 0; v < 3; v++)
        printf("NVSHMEM-ALPHA %s: %.3f us p50 (%.3f pipelined)\n", names[v], r[v][0].p50_us, r[v][1].p50_us);
      bool const ok = r[2][0].err == 0.f && r[2][1].err == 0.f;
      printf("NVSHMEM-ALPHA-SPLIT: %s %d PEs, latency p50 per 1x%d bf16 allreduce (%d tiles): put %.3f us, pack-put "
             "%.3f, full %.3f: pack %+.3f us, sum %+.3f us; full max |err| %g over %d rounds x %d allreduces\n",
             ok ? "PASS" : "FAIL", npes, HIDDEN, TEAMS, r[0][0].p50_us, r[1][0].p50_us, r[2][0].p50_us,
             r[1][0].p50_us - r[0][0].p50_us, r[2][0].p50_us - r[1][0].p50_us, fmaxf(r[2][0].err, r[2][1].err),
             ROUNDS, ALLREDUCES);
      fflush(stdout);
    }
    nvshmem_barrier_all();
    nvshmem_finalize();
    MPI_Finalize();
    return 0;
  }

  if (argc > 1 && std::string(argv[1]) == "ll") {  // the oneshot alone, this build's exchange (--variant ll)
    verdict_tag = "NVSHMEM-ALPHA-LL";
    if (npes != 2 && npes != 4 && npes != 8) return fail(rank, std::to_string(npes) + " PEs: ll times 2, 4 or 8");
    Result r[2];  // [schedule]
    for (int pipelined = 0; pipelined < 2; pipelined++) {
      auto run = [&](int) {
#define MPK_LL_WORLD(W)                                                   \
  case W:                                                                 \
    if (pipelined) launch_oneshot<W, false>(pe, src, dst, obuf);          \
    else launch_oneshot<W, true>(pe, src, dst, obuf);                     \
    break;
        switch (npes) { MPK_LL_WORLD(2) MPK_LL_WORLD(4) MPK_LL_WORLD(8) }
#undef MPK_LL_WORLD
      };
      if (timed(rank, npes, HIDDEN, dst, run, r[pipelined])) return 1;
    }
    if (rank == 0) {
      printf("NVSHMEM-ALPHA oneshot-%s: %.3f us p50 (%.3f pipelined), max |err| %g over %d rounds x %d allreduces, "
             "%d PEs, 1x%d bf16 (%d tiles)\n", ONESHOT_SLOTS > 1 ? "ll" : "put", r[0].p50_us, r[1].p50_us,
             fmaxf(r[0].err, r[1].err), ROUNDS, ALLREDUCES, npes, HIDDEN, TEAMS);
      fflush(stdout);
    }
    nvshmem_barrier_all();
    nvshmem_finalize();
    MPI_Finalize();
    return 0;
  }

  if (npes != 2 && npes != 4 && npes != 8) return fail(rank, std::to_string(npes) + " PEs: allgather times 2, 4 or 8");
  // [schedule]: 0 latency (chained), 1 pipelined (back to back)
  Result r_nvls[2], r_argmax[2], r_allgather[2], r_oneshot[2];
  unsigned launches = 0;  // allgather launches: the signal counters and done flags only grow
  auto ag = [&](bool chained) {
    return [&, chained](int) {
      launches++;
#define MPK_AG_WORLD(W)                                                              \
  case W:                                                                            \
    if (chained) launch_allgather<W, true>(pe, src, dst, buf, sig, done, launches);  \
    else launch_allgather<W, false>(pe, src, dst, buf, sig, done, launches);         \
    break;
      switch (npes) { MPK_AG_WORLD(2) MPK_AG_WORLD(4) MPK_AG_WORLD(8) }
#undef MPK_AG_WORLD
    };
  };
  auto time_oneshot = [&]() {
    for (int pipelined = 0; pipelined < 2; pipelined++) {
      auto os = [&](int) {
#define MPK_OS_WORLD(W)                                                   \
  case W:                                                                 \
    if (pipelined) launch_oneshot<W, false>(pe, src, dst, obuf);          \
    else launch_oneshot<W, true>(pe, src, dst, obuf);                     \
    break;
        switch (npes) { MPK_OS_WORLD(2) MPK_OS_WORLD(4) MPK_OS_WORLD(8) }
#undef MPK_OS_WORLD
      };
      if (timed(rank, npes, HIDDEN, dst, os, r_oneshot[pipelined])) return 1;
    }
    nvshmem_barrier_all();
    return 0;
  };
  for (int pipelined = 0; pipelined < 2; pipelined++) {
    auto nvls = [&](int) {
      if (pipelined) SI_CUDA_LAUNCH(tile_allreduce<HIDDEN, TILE, false><<<TEAMS, THREADS>>>(src, dst, teams, pe, npes));
      else SI_CUDA_LAUNCH(tile_allreduce<HIDDEN, TILE, true><<<TEAMS, THREADS>>>(src, dst, teams, pe, npes));
    };
    auto argmax = [&](int) {
      if (pipelined) SI_CUDA_LAUNCH(tile_allreduce<SLOTS, SLOTS, false><<<1, THREADS>>>(src32, dst32, teams, pe, npes));
      else SI_CUDA_LAUNCH(tile_allreduce<SLOTS, SLOTS, true><<<1, THREADS>>>(src32, dst32, teams, pe, npes));
    };
    if (nvls_here && timed(rank, npes, HIDDEN, dst, nvls, r_nvls[pipelined])) return 1;
    if (nvls_here && timed(rank, npes, SLOTS, dst32, argmax, r_argmax[pipelined])) return 1;
    if (timed(rank, npes, HIDDEN, dst, ag(!pipelined), r_allgather[pipelined])) return 1;
  }
  nvshmem_barrier_all();
  if (!nvls_here && time_oneshot()) return 1;
  float err = 0.f;
  for (int i = 0; i < 2; i++)
    err = fmaxf(err, fmaxf(fmaxf(r_nvls[i].err, r_oneshot[i].err), fmaxf(r_argmax[i].err, r_allgather[i].err)));
  Result const *alpha = nvls_here ? r_nvls : r_oneshot;  // the node's collective
  auto num = [](bool here, double v) {  // a JSON number, or null when the collective is n/a here
    char b[32];
    if (here) snprintf(b, sizeof b, "%.3f", v);
    else snprintf(b, sizeof b, "null");
    return std::string(b);
  };

  if (rank == 0) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, local_rank);
    bool pass = err == 0.f;
    printf("NVSHMEM-ALPHA-JSON {\"alpha_us\": %.3f, \"collective\": \"%s\", \"world\": %d, \"payload_bytes\": %d, "
           "\"method\": \"%s, 40 tiles of 1x128 bf16, latency: %d chained per launch (each src from the previous "
           "output), CUDA events, p50 over %d rounds of the slowest PE\", "
           "\"measured_on\": \"%dx%s\", \"source\": \"scripts/nvshmem-alpha.sh\", "
           "\"alpha_min_us\": %.3f, \"alpha_pipelined_us\": %.3f, \"argmax_alpha_us\": %s, "
           "\"argmax_pipelined_us\": %s, \"argmax_payload_bytes\": %d, \"allgather_alpha_us\": %.3f, "
           "\"allgather_pipelined_us\": %.3f, \"max_abs_err\": %g, "
           "\"scope\": \"the collective alone, outside the megakernel: no task dispatch, no concurrent tasks\"}\n",
           alpha[0].p50_us, nvls_here ? "nvls" : "oneshot", npes, HIDDEN * 2,
           nvls_here ? "NVSHMEM NVLS one-shot tile allreduce (tasks/hopper/allreduce.cuh), one team a tile"
                     : "no NVLS on this node: the P2P one-shot allreduce (MPK_ALLREDUCE=oneshot, tasks/hopper/"
                       "allreduce.cuh nvshmem_oneshot_allreduce)",
           ALLREDUCES, ROUNDS, npes, prop.name, alpha[0].min_us, alpha[1].p50_us,
           num(nvls_here, r_argmax[0].p50_us).c_str(), num(nvls_here, r_argmax[1].p50_us).c_str(), SLOTS * 2,
           r_allgather[0].p50_us, r_allgather[1].p50_us, err);
    if (nvls_here)
      printf("NVSHMEM-ALPHA: %s %d PEs, latency (pipelined) p50: nvls 1x%d bf16 (%d tiles) %.3f us (%.3f; latency min "
             "%.3f), argmax 1x%d %.3f us (%.3f), allgather 1x%d %.3f us (%.3f); max |err| %g over %d rounds x %d "
             "allreduces each\n",
             pass ? "PASS" : "FAIL", npes, HIDDEN, TEAMS, r_nvls[0].p50_us, r_nvls[1].p50_us, r_nvls[0].min_us, SLOTS,
             r_argmax[0].p50_us, r_argmax[1].p50_us, HIDDEN, r_allgather[0].p50_us, r_allgather[1].p50_us, err,
             ROUNDS, ALLREDUCES);
    else
      printf("NVSHMEM-ALPHA: %s %d PEs, latency (pipelined) p50: nvls n/a (no NVLS on this node), oneshot 1x%d bf16 "
             "(%d tiles) %.3f us (%.3f; latency min %.3f), argmax n/a, allgather 1x%d %.3f us (%.3f); max |err| %g "
             "over %d rounds x %d allreduces each\n",
             pass ? "PASS" : "FAIL", npes, HIDDEN, TEAMS, r_oneshot[0].p50_us, r_oneshot[1].p50_us,
             r_oneshot[0].min_us, HIDDEN, r_allgather[0].p50_us, r_allgather[1].p50_us, err, ROUNDS, ALLREDUCES);
    fflush(stdout);
  }
  // oneshot after the report: a hang or abort there leaves nvls's alpha already printed (nvshmem-alpha.sh keeps it)
  verdict_tag = "NVSHMEM-ALPHA-ONESHOT";
  if (nvls_here && time_oneshot()) return 1;
  if (rank == 0) {
    bool const ok = r_oneshot[0].err == 0.f && r_oneshot[1].err == 0.f;
    if (nvls_here)
      printf("NVSHMEM-ALPHA-ONESHOT: %s %d PEs, latency (pipelined) p50: oneshot 1x%d bf16 (%d tiles) %.3f us (%.3f) "
             "vs nvls %.3f us (%.3f): MPK_ALLREDUCE=oneshot %s\n",
             ok ? "PASS" : "FAIL", npes, HIDDEN, TEAMS, r_oneshot[0].p50_us, r_oneshot[1].p50_us, r_nvls[0].p50_us,
             r_nvls[1].p50_us, r_oneshot[0].p50_us < r_nvls[0].p50_us ? "faster" : "not faster");
    else
      printf("NVSHMEM-ALPHA-ONESHOT: %s %d PEs, latency (pipelined) p50: oneshot 1x%d bf16 (%d tiles) %.3f us (%.3f), "
             "no NVLS on this node: MPK_ALLREDUCE=oneshot is its collective\n",
             ok ? "PASS" : "FAIL", npes, HIDDEN, TEAMS, r_oneshot[0].p50_us, r_oneshot[1].p50_us);
    fflush(stdout);
  }
  nvshmem_barrier_all();
  cudaFree(done);
  nvshmem_free(obuf);
  nvshmem_free(sig);
  nvshmem_free(buf);
  nvshmem_free(dst32);
  nvshmem_free(src32);
  nvshmem_free(dst);
  nvshmem_free(src);
  nvshmem_free(teams);
  nvshmem_finalize();
  MPI_Finalize();
  return err == 0.f ? 0 : 1;
}
