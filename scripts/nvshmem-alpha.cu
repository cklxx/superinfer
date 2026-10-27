// NVSHMEM allreduce latency (alpha) on the node, for the bench's collective share of ITL (scripts/nvshmem-alpha.sh).
// Times the megakernel's own collectives at WORLD PEs, set up as the megakernel sets them up (scripts/nvshmem-selftest.cu):
//   nvls      kernel::nvshmem_tile_allreduce<bf16, 1, 128, 5120>: 40 tile blocks, block k on teams[k], as the 80
//             hidden-stream allreduces of a decode token (tasks/hopper/allreduce.cuh, NVLS_ONE_SHOT_PULL_NBI)
//   argmax    kernel::nvshmem_tile_allreduce<bf16, 1, 32, 32> on teams[0]: the slotted argmax's one allreduce
//   allgather MPK_ALLREDUCE=allgather (wire.py _allreduce): per tile, WORLD - 1 blocks each run
//             kernel::nvshmem_allgather_strided_put to one peer (signal ADD on the peer's counter), and one block
//             waits for the WORLD - 1 signals (>=, persistent_kernel.cuh) and runs kernel::reduction_kernel
//             (tasks/ampere/allreduce.cuh), as the put subtasks and the reduction task run on separate workers
// Every source is filled before the timed launch; each timed launch runs ALLREDUCES (81) allreduces back to back on
// their own symmetric buffers, as a token's plan ops do, and one round's time / ALLREDUCES is one alpha sample.
// ROUNDS rounds after WARMUP, an nvshmem_barrier_all between rounds; alpha = the p50 over rounds of the slowest PE.
// Every round checks every element of dst against the exact sum. Output: one NVSHMEM-ALPHA-JSON line (the report
// the bench reads) and the NVSHMEM-ALPHA verdict line, rank 0.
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
constexpr int TILE = 128;             // wire.py ALLREDUCE_TILE_COLS
constexpr int TEAMS = HIDDEN / TILE;  // 40 tile tasks, task_offset 0..39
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

__global__ void nvls(__nv_bfloat16 *src, __nv_bfloat16 *dst, nvshmem_team_t *teams) {
  int k = blockIdx.x;  // task_offset
  for (int it = 0; it < ALLREDUCES; it++) {
    size_t row = size_t(it) * HIDDEN + k * TILE;
    kernel::nvshmem_tile_allreduce<__nv_bfloat16, 1, TILE, HIDDEN>(src + row, dst + row, teams, k, 1);
  }
}

__global__ void argmax(__nv_bfloat16 *src, __nv_bfloat16 *dst, nvshmem_team_t *teams) {
  for (int it = 0; it < ALLREDUCES; it++) {
    kernel::nvshmem_tile_allreduce<__nv_bfloat16, 1, SLOTS, SLOTS>(src + it * SLOTS, dst + it * SLOTS, teams, 0, 1);
  }
}

// grid TEAMS * WORLD: block (k, j), j < WORLD - 1 puts tile k to the j-th other PE; j = WORLD - 1 reduces tile k.
template <int WORLD, int ME>
__global__ void allgather(__nv_bfloat16 *src, __nv_bfloat16 *dst, __nv_bfloat16 *buf, uint64_t *sig,
                          uint64_t expected) {
  int k = blockIdx.x / WORLD, j = blockIdx.x % WORLD;
  for (int it = 0; it < ALLREDUCES; it++) {
    __nv_bfloat16 *s = src + size_t(it) * HIDDEN, *d = dst + size_t(it) * HIDDEN;
    __nv_bfloat16 *b = buf + size_t(it) * WORLD * HIDDEN;  // [WORLD, 1, HIDDEN]: slot p holds PE p's row
    uint64_t *counter = sig + it * TEAMS + k;
    if (j < WORLD - 1) {
      int peer = j < ME ? j : j + 1;
      kernel::nvshmem_allgather_strided_put<__nv_bfloat16, 1, TILE, HIDDEN>(b + ME * HIDDEN + k * TILE,
                                                                            s + k * TILE, counter, 0, peer, 1);
    } else {
      if (threadIdx.x == 0) nvshmem_signal_wait_until(counter, NVSHMEM_CMP_GE, expected);
      __syncthreads();
      kernel::reduction_kernel<__nv_bfloat16, WORLD, ME, 1, TILE, HIDDEN>(s + k * TILE, b + k * TILE, d + k * TILE, 1);
    }
  }
}

template <int WORLD>
static void launch_allgather(int pe, __nv_bfloat16 *src, __nv_bfloat16 *dst, __nv_bfloat16 *buf, uint64_t *sig,
                             uint64_t expected) {
  dim3 grid(TEAMS * WORLD);
  switch (pe) {
#define MPK_AG_CASE(P) \
  case P: if constexpr (P < WORLD) allgather<WORLD, P><<<grid, THREADS>>>(src, dst, buf, sig, expected); break;
    MPK_AG_CASE(0) MPK_AG_CASE(1) MPK_AG_CASE(2) MPK_AG_CASE(3)
    MPK_AG_CASE(4) MPK_AG_CASE(5) MPK_AG_CASE(6) MPK_AG_CASE(7)
#undef MPK_AG_CASE
  }
}

static int fail(int rank, const std::string &why) {
  if (rank == 0) printf("NVSHMEM-ALPHA: FAIL %s\n", why.c_str());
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
    check<<<64, 256>>>(dst, npes, cols, max_err);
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
  if (!teams || !src || !dst || !src32 || !dst32 || !buf || !sig) return fail(rank, "nvshmem_malloc failed");
  CHECK_CUDA(cudaMemcpy(teams, teams_host.data(), TEAMS * sizeof(nvshmem_team_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(sig, 0, size_t(ALLREDUCES) * TEAMS * sizeof(uint64_t)));
  int nvls_ok = 1;
  for (int i = 0; i < TEAMS; i++) nvls_ok &= nvshmemx_mc_ptr(teams_host[i], src) != nullptr;
  int nvls_all;
  MPI_Allreduce(&nvls_ok, &nvls_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!nvls_all) return fail(rank, std::to_string(npes) + " PEs, NVLS missing: nvshmemx_mc_ptr is null");
  fill<<<64, 256>>>(src, pe, HIDDEN);
  fill<<<64, 256>>>(src32, pe, SLOTS);
  CHECK_CUDA(cudaDeviceSynchronize());

  Result r_nvls, r_argmax, r_allgather;
  if (timed(rank, npes, HIDDEN, dst, [&](int) { nvls<<<TEAMS, THREADS>>>(src, dst, teams); }, r_nvls)) return 1;
  if (timed(rank, npes, SLOTS, dst32, [&](int) { argmax<<<1, THREADS>>>(src32, dst32, teams); }, r_argmax)) return 1;
  auto ag = [&](int round) {
    uint64_t expected = uint64_t(round + 1) * (npes - 1);  // the counters only grow, one ADD per peer per round
    switch (npes) {
      case 2: launch_allgather<2>(pe, src, dst, buf, sig, expected); break;
      case 4: launch_allgather<4>(pe, src, dst, buf, sig, expected); break;
      case 8: launch_allgather<8>(pe, src, dst, buf, sig, expected); break;
    }
  };
  if (npes != 2 && npes != 4 && npes != 8) return fail(rank, std::to_string(npes) + " PEs: allgather times 2, 4 or 8");
  if (timed(rank, npes, HIDDEN, dst, ag, r_allgather)) return 1;
  nvshmem_barrier_all();

  if (rank == 0) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, local_rank);
    bool pass = r_nvls.err == 0.f && r_argmax.err == 0.f && r_allgather.err == 0.f;
    printf("NVSHMEM-ALPHA-JSON {\"alpha_us\": %.3f, \"world\": %d, \"payload_bytes\": %d, "
           "\"method\": \"NVSHMEM NVLS one-shot tile allreduce (tasks/hopper/allreduce.cuh), 40 tiles of 1x128 bf16 "
           "on 40 teams, %d back-to-back per launch, CUDA events, p50 over %d rounds of the slowest PE\", "
           "\"measured_on\": \"%dx%s\", \"source\": \"scripts/nvshmem-alpha.sh\", "
           "\"alpha_min_us\": %.3f, \"argmax_alpha_us\": %.3f, \"argmax_payload_bytes\": %d, "
           "\"allgather_alpha_us\": %.3f, \"max_abs_err\": %g, "
           "\"scope\": \"the collective alone, outside the megakernel: no task dispatch, no concurrent tasks\"}\n",
           r_nvls.p50_us, npes, HIDDEN * 2, ALLREDUCES, ROUNDS, npes, prop.name, r_nvls.min_us, r_argmax.p50_us,
           SLOTS * 2, r_allgather.p50_us, fmaxf(r_nvls.err, fmaxf(r_argmax.err, r_allgather.err)));
    printf("NVSHMEM-ALPHA: %s %d PEs: nvls 1x%d bf16 (%d tiles) p50 %.3f us (min %.3f), argmax 1x%d p50 %.3f us, "
           "allgather 1x%d p50 %.3f us; max |err| %g over %d rounds x %d allreduces each\n",
           pass ? "PASS" : "FAIL", npes, HIDDEN, TEAMS, r_nvls.p50_us, r_nvls.min_us, SLOTS, r_argmax.p50_us, HIDDEN,
           r_allgather.p50_us, fmaxf(r_nvls.err, fmaxf(r_argmax.err, r_allgather.err)), ROUNDS, ALLREDUCES);
    fflush(stdout);
  }
  nvshmem_barrier_all();
  nvshmem_free(sig);
  nvshmem_free(buf);
  nvshmem_free(dst32);
  nvshmem_free(src32);
  nvshmem_free(dst);
  nvshmem_free(src);
  nvshmem_free(teams);
  nvshmem_finalize();
  MPI_Finalize();
  return (r_nvls.err == 0.f && r_argmax.err == 0.f && r_allgather.err == 0.f) ? 0 : 1;
}
