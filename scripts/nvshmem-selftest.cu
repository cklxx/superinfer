// NVSHMEM allreduce self-test for the 4xH200 node, run before the release load and compile (scripts/nvshmem-selftest.sh).
// It drives the megakernel's own allreduce device function, kernel::nvshmem_tile_allreduce<bf16, 1, 128, 5120>
// (superinfer/mpk/adapters/mirage/runtime/tasks/hopper/allreduce.cuh: tile_sum_reduce_block, NVLS_ONE_SHOT_PULL_NBI),
// set up and built as the megakernel is:
//   - NVSHMEM_BUILD_P2P_ONLY (runtime/persistent_kernel.py), so the job must be P2P with atomics, as init_kernel requires
//   - NVSHMEM_MAX_TEAMS = teams + 6 + 32, NVSHMEM_MAX_CTAS = 1 (runtime/multigpu.py allocate_nvshmem_teams)
//   - nvshmemx_init_attr over MPI_COMM_WORLD, then one nvshmem_team_split_strided(NVSHMEM_TEAM_WORLD, 0, 1, npes) per
//     team, the handles copied into an nvshmem_malloc'd array (persistent_kernel.cuh:1725-1756)
//   - block k is the allreduce task with task_offset k: its 128 columns of a [1, 5120] bf16 row, on teams[k]
//     (task_register.cc register_nvshmem_tile_allreduce_task; the release rank plan's 5120-column allreduce)
// Each block runs ALLREDUCES allreduces in a row on its team, one per decode step's collective (81 at world 4), each
// on its own symmetric src/dst as the plan's ops are, and checks every element of dst against the exact sum.
#include <mpi.h>
#include <nvshmem.h>
#include <nvshmemx.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "tasks/hopper/allreduce.cuh"

constexpr int HIDDEN = 5120;           // OUTPUT_STRIDE: the allreduce row
constexpr int TILE = 128;              // OUTPUT_SIZE: wire.py ALLREDUCE_TILE_COLS
constexpr int TEAMS = HIDDEN / TILE;   // 40 tasks, task_offset 0..39
constexpr int ALLREDUCES = 81;         // per decode step on a world-4 rank (80 x allreduce + argmax_allreduce)
constexpr int THREADS = 128;

__global__ void connectivity(int *out) { *out = nvshmemi_device_state_d.job_connectivity; }

__host__ __device__ inline float value(int pe, int it, int col) {  // small integers: every bf16 sum is exact
  return float((pe + 1) * (1 + col % 4) + it % 5);
}

__global__ void selftest(__nv_bfloat16 *src, __nv_bfloat16 *dst, nvshmem_team_t *teams, int pe, int npes,
                         float *max_err) {
  int k = blockIdx.x;  // task_offset
  float err = 0.f;
  for (int it = 0; it < ALLREDUCES; it++) {
    __nv_bfloat16 *s = src + size_t(it) * HIDDEN, *d = dst + size_t(it) * HIDDEN;
    for (int c = k * TILE + threadIdx.x; c < (k + 1) * TILE; c += blockDim.x) {
      s[c] = __float2bfloat16(value(pe, it, c));
    }
    __syncthreads();
    kernel::nvshmem_tile_allreduce<__nv_bfloat16, 1, TILE, HIDDEN>(s + k * TILE, d + k * TILE, teams, k, 1);
    __threadfence();  // what the worker's release on the task's event gives the next task
    __syncthreads();
    for (int c = k * TILE + threadIdx.x; c < (k + 1) * TILE; c += blockDim.x) {
      float want = 0.f;
      for (int p = 0; p < npes; p++) want += value(p, it, c);
      err = fmaxf(err, fabsf(__bfloat162float(d[c]) - want));
    }
  }
  atomicMax(reinterpret_cast<int *>(max_err), __float_as_int(err));  // err >= 0: int order is float order
}

static int fail(int rank, const std::string &why) {
  if (rank == 0) printf("NVSHMEM-SELFTEST: FAIL %s\n", why.c_str());
  fflush(stdout);
  MPI_Abort(MPI_COMM_WORLD, 1);
  return 1;
}

#define CHECK_CUDA(call)                                                                   \
  do {                                                                                     \
    cudaError_t e_ = (call);                                                               \
    if (e_ != cudaSuccess) return fail(rank, std::string(#call) + ": " + cudaGetErrorString(e_)); \
  } while (0)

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

  std::vector<nvshmem_team_t> teams_host(TEAMS);
  for (int i = 0; i < TEAMS; i++) {
    if (nvshmem_team_split_strided(NVSHMEM_TEAM_WORLD, 0, 1, npes, nullptr, 0, &teams_host[i]) != 0 ||
        teams_host[i] == NVSHMEM_TEAM_INVALID)
      return fail(rank, "nvshmem_team_split_strided failed for team " + std::to_string(i) + " of " +
                            std::to_string(TEAMS));
  }
  auto *teams = static_cast<nvshmem_team_t *>(nvshmem_malloc(TEAMS * sizeof(nvshmem_team_t)));
  auto *src = static_cast<__nv_bfloat16 *>(nvshmem_malloc(size_t(ALLREDUCES) * HIDDEN * sizeof(__nv_bfloat16)));
  auto *dst = static_cast<__nv_bfloat16 *>(nvshmem_malloc(size_t(ALLREDUCES) * HIDDEN * sizeof(__nv_bfloat16)));
  if (!teams || !src || !dst) return fail(rank, "nvshmem_malloc failed");
  CHECK_CUDA(cudaMemcpy(teams, teams_host.data(), TEAMS * sizeof(nvshmem_team_t), cudaMemcpyHostToDevice));
  int nvls = 1;
  for (int i = 0; i < TEAMS; i++) nvls &= nvshmemx_mc_ptr(teams_host[i], src) != nullptr;
  int nvls_all;
  MPI_Allreduce(&nvls, &nvls_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!nvls_all)
    return fail(rank, std::to_string(npes) + " PEs, " + std::to_string(TEAMS) +
                          " teams, NVLS missing: nvshmemx_mc_ptr is null, so NVLS_ONE_SHOT_PULL_NBI cannot run");

  int *conn_d, conn, conn_max;
  CHECK_CUDA(cudaMalloc(&conn_d, sizeof(int)));
  connectivity<<<1, 1>>>(conn_d);
  CHECK_CUDA(cudaMemcpy(&conn, conn_d, sizeof(int), cudaMemcpyDeviceToHost));
  cudaFree(conn_d);
  MPI_Allreduce(&conn, &conn_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0) printf("NVSHMEM job connectivity %d (P2P with atomics is %d)\n", conn_max, NVSHMEMI_JOB_GPU_LDST_ATOMICS);
  if (conn_max > NVSHMEMI_JOB_GPU_LDST_ATOMICS)
    return fail(rank, std::to_string(npes) + " PEs, NVSHMEM job connectivity " + std::to_string(conn_max) +
                          " is not P2P with atomics: the P2P-only megakernel's init_kernel would trap");

  float *max_err;
  CHECK_CUDA(cudaMalloc(&max_err, sizeof(float)));
  CHECK_CUDA(cudaMemset(max_err, 0, sizeof(float)));
  nvshmem_barrier_all();
  selftest<<<TEAMS, THREADS>>>(src, dst, teams, pe, npes, max_err);  // a plain launch, as worker_kernel's
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());
  float err, err_all;
  CHECK_CUDA(cudaMemcpy(&err, max_err, sizeof(float), cudaMemcpyDeviceToHost));
  MPI_Allreduce(&err, &err_all, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);
  nvshmem_barrier_all();
  if (rank == 0) {
    printf("NVSHMEM-SELFTEST: %s %d PEs, %d teams, NVLS supported, max |err| %g over %d allreduces x %d tiles "
           "(bf16 1x%d of stride %d, NVLS_ONE_SHOT_PULL_NBI)\n",
           err_all == 0.f ? "PASS" : "FAIL", npes, TEAMS, err_all, ALLREDUCES, TEAMS, TILE, HIDDEN);
    fflush(stdout);
  }
  nvshmem_free(dst);
  nvshmem_free(src);
  nvshmem_free(teams);
  nvshmem_finalize();
  MPI_Finalize();
  return err_all == 0.f ? 0 : 1;
}
