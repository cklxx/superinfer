// Standalone launcher for the V4.1 attention tasks (attn_device_check.py): the row gather, the sparse MLA split and
// merge, and the index top-k, one block per task on the grids the MPK runtime gives them (the gather (row chunks, R), the split
// (splits, R), the merge (head groups, R), the top-k (1, R); grid.y is the token row), on host buffers copied to and
// from the device. ATTN_* come from -D (prefixed: the task headers use HEAD_DIM, WINDOW and TOPK as template
// parameter names). The other V4.1 task headers first, as tasks/hopper/task_header.cuh includes them.
#include "v41_kv_gather_hopper.cuh"
#include "v41_sparse_mla_hopper.cuh"
#include "v41_index_hopper.cuh"
#include "v41_inverse_rope_hopper.cuh"
#include "v41_kv_store_gather_hopper.cuh"

#include "harness_launch.cuh"
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

using kernel::bfloat16;

constexpr int R_ = ATTN_ROWS, H_ = ATTN_HEADS, D_ = ATTN_HEAD_DIM, SLOTS_ = ATTN_RING_SLOTS, W_ = ATTN_WINDOW;
constexpr int K_ = ATTN_TOPK, C_ = ATTN_C_SLOTS, PS_ = ATTN_PAGE_SIZE, N_ = ATTN_CANDIDATES, RATIO_ = ATTN_RATIO;
constexpr int ROPE_ = ATTN_ROTARY_DIM, POSITIONS_ = ATTN_POSITIONS;
constexpr int IH_ = ATTN_INDEX_HEADS, ID_ = ATTN_INDEX_DIM, PAGES_ = ATTN_C_SLOTS / ATTN_PAGE_SIZE;
#ifndef ATTN_SPLIT_TILE
#define ATTN_SPLIT_TILE 64
#endif
#ifndef ATTN_WINDOW_PAD
#define ATTN_WINDOW_PAD 0
#endif
#ifndef ATTN_MERGE_HEADS
#define ATTN_MERGE_HEADS 8
#endif
// the gather's window rows: the model's window W_ and ATTN_WINDOW_PAD padding rows past it (v41_attention pads the
// rows to equal split shares: 128 + 511 top-k + 1 = 640 over 10), invalid
constexpr int WR_ = W_ + ATTN_WINDOW_PAD;
// the gather's chunk (patch 0029) and the split's tile: an odd split tile is the release's odd split shares
constexpr int WIDTH = WR_ + K_, CHUNK = 64, CHUNKS = WIDTH / CHUNK, TILE = ATTN_SPLIT_TILE, SPLITS = WIDTH / TILE;
// GROUP: v41_inverse_rope's heads per task (the plan's grid.x = H / 8); MERGE: the merge's (wire.py ATTN_MERGE_HEADS)
constexpr int GROUP = 8, MERGE = ATTN_MERGE_HEADS, RECORD = D_ + D_ / 32;
static_assert(WIDTH % CHUNK == 0 && WIDTH % TILE == 0 && H_ % GROUP == 0 && H_ % MERGE == 0, "");

struct Meta {
  int *qo, *kv, *last;
};

// causal: the model's window W_ over the W_ window rows; BLOCK: a window of W_ - R_ - BLOCK_PAD_, so the window
// and the whole block leave BLOCK_PAD_ padded window rows (invalid, over live ring records), and the block's rows
// come from an R_-slot block buffer (patch 0038)
constexpr int BLOCK_PAD_ = 3;
template <bool BLOCK>
__global__ void gather_kernel(uint8_t const *swa, int const *topk, uint8_t const *cache_c, uint8_t const *block_buf,
                              bfloat16 *rows, int *valid, int const *base, Meta m) {
  int const c = blockIdx.x, t = blockIdx.y;  // chunk c of CHUNK rows (patch 0029), token row t
  kernel::v41_kv_gather_hopper_impl<bfloat16, D_, SLOTS_, WR_, K_, C_, PS_, BLOCK ? W_ - R_ - BLOCK_PAD_ : W_, BLOCK,
                                    CHUNK, BLOCK ? R_ : 0>(
      swa, K_ ? topk + t * K_ : nullptr, K_ ? cache_c : nullptr, BLOCK ? block_buf : nullptr,
      rows + ((size_t)t * WIDTH + c * CHUNK) * D_, valid + t * WIDTH + c * CHUNK, base, R_, m.qo, m.kv, m.last,
      t | c << 16);
}
// the store of the pass's KV rows (kv_in [R, D] bf16, before kv_norm) into the ring or, BLOCK, the block buffer; and
// the store and the gather as one task (patch 0039), on the gather's grid
template <int STORE_SLOTS>
__global__ void store_kernel(bfloat16 const *kv_in, bfloat16 const *w, float const *cos, float const *sin,
                             uint8_t *buf, int const *base, float eps, Meta m) {
  kernel::v41_swa_kv_store_hopper_impl<bfloat16, float, D_, ROPE_, D_, 0, STORE_SLOTS, PS_, true>(
      kv_in, w, cos, sin, buf, base, R_, nullptr, m.qo, m.kv, m.last, eps);
}
template <bool BLOCK>
__global__ void store_gather_kernel(bfloat16 const *kv_in, bfloat16 const *w, float const *cos, float const *sin,
                                    uint8_t *swa, int const *topk, uint8_t const *cache_c, uint8_t *block_buf,
                                    bfloat16 *rows, int *valid, int const *base, float eps, Meta m) {
  int const c = blockIdx.x, t = blockIdx.y;
  kernel::v41_swa_store_gather_hopper_impl<bfloat16, float, D_, ROPE_, D_, 0, true, R_, SLOTS_, WR_, K_, C_, PS_,
                                           BLOCK ? W_ - R_ - BLOCK_PAD_ : W_, BLOCK, CHUNK, BLOCK ? R_ : 0>(
      kv_in, w, cos, sin, swa, K_ ? topk + t * K_ : nullptr, K_ ? cache_c : nullptr, BLOCK ? block_buf : nullptr,
      rows + ((size_t)t * WIDTH + c * CHUNK) * D_, valid + t * WIDTH + c * CHUNK, base, m.qo, m.kv, m.last, eps,
      t | c << 16);
}
__global__ void split_kernel(bfloat16 const *q, bfloat16 const *rows, int const *valid, float const *cos,
                             float const *sin, float *partial, float *lse, float scale, int const *base, Meta m) {
  int const s = blockIdx.x, t = blockIdx.y;
  kernel::v41_sparse_mla_split_hopper_impl<bfloat16, float, H_, D_, TILE, ROPE_, PS_>(
      q + (size_t)t * H_ * D_, rows + ((size_t)t * WIDTH + s * TILE) * D_, valid + t * WIDTH + s * TILE, cos, sin,
      partial + ((size_t)t * SPLITS + s) * H_ * D_, lse + ((size_t)t * SPLITS + s) * H_, scale, base, R_, m.qo, m.kv,
      m.last, t);
}
__global__ void merge_kernel(float const *partial, float const *lse, float const *sink, bfloat16 *out, Meta m) {
  int const g = blockIdx.x, t = blockIdx.y;
  kernel::v41_sparse_mla_merge_hopper_impl<bfloat16, SPLITS, MERGE, D_, H_ * D_, H_>(
      partial + (size_t)t * SPLITS * H_ * D_ + g * MERGE * D_, lse + (size_t)t * SPLITS * H_ + g * MERGE,
      sink + g * MERGE, out + (size_t)t * H_ * D_ + g * MERGE * D_, m.qo, t);
}
// merge then v41_inverse_rope (one task per head group and row: the plan's merge grid.x = H / MERGE, its inverse RoPE
// H / 8), and the two as one task (patch 0036), at the split's tables and positions
__global__ void inverse_rope_kernel(bfloat16 const *in, float const *cos, float const *sin, bfloat16 *out,
                                    int const *base, Meta m) {
  int const g = blockIdx.x;  // one task over every row, as the plan's
  kernel::v41_inverse_rope_hopper_impl<bfloat16, float, GROUP, D_, ROPE_, H_ * D_, PS_, true>(
      in + g * GROUP * D_, cos, sin, out + g * GROUP * D_, base, R_, m.qo, m.kv, m.last);
}
__global__ void merge_rope_kernel(float const *partial, float const *lse, float const *sink, float const *cos,
                                  float const *sin, bfloat16 *out, int const *base, Meta m) {
  int const g = blockIdx.x, t = blockIdx.y;
  kernel::v41_sparse_mla_merge_rope_hopper_impl<bfloat16, float, SPLITS, MERGE, D_, H_ * D_, H_, ROPE_, PS_, true>(
      partial + (size_t)t * SPLITS * H_ * D_ + g * MERGE * D_, lse + (size_t)t * SPLITS * H_ + g * MERGE,
      sink + g * MERGE, cos, sin, out + (size_t)t * H_ * D_ + g * MERGE * D_, base, R_, m.qo, m.kv, m.last, t);
}
__global__ void logits_kernel(uint8_t const *q, float const *w, uint8_t const *k, float const *k_scale,
                              bfloat16 *out, Meta m) {
  int const p = blockIdx.x, t = blockIdx.y;
  kernel::v41_index_logits_hopper_impl<bfloat16, IH_, ID_, PS_>(
      q + (size_t)t * IH_ * ID_, w + t * IH_, k + (size_t)p * PS_ * ID_, k_scale + p * PS_,
      out + (size_t)t * N_ + p * PS_, m.qo, t);
}
__global__ void topk_kernel(bfloat16 const *logits, int *out, Meta m) {
  int const t = blockIdx.y;
  kernel::v41_index_topk_hopper_impl<bfloat16, N_, K_, N_, RATIO_, PS_>(logits + (size_t)t * N_, out + (size_t)t * K_,
                                                                      m.qo, m.kv, m.last, t);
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

static void down(void *host, void const *dev, size_t bytes) {
  cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost);
}

// request 0's runtime metadata for a pass of num_tokens tokens ending at kv_len
static Meta meta(int num_tokens, int kv_len) {
  int const pages = (kv_len + PS_ - 1) / PS_;
  int const qo[2] = {0, num_tokens}, kv[2] = {0, pages}, last[1] = {kv_len - (pages - 1) * PS_};
  return Meta{(int *)up(qo, sizeof(qo)), (int *)up(kv, sizeof(kv)), (int *)up(last, sizeof(last))};
}

static void release(Meta m) {
  cudaFree(m.qo);
  cudaFree(m.kv);
  cudaFree(m.last);
}

extern "C" int attn_device_count() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
}

// gather -> split -> merge for a pass of num_tokens rows ending at kv_len; rows_out [R, WIDTH, D] and out [R, H * D].
// base >= 0: the gather and split get a position base tensor holding it (their R rows at base + t, the metadata
// ignored); block: the block gather, the block's records in block_buf [R, RECORD] (slot pos % R). rope_out,
// fused_out [R, H * D] (or null): v41_inverse_rope on out, and merge with it as its epilogue (patch 0036), both
// with that base.
extern "C" int attn_chain(void const *swa, void const *topk, void const *cache_c, void const *block_buf,
                          void const *q, void const *sink, void const *cos, void const *sin, void *rows_out, void *out,
                          int num_tokens, int kv_len, float scale, int threads, int base, int block, void *rope_out,
                          void *fused_out) {
  size_t const swa_b = (size_t)SLOTS_ * RECORD, topk_b = sizeof(int) * R_ * (K_ ? K_ : 1);
  size_t const cache_b = (size_t)(C_ ? C_ : 1) * RECORD, q_b = sizeof(bfloat16) * R_ * H_ * D_;
  size_t const rows_b = sizeof(bfloat16) * R_ * WIDTH * D_, partial_b = sizeof(float) * R_ * SPLITS * H_ * D_;
  size_t const lse_b = sizeof(float) * R_ * SPLITS * H_, out_b = sizeof(bfloat16) * R_ * H_ * D_;
  Meta m = meta(num_tokens, kv_len);
  void *d_swa = up(swa, swa_b), *d_topk = up(topk, topk_b), *d_cache = up(cache_c, cache_b), *d_q = up(q, q_b);
  void *d_sink = up(sink, sizeof(float) * H_), *d_rows = up(nullptr, rows_b), *d_partial = up(nullptr, partial_b);
  void *d_lse = up(nullptr, lse_b), *d_out = up(nullptr, out_b), *d_valid = up(nullptr, sizeof(int) * R_ * WIDTH);
  size_t const table_b = sizeof(float) * POSITIONS_ * (ROPE_ / 2);
  void *d_cos = up(cos, table_b), *d_sin = up(sin, table_b);
  int const *d_base = base >= 0 ? (int const *)up(&base, sizeof(int)) : nullptr;
  void *d_block = up(block ? block_buf : nullptr, (size_t)R_ * RECORD);
  int const split_smem = TILE * D_ * sizeof(bfloat16) + H_ * TILE * sizeof(float) + 16 * (D_ + 8) * sizeof(bfloat16);
  // the tile, the scores, then a 16-head tile of q
  int const merge_smem = MERGE * (SPLITS + 1) * sizeof(float);
  cudaFuncSetAttribute(split_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, split_smem);
  auto gather = block ? gather_kernel<true> : gather_kernel<false>;
  SI_CUDA_LAUNCH(gather<<<dim3(CHUNKS, R_), threads>>>((uint8_t const *)d_swa, (int const *)d_topk, (uint8_t const *)d_cache,
                                   (uint8_t const *)d_block, (bfloat16 *)d_rows, (int *)d_valid, d_base, m));
  SI_CUDA_LAUNCH(split_kernel<<<dim3(SPLITS, R_), threads, split_smem>>>((bfloat16 const *)d_q, (bfloat16 const *)d_rows,
                                                         (int const *)d_valid, (float const *)d_cos,
                                                         (float const *)d_sin, (float *)d_partial, (float *)d_lse,
                                                         scale, d_base, m));
  SI_CUDA_LAUNCH(merge_kernel<<<dim3(H_ / MERGE, R_), threads, merge_smem>>>((float const *)d_partial, (float const *)d_lse,
                                                              (float const *)d_sink, (bfloat16 *)d_out, m));
  if (rope_out != nullptr) {
    void *d_rope = up(nullptr, out_b), *d_fused = up(nullptr, out_b);
    SI_CUDA_LAUNCH(inverse_rope_kernel<<<H_ / GROUP, threads>>>((bfloat16 const *)d_out, (float const *)d_cos,
                                                 (float const *)d_sin, (bfloat16 *)d_rope, d_base, m));
    SI_CUDA_LAUNCH(merge_rope_kernel<<<dim3(H_ / MERGE, R_), threads, merge_smem>>>(
        (float const *)d_partial, (float const *)d_lse, (float const *)d_sink, (float const *)d_cos,
        (float const *)d_sin, (bfloat16 *)d_fused, d_base, m));
    cudaDeviceSynchronize();
    down(rope_out, d_rope, out_b);
    down(fused_out, d_fused, out_b);
    cudaFree(d_rope);
    cudaFree(d_fused);
  }
  cudaDeviceSynchronize();
  down(rows_out, d_rows, rows_b);
  down(out, d_out, out_b);
  cudaFree((void *)d_base);
  cudaFree(d_block);
  for (void *p : {d_swa, d_topk, d_cache, d_q, d_sink, d_rows, d_partial, d_lse, d_out, d_valid, d_cos, d_sin}) {
    cudaFree(p);
  }
  release(m);
  return (int)cudaGetLastError();
}

// v41_swa_kv_store then v41_kv_gather, and the two as one task (patch 0039), from the same ring, top-k, compressed
// records and block buffer, with the pass's slots of the store's buffer (the ring's, or the whole block buffer)
// stale first: every byte of rows, valid, the ring and the block buffer must agree. *diff: the bytes that differ.
extern "C" int attn_store_gather(void const *swa, void const *topk, void const *cache_c, void const *block_buf,
                                 void const *kv_in, void const *w, void const *cos, void const *sin, float eps,
                                 int num_tokens, int kv_len, int threads, int base, int block, int *diff) {
  size_t const swa_b = (size_t)SLOTS_ * RECORD, topk_b = sizeof(int) * R_ * (K_ ? K_ : 1);
  size_t const cache_b = (size_t)(C_ ? C_ : 1) * RECORD, block_b = (size_t)R_ * RECORD;
  size_t const rows_b = sizeof(bfloat16) * R_ * WIDTH * D_, valid_b = sizeof(int) * R_ * WIDTH;
  size_t const table_b = sizeof(float) * POSITIONS_ * (ROPE_ / 2);
  Meta m = meta(num_tokens, kv_len);
  // the pass's rows: with a base, R_ rows at base + t (v41_step), else num_tokens ending at kv_len
  int const first = base >= 0 ? base : kv_len - num_tokens, pass_rows = base >= 0 ? R_ : num_tokens;
  // the store's buffer: the pass's slots stale
  uint8_t *h_swa = (uint8_t *)malloc(swa_b), *h_block = (uint8_t *)malloc(block_b);
  memcpy(h_swa, swa, swa_b);
  memcpy(h_block, block_buf, block_b);
  for (int t = 0; t < pass_rows; ++t) {
    memset(block ? h_block + ((first + t) % R_) * RECORD : h_swa + ((first + t) % SLOTS_) * RECORD, 0xA5, RECORD);
  }
  void *d_topk = up(topk, topk_b), *d_cache = up(cache_c, cache_b), *d_kv = up(kv_in, sizeof(bfloat16) * R_ * D_);
  void *d_w = up(w, sizeof(bfloat16) * D_), *d_cos = up(cos, table_b), *d_sin = up(sin, table_b);
  int const *d_base = base >= 0 ? (int const *)up(&base, sizeof(int)) : nullptr;
  void *swa_d[2], *block_d[2], *rows_d[2], *valid_d[2];
  for (int k = 0; k < 2; k++) {
    swa_d[k] = up(h_swa, swa_b);
    block_d[k] = up(h_block, block_b);
    rows_d[k] = up(nullptr, rows_b);
    valid_d[k] = up(nullptr, valid_b);
  }
  int const store_smem = (D_ + 32) * sizeof(float);
  int const fused_smem = (R_ * RECORD + 15) / 16 * 16 + store_smem;
  auto gather = block ? gather_kernel<true> : gather_kernel<false>;
  if (block) {
    SI_CUDA_LAUNCH(store_kernel<R_><<<1, threads, store_smem>>>((bfloat16 const *)d_kv, (bfloat16 const *)d_w, (float const *)d_cos,
                                                 (float const *)d_sin, (uint8_t *)block_d[0], d_base, eps, m));
  } else {
    SI_CUDA_LAUNCH(store_kernel<SLOTS_><<<1, threads, store_smem>>>((bfloat16 const *)d_kv, (bfloat16 const *)d_w,
                                                     (float const *)d_cos, (float const *)d_sin, (uint8_t *)swa_d[0],
                                                     d_base, eps, m));
  }
  SI_CUDA_LAUNCH(gather<<<dim3(CHUNKS, R_), threads>>>((uint8_t const *)swa_d[0], (int const *)d_topk, (uint8_t const *)d_cache,
                                        (uint8_t const *)block_d[0], (bfloat16 *)rows_d[0], (int *)valid_d[0], d_base,
                                        m));
  auto fused = block ? store_gather_kernel<true> : store_gather_kernel<false>;
  SI_CUDA_LAUNCH(fused<<<dim3(CHUNKS, R_), threads, fused_smem>>>((bfloat16 const *)d_kv, (bfloat16 const *)d_w,
                                                   (float const *)d_cos, (float const *)d_sin, (uint8_t *)swa_d[1],
                                                   (int const *)d_topk, (uint8_t const *)d_cache,
                                                   (uint8_t *)block_d[1], (bfloat16 *)rows_d[1], (int *)valid_d[1],
                                                   d_base, eps, m));
  cudaDeviceSynchronize();
  int n = 0;
  size_t const sizes[4] = {swa_b, block_b, rows_b, valid_b};
  void **bufs[4] = {swa_d, block_d, rows_d, valid_d};
  for (int b = 0; b < 4; b++) {
    uint8_t *x = (uint8_t *)malloc(sizes[b]), *y = (uint8_t *)malloc(sizes[b]);
    down(x, bufs[b][0], sizes[b]);
    down(y, bufs[b][1], sizes[b]);
    for (size_t i = 0; i < sizes[b]; i++) {
      n += x[i] != y[i];
    }
    free(x);
    free(y);
    cudaFree(bufs[b][0]);
    cudaFree(bufs[b][1]);
  }
  *diff = n;
  free(h_swa);
  free(h_block);
  cudaFree((void *)d_base);
  for (void *p : {d_topk, d_cache, d_kv, d_w, d_cos, d_sin}) {
    cudaFree(p);
  }
  release(m);
  return (int)cudaGetLastError();
}

// the index logits of R rows of index queries over PAGES_ pages of index K, a pass of num_tokens rows; out [R, N]
extern "C" int attn_logits(void const *q, void const *w, void const *k, void const *k_scale, void *out,
                           int num_tokens, int kv_len, int threads) {
  size_t const q_b = (size_t)R_ * IH_ * ID_, w_b = sizeof(float) * R_ * IH_, k_b = (size_t)PAGES_ * PS_ * ID_;
  size_t const s_b = sizeof(float) * PAGES_ * PS_, out_b = sizeof(bfloat16) * R_ * N_;
  Meta m = meta(num_tokens, kv_len);
  void *d_q = up(q, q_b), *d_w = up(w, w_b), *d_k = up(k, k_b), *d_s = up(k_scale, s_b), *d_out = up(nullptr, out_b);
  int const smem = (IH_ * (ID_ + 4) + PS_ * ID_) * sizeof(float);
  cudaFuncSetAttribute(logits_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  SI_CUDA_LAUNCH(logits_kernel<<<dim3(PAGES_, R_), threads, smem>>>((uint8_t const *)d_q, (float const *)d_w, (uint8_t const *)d_k,
                                                    (float const *)d_s, (bfloat16 *)d_out, m));
  cudaDeviceSynchronize();
  down(out, d_out, out_b);
  for (void *p : {d_q, d_w, d_k, d_s, d_out}) {
    cudaFree(p);
  }
  release(m);
  return (int)cudaGetLastError();
}

// the index top-k of R rows of N_ bf16 logits, a pass of num_tokens rows ending at kv_len; out [R, K]
extern "C" int attn_topk(void const *logits, void *out, int num_tokens, int kv_len, int threads) {
  size_t const logits_b = sizeof(bfloat16) * R_ * N_, out_b = sizeof(int) * R_ * K_;
  Meta m = meta(num_tokens, kv_len);
  void *d_logits = up(logits, logits_b), *d_out = up(nullptr, out_b);
  cudaMemset(d_out, 0xff, out_b);  // -1: a row the task skips stays -1
  int const smem = (256 + ((N_ + 31) / 32 + 3) / 4 * 4 + 4 + (K_ + 63) / 64 * 64) * 4 + N_ * 2;  // the header's
  SI_CUDA_LAUNCH(topk_kernel<<<dim3(1, R_), threads, smem>>>((bfloat16 const *)d_logits, (int *)d_out, m));
  cudaDeviceSynchronize();
  down(out, d_out, out_b);
  cudaFree(d_logits);
  cudaFree(d_out);
  release(m);
  return (int)cudaGetLastError();
}

// hop_criteria: the merge with its inverse RoPE (patch 0036) for a pass of `rows` token rows, kernel-only
// microseconds per launch: us[0] on the plan's grid (H / MERGE head groups, rows), us[1] one block per row over every
// head, as the last of a row's split tasks would run it (a last-arriver merge). Zeros in (the time does not depend
// on the values); cold: each launch timed alone after a write of twice the card's L2, else the best of 5 runs of
// `reps` back-to-back launches, each run after ~20 ms of spinning (an idle card runs a 1-CTA kernel far slower).
template <int G>
__global__ void merge_rope_group_kernel(float const *partial, float const *lse, float const *sink, float const *cos,
                                        float const *sin, bfloat16 *out, Meta m) {
  int const g = blockIdx.x, t = blockIdx.y;
  kernel::v41_sparse_mla_merge_rope_hopper_impl<bfloat16, float, SPLITS, G, D_, H_ * D_, H_, ROPE_, PS_, true>(
      partial + (size_t)t * SPLITS * H_ * D_ + g * G * D_, lse + (size_t)t * SPLITS * H_ + g * G, sink + g * G, cos,
      sin, out + (size_t)t * H_ * D_ + g * G * D_, nullptr, R_, m.qo, m.kv, m.last, t);
}
__global__ void spin_kernel(long long cycles) {
  long long const t = clock64();
  while (clock64() - t < cycles) {
  }
}
template <class F> static float time_us(F launch, int reps, bool cold) {
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  int dev = 0, l2 = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
  size_t const flush_b = 2 * (size_t)l2;
  void *flush = cold ? up(nullptr, flush_b) : nullptr;
  float best = 1e30f;
  for (int run = 0; run < 5; run++) {
    for (int i = 0; i < 10; i++) {
      SI_CUDA_LAUNCH(spin_kernel<<<1, 32>>>(5000000));
    }
    launch();
    cudaDeviceSynchronize();
    float ms = 0.0f;
    if (cold) {
      for (int i = 0; i < reps; i++) {
        cudaMemsetAsync(flush, i & 0xff, flush_b);
        cudaEventRecord(a);
        launch();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float one = 0.0f;
        cudaEventElapsedTime(&one, a, b);
        ms += one;
      }
    } else {
      cudaEventRecord(a);
      for (int i = 0; i < reps; i++) {
        launch();
      }
      cudaEventRecord(b);
      cudaEventSynchronize(b);
      cudaEventElapsedTime(&ms, a, b);
    }
    best = fminf(best, 1e3f * ms / reps);
  }
  cudaFree(flush);
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return best;
}
extern "C" int attn_merge_time(float *us, int rows, int threads, int reps, int cold) {
  size_t const partial_b = sizeof(float) * rows * SPLITS * H_ * D_, lse_b = sizeof(float) * rows * SPLITS * H_;
  size_t const table_b = sizeof(float) * POSITIONS_ * (ROPE_ / 2);
  Meta m = meta(rows, rows + 100);
  float *partial = (float *)up(nullptr, partial_b), *lse = (float *)up(nullptr, lse_b);
  float *sink = (float *)up(nullptr, sizeof(float) * H_), *cos = (float *)up(nullptr, table_b);
  float *sin = (float *)up(nullptr, table_b);
  bfloat16 *out = (bfloat16 *)up(nullptr, sizeof(bfloat16) * rows * H_ * D_);
  for (int i = 0; i < 100; i++) {
    SI_CUDA_LAUNCH(spin_kernel<<<1, 32>>>(5000000));
  }
  cudaDeviceSynchronize();
  us[0] = time_us([&] {
    SI_CUDA_LAUNCH(merge_rope_group_kernel<MERGE><<<dim3(H_ / MERGE, rows), threads, MERGE * (SPLITS + 1) * sizeof(float)>>>(
        partial, lse, sink, cos, sin, out, m));
  }, reps, cold);
  us[1] = time_us([&] {
    SI_CUDA_LAUNCH(merge_rope_group_kernel<H_><<<dim3(1, rows), threads, H_ * (SPLITS + 1) * sizeof(float)>>>(partial, lse, sink,
                                                                                            cos, sin, out, m));
  }, reps, cold);
  for (void *p : {(void *)partial, (void *)lse, (void *)sink, (void *)cos, (void *)sin, (void *)out}) {
    cudaFree(p);
  }
  release(m);
  return (int)cudaGetLastError();
}
