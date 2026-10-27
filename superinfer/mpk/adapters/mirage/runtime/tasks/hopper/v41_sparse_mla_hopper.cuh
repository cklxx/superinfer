// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/utils.cuh"
#include "v41_kv_common_hopper.cuh"
#include <math.h>

// ================= DeepSeek-V4.1 sparse MLA decode: split + merge ===========
//
// Reference: superinfer/mpk/builders/v41_attention.py `_attend_tiles` (split
// tasks `v41_sm90_sparse_mla_split`, then `v41_sm90_sparse_mla_merge`). One
// latent KV head, K = V: every query head attends over the same gathered rows.
//
// split, one task per tile of TILE_ROWS gathered rows (grid.x = splits):
//   q        T    [NUM_HEADS, HEAD_DIM]            whole latent query, before RoPE
//   cos,sin  TC   [max_position, ROTARY_DIM / 2]   the layer's tables
// The split rotates the query: interleaved RoPE on the last ROTARY_DIM lanes of
// each head at the row's position p_t = kv_len - num_tokens + t (pair i is
// lanes (2i, 2i + 1) of that span), in fp32, unrounded, as the CPU reference
// rotates it in _attend_split_row (adapters/cpu/runtime.py _rotate); the
// output is un-rotated by v41_inverse_rope.
//   rows     T    [TILE_ROWS, HEAD_DIM]            this task's rows (dequantized)
//   valid    int32 [TILE_ROWS]                     the gather's mask: a row with
//                                                   0 gets no softmax weight
//   partial  fp32 [NUM_HEADS, HEAD_DIM]            o_j = sum_t p_t v_t / sum_t p_t
//   lse      fp32 [NUM_HEADS]                      m_j + log(sum_t p_t)
// with p_t = exp(s_t - m_j), s_t = softmax_scale * q . row_t, m_j = max_t s_t,
// over the valid rows t; a tile with none gives partial 0, lse -inf.
// Tensor cores (mma.sync m16n8k16, bf16 operands, fp32 accumulate; sm80+), in
// 16-head tiles (NUM_HEADS a multiple of 16). The tile and one head tile of q
// arrive by cp.async; the tile is swizzled (16-byte chunk c of row r at
// c ^ (r % 8)) so ldmatrix's 8 rows hit distinct banks. Three steps per head
// tile: the scores, a warp per 8 rows, q . row with q as stored (bf16) outside
// the rotary dims and rotated in fp32 as hi + lo bf16 inside them (q = hi + lo
// to about 2^-16); an exact two-pass softmax per head (max, then exp and sum),
// p normalized by the sum in place; then sum_t p_t v_t, a warp per 16 dims,
// p again as hi + lo bf16. A row past TILE_ROWS or masked contributes exactly 0
// (p = 0 and its B operand zeroed: the row may hold anything). Not bit-identical
// to the fp32 FMA chains it replaced: within ATTN-DEVICE-CHECK's bound.
// Shared memory: the tile, TILE_ROWS * HEAD_DIM * sizeof(T) bytes, then the
// scores, NUM_HEADS * TILE_ROWS * 4, then q's head tile, 16 * (HEAD_DIM + 8) *
// sizeof(T) (64 + 16 + 16.25 KB at 64 rows of 512 bf16 and 64 heads).
//
// merge, grid.x splits the heads (NUM_HEADS here is the task's share):
//   partial  fp32 [NUM_SPLITS, *, HEAD_DIM]  split stride PARTIAL_SPLIT_STRIDE floats
//   lse      fp32 [NUM_SPLITS, *]            split stride LSE_SPLIT_STRIDE floats
//   sink     fp32 [NUM_HEADS] or nullptr      per-head attention sink logit
//   out      T    [NUM_HEADS * HEAD_DIM]
//   out = sum_j e^(lse_j - M) o_j / (sum_j e^(lse_j - M) + e^(sink - M)), 0 if
//   no split saw a row. Shared memory: NUM_HEADS * (NUM_SPLITS + 1) * 4 bytes.
// Both run one task per token row of the pass (grid.y; one at R = 1): `row` is
// that row, and a row past the pass's num_tokens (qo_indptr) returns at once,
// so a decode step through an R-row plan attends one row, not R (patch 0014).
// With pos_base (int32 [1], the DSpark draft pass; nullptr otherwise) the
// split's ROWS rows sit at pos_base[0] + t instead (v41_step, patch 0026).
// Any blockDim.x that is a multiple of 32.

namespace kernel {

// the split's tensor-core steps (mma.sync m16n8k16, bf16 operands, fp32 accumulate; sm80+)
__device__ __forceinline__ void v41_attn_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// x = hi + lo in two bf16 (hi round-to-nearest, lo the rounded remainder): products with a bf16 operand keep
// x to about 2^-16 relative
__device__ __forceinline__ void v41_attn_split2(float x, float y, uint32_t &hi, uint32_t &lo) {
  __nv_bfloat162 const h = __floats2bfloat162_rn(x, y);
  __nv_bfloat162 const l = __floats2bfloat162_rn(x - __low2float(h), y - __high2float(h));
  hi = *reinterpret_cast<uint32_t const *>(&h);
  lo = *reinterpret_cast<uint32_t const *>(&l);
}

__device__ __forceinline__ void v41_attn_ldsm4(uint32_t (&r)[4], void const *p, bool trans) {
  uint32_t const a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  if (trans) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
  } else {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
  }
}

__device__ __forceinline__ void v41_attn_cp16(void *dst, void const *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))),
               "l"(src));
}
__device__ __forceinline__ void v41_attn_cp_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void v41_attn_cp_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }

template <typename T,
          typename TC,
          int NUM_HEADS,
          int HEAD_DIM,
          int TILE_ROWS,
          int ROTARY_DIM,
          int PAGE_SIZE>
__device__ __forceinline__ void
    v41_sparse_mla_split_hopper_impl(void const *q_ptr,
                                     void const *rows_ptr,
                                     void const *valid_ptr,
                                     void const *cos_ptr,
                                     void const *sin_ptr,
                                     void *partial_ptr,
                                     void *lse_ptr,
                                     float softmax_scale,
                                     int const *pos_base,
                                     int pass_rows,
                                     int const *qo_indptr,
                                     int const *paged_kv_indptr,
                                     int const *paged_kv_last_page_len,
                                     int row) {
  static_assert(ROTARY_DIM % 16 == 0 && ROTARY_DIM <= HEAD_DIM,
                "rotary pairs stay inside a lane's bf16 pairs");
  static_assert(sizeof(T) == 2, "16-bit rows");
  static_assert(NUM_HEADS % 16 == 0 && HEAD_DIM % 32 == 0 && ROTARY_DIM % 32 == 0,
                "16-head mma tiles; the rotary dims a whole number of 32-dim steps");
  int num_tokens, kv_len;
  v41_step<PAGE_SIZE>(pos_base, pass_rows, qo_indptr, paged_kv_indptr,
                      paged_kv_last_page_len, num_tokens, kv_len);
  if (row >= num_tokens) {
    return;
  }
  int const pos = kv_len - num_tokens + row;
  constexpr int HALF = ROTARY_DIM / 2, ROPE_FROM = HEAD_DIM - ROTARY_DIM;
  TC const *cos_row = static_cast<TC const *>(cos_ptr) + pos * HALF;
  TC const *sin_row = static_cast<TC const *>(sin_ptr) + pos * HALF;
  constexpr int MT = NUM_HEADS / 16;          // 16-head tiles
  constexpr int NT = (TILE_ROWS + 7) / 8;     // 8-row tiles of the scores
  constexpr int KS = (TILE_ROWS + 15) / 16;   // 16-row steps of PV
  constexpr int QS = HEAD_DIM + 8; // q's smem row: 16 bytes of padding keep ldmatrix's 8 rows on distinct banks
  extern __shared__ char smem[];
  T *tile = reinterpret_cast<T *>(smem);
  float *score = reinterpret_cast<float *>(tile + TILE_ROWS * HEAD_DIM); // [NUM_HEADS][TILE_ROWS]
  T *qs = reinterpret_cast<T *>(score + NUM_HEADS * TILE_ROWS);         // [16][QS]: one head tile of q

  T const *q = static_cast<T const *>(q_ptr);
  uint4 const *rows = static_cast<uint4 const *>(rows_ptr);
  int const *valid = static_cast<int const *>(valid_ptr);
  float *partial = static_cast<float *>(partial_ptr);
  float *lse = static_cast<float *>(lse_ptr);
  // warp from lane 0: warp-uniform to the compiler (a CALL in worker_kernel serializes wgmma, C7509)
  int const warp = __shfl_sync(0xffffffff, threadIdx.x / 32, 0), lane = threadIdx.x % 32;
  int const num_warps = blockDim.x / 32;
  int const g = lane / 4, c2 = (lane % 4) * 2; // the mma fragments' row and column pair
  constexpr int ROW_VECS = HEAD_DIM * (int)sizeof(T) / 16;
  // q's head tile h0 into qs (cp.async, 16 bytes a copy)
  auto stage_q = [&](int h0) {
    for (int i = threadIdx.x; i < 16 * ROW_VECS; i += blockDim.x) {
      int const h = i / ROW_VECS, c = (i % ROW_VECS) * 8;
      v41_attn_cp16(qs + h * QS + c, q + (h0 + h) * HEAD_DIM + c);
    }
    v41_attn_cp_commit();
  };
  constexpr int TILE_VECS = TILE_ROWS * ROW_VECS;
  // the tile swizzled: row r's 16-byte chunk c at chunk c ^ (r % 8), so ldmatrix's 8 rows hit distinct banks
  static_assert(ROW_VECS % 8 == 0, "");
  for (int i = threadIdx.x; i < TILE_VECS; i += blockDim.x) {
    int const r = i / ROW_VECS;
    v41_attn_cp16(reinterpret_cast<uint4 *>(tile) + r * ROW_VECS + ((i % ROW_VECS) ^ (r % 8)), rows + i);
  }
  stage_q(0);
  // the rotation of a lane's q pairs in the last ROTARY_DIM dims: rope step k (16 dims), pair j (dims c2, c2 + 8)
  constexpr int RS = ROTARY_DIM / 16;
  float rc[RS][2], rsn[RS][2];
#pragma unroll
  for (int k = 0; k < RS; ++k) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int const i = (k * 16 + c2 + j * 8) / 2;
      rc[k][j] = static_cast<float>(cos_row[i]);
      rsn[k][j] = static_cast<float>(sin_row[i]);
    }
  }
  bool live[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
    for (int j = 0; j < 4; ++j) { // b regs: row ks * 16 + c2 + j % 2 (+ 8 for j >= 2)
      int const r = ks * 16 + c2 + (j & 1) + (j >> 1) * 8;
      live[ks][j] = r < TILE_ROWS && valid[r];
    }
  }
  v41_attn_cp_wait_all();
  __syncthreads();

  // 1. s[h][r] = softmax_scale * q_h . row_r (-inf for an invalid row): q (A, 16 heads x 16 dims) from qs, the rows
  // as stored (B, 16 dims x 8 rows); a warp per 8-row tile. q is bf16, so a step outside the rotary dims is one
  // mma; a rotary step rotates the pairs in fp32 and takes q as hi + lo bf16, two mmas
  for (int mt = 0; mt < MT; ++mt) {
    int const h0 = mt * 16;
    if (mt > 0) {
      __syncthreads(); // every warp is past the last head tile's qs
      stage_q(h0);
      v41_attn_cp_wait_all();
      __syncthreads();
    }
    // A by ldmatrix: lane l gives head (l % 8) + 8 ((l / 8) & 1) at dims 8 (l / 16) of a 16-dim step
    T const *asrc = qs + (lane % 8 + ((lane / 8) & 1) * 8) * QS + (lane / 16) * 8;
    for (int nt = warp; nt < NT; nt += num_warps) {
      int const r0 = nt * 8;
      // B by ldmatrix: lane l gives row r0 + l % 8 (the tile's last past its end) at dims 8 (l / 8) of a 32-dim step
      int const lr = r0 + lane % 8 < TILE_ROWS ? r0 + lane % 8 : TILE_ROWS - 1;
      T const *brow = tile + lr * HEAD_DIM;
      int const bx = lr % 8;
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // two mma chains
#pragma unroll 4
      for (int k0 = 0; k0 < ROPE_FROM; k0 += 32) {
        uint32_t a0[4], a1[4], b[4];
        v41_attn_ldsm4(b, brow + ((k0 / 8 + lane / 8) ^ bx) * 8, false);
        v41_attn_ldsm4(a0, asrc + k0, false);
        v41_attn_ldsm4(a1, asrc + k0 + 16, false);
        v41_attn_mma(acc, a0[0], a0[1], a0[2], a0[3], b[0], b[1]);
        v41_attn_mma(acc1, a1[0], a1[1], a1[2], a1[3], b[2], b[3]);
      }
#pragma unroll
      for (int k = 0; k < RS; k += 2) {
        int const k0 = ROPE_FROM + k * 16;
        uint32_t b[4];
        v41_attn_ldsm4(b, brow + ((k0 / 8 + lane / 8) ^ bx) * 8, false);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          uint32_t a[4], hi[4], lo[4];
          v41_attn_ldsm4(a, asrc + k0 + s * 16, false);
#pragma unroll
          for (int j = 0; j < 4; ++j) { // a_j: head g (+ 8 for odd j), dims c2, c2 + 1 (+ 8 for j >= 2)
            __nv_bfloat162 const v = *reinterpret_cast<__nv_bfloat162 const *>(&a[j]);
            float const x = __low2float(v), y = __high2float(v);
            float const cs = rc[k + s][j >> 1], sn = rsn[k + s][j >> 1];
            v41_attn_split2(x * cs - y * sn, y * cs + x * sn, hi[j], lo[j]);
          }
          v41_attn_mma(acc, hi[0], hi[1], hi[2], hi[3], b[2 * s], b[2 * s + 1]);
          v41_attn_mma(acc1, lo[0], lo[1], lo[2], lo[3], b[2 * s], b[2 * s + 1]);
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[j] += acc1[j];
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) { // c_j: head h0 + g (+ 8 for j >= 2), row r0 + c2 + j % 2
        int const r = r0 + c2 + (j & 1);
        if (r < TILE_ROWS) {
          score[(h0 + g + (j >> 1) * 8) * TILE_ROWS + r] = valid[r] ? acc[j] * softmax_scale : -INFINITY;
        }
      }
    }
  }
  __syncthreads();
  // 2. per head: m = max_r s, p_r = exp(s_r - m) / l into score, l = sum_r exp(s_r - m); lse = m + log l
  for (int h = warp; h < NUM_HEADS; h += num_warps) {
    float *sh = score + h * TILE_ROWS;
    float mx = -INFINITY;
    for (int r = lane; r < TILE_ROWS; r += 32) {
      mx = fmaxf(mx, sh[r]);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, offset));
    }
    float sum = 0.0f;
    for (int r = lane; r < TILE_ROWS; r += 32) {
      float const pr = mx == -INFINITY ? 0.0f : expf(sh[r] - mx);
      sh[r] = pr;
      sum += pr;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      sum += __shfl_xor_sync(0xffffffff, sum, offset);
    }
    float const inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int r = lane; r < TILE_ROWS; r += 32) {
      sh[r] *= inv;
    }
    if (lane == 0) {
      lse[h] = sum > 0.0f ? mx + logf(sum) : -INFINITY;
    }
  }
  __syncthreads();
  // 3. o_h = sum_r p_r row_r: p as hi + lo bf16 (A, 16 heads x 16 rows), the rows transposed (B, 16 rows x 8 dims);
  // a warp per (head tile, 16 dims). Rows past the tile or masked get p = 0 and a zero B (the row may be anything)
  constexpr int DT = HEAD_DIM / 16;
  for (int mt = 0; mt < MT; ++mt) {
    int const h0 = mt * 16;
    uint32_t pa[KS][2][4]; // [step][hi, lo][a_j]: head h0 + g (+ 8 odd j), rows ks * 16 + c2 (+ 8 for j >= 2), a pair
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int const r = ks * 16 + c2 + (j >> 1) * 8;
        float const *sp = score + (h0 + g + (j & 1) * 8) * TILE_ROWS + r;
        float const x = r < TILE_ROWS ? sp[0] : 0.0f, y = r + 1 < TILE_ROWS ? sp[1] : 0.0f;
        v41_attn_split2(x, y, pa[ks][0][j], pa[ks][1][j]);
      }
    }
    // two 16-dim tiles at a time (four independent mma chains)
    for (int dt = warp; dt < DT; dt += 2 * num_warps) {
      bool const two = dt + num_warps < DT;
      float acc[2][2][4] = {};
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        // lane l: row ks * 16 + l % 8 (+ 8 for odd l / 8), dims d0 (+ 8 for l / 8 >= 2)
        int const lr0 = ks * 16 + lane % 8 + ((lane / 8) & 1) * 8;
        int const lr = lr0 < TILE_ROWS ? lr0 : TILE_ROWS - 1;
        uint32_t const keep[2] = {(live[ks][0] ? 0x0000FFFFu : 0u) | (live[ks][1] ? 0xFFFF0000u : 0u),
                                  (live[ks][2] ? 0x0000FFFFu : 0u) | (live[ks][3] ? 0xFFFF0000u : 0u)};
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          if (t == 1 && !two) {
            break;
          }
          uint32_t b[4];
          v41_attn_ldsm4(b, tile + lr * HEAD_DIM + (((dt + t * num_warps) * 2 + lane / 16) ^ (lr % 8)) * 8, true);
          // b[0], b[1]: dims d0 .. d0 + 7, rows (c2, c2 + 1) and (+ 8); b[2], b[3]: dims d0 + 8 ..
#pragma unroll
          for (int n = 0; n < 2; ++n) {
            uint32_t const b0 = b[2 * n] & keep[0], b1 = b[2 * n + 1] & keep[1];
#pragma unroll
            for (int x = 0; x < 2; ++x) {
              v41_attn_mma(acc[t][n], pa[ks][x][0], pa[ks][x][1], pa[ks][x][2], pa[ks][x][3], b0, b1);
            }
          }
        }
      }
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        if (t == 1 && !two) {
          break;
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) { // c: heads h0 + g (+ 8), dims d0 + 8 n + c2, + 1
          float *o = partial + (h0 + g) * HEAD_DIM + (dt + t * num_warps) * 16 + n * 8 + c2;
          *reinterpret_cast<float2 *>(o) = make_float2(acc[t][n][0], acc[t][n][1]);
          *reinterpret_cast<float2 *>(o + 8 * HEAD_DIM) = make_float2(acc[t][n][2], acc[t][n][3]);
        }
      }
    }
  }
}

template <typename T,
          int NUM_SPLITS,
          int NUM_HEADS,
          int HEAD_DIM,
          int PARTIAL_SPLIT_STRIDE,
          int LSE_SPLIT_STRIDE>
__device__ __forceinline__ void
    v41_sparse_mla_merge_hopper_impl(void const *partial_ptr,
                                     void const *lse_ptr,
                                     void const *sink_ptr,
                                     void *output_ptr,
                                     int const *qo_indptr,
                                     int row) {
  if (row >= qo_indptr[1] - qo_indptr[0]) {
    return;
  }
  extern __shared__ char smem[];
  float *weight = reinterpret_cast<float *>(smem); // [NUM_HEADS][NUM_SPLITS]
  float *inv_den = weight + NUM_HEADS * NUM_SPLITS; // [NUM_HEADS]
  float const *partial = static_cast<float const *>(partial_ptr);
  float const *lse = static_cast<float const *>(lse_ptr);
  float const *sink = static_cast<float const *>(sink_ptr);
  T *out = static_cast<T *>(output_ptr);

  for (int h = threadIdx.x; h < NUM_HEADS; h += blockDim.x) {
    float peak = -INFINITY;
    for (int j = 0; j < NUM_SPLITS; ++j) {
      peak = fmaxf(peak, lse[j * LSE_SPLIT_STRIDE + h]);
    }
    float total = 0.0f;
    // the sink joins the reference point so e^(sink - safe) cannot overflow
    float const top = sink != nullptr ? fmaxf(peak, sink[h]) : peak;
    float const safe = isinf(top) ? 0.0f : top;
    for (int j = 0; j < NUM_SPLITS; ++j) {
      float const w = expf(lse[j * LSE_SPLIT_STRIDE + h] - safe); // 0 at -inf
      weight[h * NUM_SPLITS + j] = w;
      total += w;
    }
    float const den = total + (sink != nullptr ? expf(sink[h] - safe) : 0.0f);
    inv_den[h] = isinf(peak) ? 0.0f : 1.0f / den;
  }
  __syncthreads();
  for (int k = threadIdx.x; k < NUM_HEADS * HEAD_DIM; k += blockDim.x) {
    int const h = k / HEAD_DIM;
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < NUM_SPLITS; ++j) {
      sum = fmaf(weight[h * NUM_SPLITS + j],
                 partial[j * PARTIAL_SPLIT_STRIDE + k],
                 sum);
    }
    out[k] = static_cast<T>(sum * inv_den[h]);
  }
}

// merge with the inverse RoPE as its epilogue (patch 0036): out holds what merge then v41_inverse_rope wrote, bit
// for bit. Lanes [0, HEAD_DIM - ROTARY_DIM) of a head are merge's; each rotated pair is merged in both lanes, rounded
// to T as merge stores it, then rotated as v41_inverse_rope rotates it (the conjugate, at the row's position:
// v41_step's kv_len - num_tokens + row, or pos_base[0] + row in the DSpark draft pass). One plan hop fewer.
// cos, sin TC [max_position, ROTARY_DIM / 2]. Shared memory as merge's. Interleaved, at lane counts that are
// multiples of 4 (the release's), a thread takes 4 lanes a step: 16-byte partial loads, the next step's issued before
// this step's stores, so a task's ~160 KB of partials stream instead of one round trip per item (the same sums).
template <typename T,
          typename TC,
          int NUM_SPLITS,
          int NUM_HEADS,
          int HEAD_DIM,
          int PARTIAL_SPLIT_STRIDE,
          int LSE_SPLIT_STRIDE,
          int ROTARY_DIM,
          int PAGE_SIZE,
          bool INTERLEAVED>
__device__ __forceinline__ void
    v41_sparse_mla_merge_rope_hopper_impl(void const *partial_ptr,
                                          void const *lse_ptr,
                                          void const *sink_ptr,
                                          void const *cos_ptr,
                                          void const *sin_ptr,
                                          void *output_ptr,
                                          int const *pos_base,
                                          int pass_rows,
                                          int const *qo_indptr,
                                          int const *paged_kv_indptr,
                                          int const *paged_kv_last_page_len,
                                          int row) {
  static_assert(ROTARY_DIM % 2 == 0 && ROTARY_DIM <= HEAD_DIM, "");
  constexpr int HALF = ROTARY_DIM / 2, PASS = HEAD_DIM - ROTARY_DIM, ITEMS = PASS + HALF;
  if (row >= qo_indptr[1] - qo_indptr[0]) {
    return;
  }
  extern __shared__ char smem[];
  float *weight = reinterpret_cast<float *>(smem); // [NUM_HEADS][NUM_SPLITS]
  float *inv_den = weight + NUM_HEADS * NUM_SPLITS; // [NUM_HEADS]
  float const *partial = static_cast<float const *>(partial_ptr);
  float const *lse = static_cast<float const *>(lse_ptr);
  float const *sink = static_cast<float const *>(sink_ptr);
  T *out = static_cast<T *>(output_ptr);

  for (int h = threadIdx.x; h < NUM_HEADS; h += blockDim.x) {
    float peak = -INFINITY;
    for (int j = 0; j < NUM_SPLITS; ++j) {
      peak = fmaxf(peak, lse[j * LSE_SPLIT_STRIDE + h]);
    }
    float total = 0.0f;
    float const top = sink != nullptr ? fmaxf(peak, sink[h]) : peak;
    float const safe = isinf(top) ? 0.0f : top;
    for (int j = 0; j < NUM_SPLITS; ++j) {
      float const w = expf(lse[j * LSE_SPLIT_STRIDE + h] - safe);
      weight[h * NUM_SPLITS + j] = w;
      total += w;
    }
    float const den = total + (sink != nullptr ? expf(sink[h] - safe) : 0.0f);
    inv_den[h] = isinf(peak) ? 0.0f : 1.0f / den;
  }
  __syncthreads();
  // merge's value of lane k (h = k / HEAD_DIM), rounded as merge stores it
  auto merged = [&](int h, int k) {
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < NUM_SPLITS; ++j) {
      sum = fmaf(weight[h * NUM_SPLITS + j], partial[j * PARTIAL_SPLIT_STRIDE + k], sum);
    }
    return static_cast<T>(sum * inv_den[h]);
  };
  int num_tokens, kv_len;
  v41_step<PAGE_SIZE>(pos_base, pass_rows, qo_indptr, paged_kv_indptr, paged_kv_last_page_len, num_tokens, kv_len);
  int const pos = kv_len - num_tokens + row;
  TC const *c_row = static_cast<TC const *>(cos_ptr) + pos * HALF;
  TC const *s_row = static_cast<TC const *>(sin_ptr) + pos * HALF;
  // (a quad of rotated lanes is two whole pairs: PASS a multiple of 4; every split's quads 16-byte aligned: the
  // stride a multiple of 4 floats and the task's partial pointer aligned, else the item loop below)
  if (INTERLEAVED && HEAD_DIM % 4 == 0 && PASS % 4 == 0 && PARTIAL_SPLIT_STRIDE % 4 == 0 &&
      reinterpret_cast<uintptr_t>(partial) % 16 == 0) {
    // 4 lanes a step (16-byte partial loads; a rotated quad is two whole pairs), each lane's sum and rounding as
    // merged's; the next step's loads issue before this step's stores (they may alias as far as the compiler knows)
    constexpr int QUADS = NUM_HEADS * HEAD_DIM / 4;
    float4 cur[NUM_SPLITS], nxt[NUM_SPLITS];
    auto load = [&](float4 (&p)[NUM_SPLITS], int q) {
#pragma unroll
      for (int j = 0; j < NUM_SPLITS; ++j) {
        p[j] = reinterpret_cast<float4 const *>(partial + j * PARTIAL_SPLIT_STRIDE)[q];
      }
    };
    int q = threadIdx.x;
    if (q < QUADS) {
      load(cur, q);
    }
    for (; q < QUADS; q += blockDim.x) {
      if (q + (int)blockDim.x < QUADS) {
        load(nxt, q + blockDim.x);
      }
      int const h = (4 * q) / HEAD_DIM, l = 4 * q - h * HEAD_DIM;
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < NUM_SPLITS; ++j) {
          float const pj = e == 0 ? cur[j].x : e == 1 ? cur[j].y : e == 2 ? cur[j].z : cur[j].w;
          sum = fmaf(weight[h * NUM_SPLITS + j], pj, sum);
        }
        v[e] = static_cast<float>(static_cast<T>(sum * inv_den[h]));
      }
      T *o = out + h * HEAD_DIM + l;
      if (l < PASS) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          o[e] = static_cast<T>(v[e]);
        }
      } else {
#pragma unroll
        for (int e = 0; e < 4; e += 2) {
          int const i = (l - PASS + e) / 2;
          float const c = static_cast<float>(c_row[i]);
          float const sn = static_cast<float>(s_row[i]);
          o[e] = static_cast<T>(v[e] * c + v[e + 1] * sn);
          o[e + 1] = static_cast<T>(v[e + 1] * c - v[e] * sn);
        }
      }
#pragma unroll
      for (int j = 0; j < NUM_SPLITS; ++j) {
        cur[j] = nxt[j];
      }
    }
    return;
  }
  for (int k = threadIdx.x; k < NUM_HEADS * ITEMS; k += blockDim.x) {
    int const h = k / ITEMS, j = k % ITEMS, head = h * HEAD_DIM;
    if (j < PASS) {
      out[head + j] = merged(h, head + j);
      continue;
    }
    int const i = j - PASS;
    int const ia = PASS + (INTERLEAVED ? 2 * i : i);
    int const ib = PASS + (INTERLEAVED ? 2 * i + 1 : i + HALF);
    float const c = static_cast<float>(c_row[i]);
    float const s = static_cast<float>(s_row[i]);
    float const a = static_cast<float>(merged(h, head + ia));
    float const b = static_cast<float>(merged(h, head + ib));
    out[head + ia] = static_cast<T>(a * c + b * s);
    out[head + ib] = static_cast<T>(b * c - a * s);
  }
}

} // namespace kernel
