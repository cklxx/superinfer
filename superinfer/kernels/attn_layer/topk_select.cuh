// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Top-k of fp32 logits by radix select, 8 bits a pass, shared by the indexer
// kernels (indexer.cu, back_half.cu). A slot's key is order_key(logit), 0 for
// an empty slot (-inf). The selection is every key above the k-th largest,
// then the first keys equal to it, emitted in slot order: deterministic.
//
// kRows rows are selected together over n CTAs. CTA `rank` holds `per` x
// kThreads keys of each row at keys[(r * per + i) * kThreads + t], for local
// slot t * per + i, so a warp's accesses hit distinct banks; slot order is
// CTA order, then local slot order. With n = 1 there is no global state. With
// n > 1 the CTAs must be co-resident: each pass adds the CTA's histogram to a
// global one and every CTA picks the digit from the sum, after a grid
// hand-off; the compaction scans per-CTA counts after one more. The last CTA
// to finish returns the global state to zero, so graph replays start clean.
#pragma once

#include <cstdint>

namespace topk {

constexpr int kPasses = 4;

// Monotone map of fp32 to uint32; 0 is reserved for "no entry".
__device__ __forceinline__ uint32_t order_key(float v) {
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Global state for n > 1, zero before the first launch:
// hist [kPasses][kRows][256], counts [n][kRows][2], bar [2].
struct Grid {
  int n = 1, rank = 0;
  int* hist = nullptr;
  int* counts = nullptr;
  int* bar = nullptr;
};

constexpr size_t grid_ints(int n, int rows) {
  return size_t(kPasses) * rows * 256 + size_t(n) * rows * 2 + 2;
}

template <int kRows>
struct Smem {
  alignas(16) int hist[kRows][256];
  int sh[32][2 * kRows];
  uint32_t prefix[kRows];
  int rem[kRows];
  int k[kRows];
  int base[kRows][3];  // gt and eq counts of lower CTAs, total gt
  bool last;
};

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void grid_sync(int* bar, int target) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    atomicAdd(bar, 1);
    while (ld_acquire(bar) < target) __nanosleep(32);
  }
  __syncthreads();
}

// Exclusive scans of v[j] over the CTA, all in one exchange; tot[j] gets the
// sums.
template <int kN, int kWarps>
__device__ __forceinline__ void block_scan(int (&v)[kN], int (*sh)[kN],
                                           int (&tot)[kN]) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
  for (int j = 0; j < kN; ++j) {
    int x = v[j];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    if (lane == 31) sh[warp][j] = x;
    v[j] = x - v[j];
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kN; ++j) {
    int base = 0, all = 0;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) {
      const int c = sh[i][j];
      base += i < warp ? c : 0;
      all += c;
    }
    v[j] += base;
    tot[j] = all;
  }
  __syncthreads();
}

// One warp: the digit d of a 256-bin histogram with
// count(digit > d) < rem <= count(digit >= d). On the first pass rem is
// k_max, clamped to the number of keys, which sets k.
template <int kRows>
__device__ __forceinline__ void pick_digit(Smem<kRows>& s, int r, int shift,
                                           int k_max) {
  const int lane = threadIdx.x % 32;
  // Lane l holds bins 255 - 8l down to 248 - 8l.
  const int4* h4 = reinterpret_cast<const int4*>(s.hist[r]);
  const int4 hi = h4[63 - 2 * lane], lo = h4[62 - 2 * lane];
  const int h[8] = {hi.w, hi.z, hi.y, hi.x, lo.w, lo.z, lo.y, lo.x};
  int above = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) above += h[j];
  int incl = above;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += y;
  }
  int rem = s.rem[r];
  if (shift == 24) {
    rem = min(k_max, __shfl_sync(0xffffffffu, incl, 31));
    if (lane == 0) s.k[r] = rem;
  }
  if (rem <= 0) {
    if (lane == 0) s.rem[r] = 0;
    return;
  }
  int c = incl - above;
  if (c < rem && rem <= incl) {
    int d = -1, below = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (d < 0 && c + h[j] >= rem) d = j, below = c;
      c += h[j];
    }
    s.prefix[r] |= uint32_t(255 - 8 * lane - d) << shift;
    s.rem[r] = rem - below;
  }
}

// Calls out(row, local slot, rank) for each row's selected keys; s.k[row]
// is then the row's k = min(k_max[row], keys in the row). Rows from `rows`
// on are empty and their keys are not read.
template <int kRows, int kThreads, int kWarps, class Emit>
__device__ __forceinline__ void select(const uint32_t* keys, int per,
                                       const int (&k_max)[kRows], const Grid& g,
                                       Smem<kRows>& s, Emit&& out,
                                       int rows = kRows) {
  static_assert(kRows <= kWarps);
  const int t = threadIdx.x, warp = t / 32;
  int* hs = &s.hist[0][0];
  for (int i = t; i < kRows; i += kThreads) s.prefix[i] = 0;
  uint32_t mask = 0;
  for (int pass = 0; pass < kPasses; ++pass) {
    const int shift = 24 - 8 * pass;
    for (int i = t; i < kRows * 256; i += kThreads) hs[i] = 0;
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const uint32_t prefix = s.prefix[r];
      if (r >= rows || (pass > 0 && s.rem[r] == 0)) continue;
      const uint32_t* kr = keys + r * per * kThreads + t;
      auto count = [&](uint32_t key) {
        if (key && (key & mask) == prefix)
          atomicAdd(&s.hist[r][(key >> shift) & 255], 1);
      };
      // Loads ahead of the atomics, which may alias them.
      int i = 0;
      for (; i + 4 <= per; i += 4) {
        uint32_t k4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) k4[j] = kr[(i + j) * kThreads];
#pragma unroll
        for (int j = 0; j < 4; ++j) count(k4[j]);
      }
      for (; i < per; ++i) count(kr[i * kThreads]);
    }
    if (g.n > 1) {
      int* gh = g.hist + pass * kRows * 256;
      __syncthreads();
      for (int i = t; i < kRows * 256; i += kThreads)
        if (hs[i]) atomicAdd(gh + i, hs[i]);
      grid_sync(g.bar, (pass + 1) * g.n);
      for (int i = t; i < kRows * 256; i += kThreads) hs[i] = __ldcg(gh + i);
    }
    __syncthreads();
    if (warp < kRows) pick_digit(s, warp, shift, k_max[warp]);
    __syncthreads();
    mask |= 255u << shift;
  }

  // o[2r], o[2r + 1]: this thread's first gt and eq rank in the CTA.
  int o[2 * kRows], tot[2 * kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const uint32_t prefix = s.prefix[r];
    int gt = 0, eq = 0;
    if (s.k[r] > 0)
#pragma unroll 4
      for (int i = 0; i < per; ++i) {
        const uint32_t key = keys[(r * per + i) * kThreads + t];
        gt += key > prefix;
        eq += key == prefix;
      }
    o[2 * r] = gt;
    o[2 * r + 1] = eq;
  }
  block_scan<2 * kRows, kWarps>(o, s.sh, tot);
  if (t == 0)
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      s.base[r][0] = 0;
      s.base[r][1] = 0;
      s.base[r][2] = tot[2 * r];
      if (g.n > 1) {
        g.counts[(g.rank * kRows + r) * 2] = tot[2 * r];
        g.counts[(g.rank * kRows + r) * 2 + 1] = tot[2 * r + 1];
      }
    }
  if (g.n > 1) {
    grid_sync(g.bar, (kPasses + 1) * g.n);
    if (warp < kRows) {
      const int lane = t % 32;
      int below_gt = 0, below_eq = 0, all_gt = 0;
      for (int c = lane; c < g.n; c += 32) {
        const int gt = __ldcg(g.counts + (c * kRows + warp) * 2);
        const int eq = __ldcg(g.counts + (c * kRows + warp) * 2 + 1);
        below_gt += c < g.rank ? gt : 0;
        below_eq += c < g.rank ? eq : 0;
        all_gt += gt;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        below_gt += __shfl_xor_sync(0xffffffffu, below_gt, o);
        below_eq += __shfl_xor_sync(0xffffffffu, below_eq, o);
        all_gt += __shfl_xor_sync(0xffffffffu, all_gt, o);
      }
      if (lane == 0) {
        s.base[warp][0] = below_gt;
        s.base[warp][1] = below_eq;
        s.base[warp][2] = all_gt;
      }
    }
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    if (s.k[r] == 0) continue;
    const uint32_t prefix = s.prefix[r];
    const int rem = s.rem[r], n_gt = s.base[r][2];
    int at_gt = s.base[r][0] + o[2 * r], at_eq = s.base[r][1] + o[2 * r + 1];
    for (int i = 0; i < per; ++i) {
      const uint32_t key = keys[(r * per + i) * kThreads + t];
      int at = -1;
      if (key > prefix) {
        at = at_gt++;
      } else if (key == prefix) {
        if (at_eq < rem) at = n_gt + at_eq;
        ++at_eq;
      }
      if (at >= 0) out(r, t * per + i, at);
    }
  }

  if (g.n > 1) {
    if (t == 0) s.last = atomicAdd(g.bar + 1, 1) == g.n - 1;
    __syncthreads();
    if (s.last) {
      for (int i = t; i < kPasses * kRows * 256; i += kThreads) g.hist[i] = 0;
      if (t == 0) g.bar[0] = g.bar[1] = 0;
    }
  }
}

// One row on one CTA, its keys in registers: thread t holds local slots
// t * kPer + i. The same rule and output as select<1>, without reading every
// key from shared memory on every pass.
template <int kPer, int kThreads, int kWarps, class Emit>
__device__ __forceinline__ void select_regs(const uint32_t (&key)[kPer],
                                            int k_max, Smem<1>& s,
                                            Emit&& out) {
  const int t = threadIdx.x, warp = t / 32;
  int o[2], tot[2];
  int* hs = s.hist[0];
  if (t == 0) s.prefix[0] = 0;
  uint32_t mask = 0;
  for (int pass = 0; pass < kPasses; ++pass) {
    const int shift = 24 - 8 * pass;
    for (int i = t; i < 256; i += kThreads) hs[i] = 0;
    __syncthreads();
    const uint32_t prefix = s.prefix[0];
    if (pass == 0 || s.rem[0] > 0) {
#pragma unroll
      for (int i = 0; i < kPer; ++i)
        if (key[i] && (key[i] & mask) == prefix)
          atomicAdd(hs + ((key[i] >> shift) & 255), 1);
    }
    __syncthreads();
    if (warp == 0) pick_digit(s, 0, shift, k_max);
    __syncthreads();
    mask |= 255u << shift;
  }
  if (s.k[0] == 0) return;
  const uint32_t prefix = s.prefix[0];
  o[0] = o[1] = 0;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    o[0] += key[i] > prefix;
    o[1] += key[i] == prefix;
  }
  block_scan<2, kWarps>(o, s.sh, tot);
  const int rem = s.rem[0], n_gt = tot[0];
  int at_gt = o[0], at_eq = o[1];
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    if (key[i] > prefix) {
      out(t * kPer + i, at_gt++);
    } else if (key[i] == prefix) {
      if (at_eq < rem) out(t * kPer + i, n_gt + at_eq);
      ++at_eq;
    }
  }
}

}  // namespace topk
