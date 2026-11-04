# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTe DSL top-k per row, one CTA (512 threads) per row, values held per
thread (up to NPT, sized for max_len; the loops stop at the row's own block
count, so the cost follows the row length, not max_len):

1. block min/max of the finite values;
2. 4096-bin *linear* histogram over [min, max] (bin 0 = -inf), so atomics
   spread out instead of piling on a few exponent bins;
3. suffix scan -> boundary bin b*: everything above is selected directly;
4. the boundary bin's elements (few: the threshold sits in the sparse upper
   tail) are ranked exactly in smem (ties -> lower index first). A boundary
   bin of more than CAND blocks is first narrowed by radix passes over the
   unique key (value bits, then the inverted index), 12-bit digits from the
   highest bit the remaining blocks differ in, until at most CAND remain.

mode "topk": out = indices of the K largest values of logits[t, :seq[t]].
mode "blocks": candidate write over block maxima of 8 (newest block pinned to
+inf), plus a bitmap of the selected blocks.

Stamping (``stamp``, diagnostic, ``hopper/stamps.py``): thread 0 of each CTA
(record slot = row) records %globaltimer at entry (t0), after the grid wait
(t1), after the first pass and the min/max (t2), with the boundary bin chosen
(t3), after the classify (t4), after the refinement (t5; equal to t4 without
one) and at exit (t6); t2..t5 stay 0 on rows of at most K blocks.
"""

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, const_expr

from .indexer_ptx import f32_bits, ld_f32, ld_nc_b32, red_or_b32, st_global_b32
from .stamps_ptx import begin, globaltimer, record

NT = 512
NB = 4096
CB = 8
CAND = 1024


class IdxSelect2:
    def __init__(
        self,
        K: int = 512,
        max_len: int = 16384,
        row_loops: bool = True,
        stamp: bool = False,
    ):
        self.K = K
        self.row_loops = row_loops
        self.stamp = stamp
        n = (max_len + CB - 1) // CB
        # so[] holds 2048; the classify count packs (above << 20) | boundary
        assert n < 1 << 20 and K <= 2048, (max_len, K)
        self.NPT = max(1, (n + NT - 1) // NT)

    @cute.jit
    def __call__(
        self,
        logits: Int64,
        lst: Int32,
        seq: Int64,
        out: Int64,
        ost: Int32,
        cbits: Int64,
        cbst: Int32,
        T: Int32,
        stamps: Int64,
        max_ctas: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Smem:
            hist: cute.struct.MemRange[Int32, NB]
            pre: cute.struct.MemRange[Int32, NT]
            red: cute.struct.MemRange[Float32, 64]
            wsum: cute.struct.MemRange[Int32, 16]
            ctl: cute.struct.MemRange[Int32, 16]
            kst: cute.struct.MemRange[Uint32, 8]
            cv: cute.struct.MemRange[Float32, CAND]
            ci: cute.struct.MemRange[Int32, CAND]
            so: cute.struct.MemRange[Int32, 2048]

        self.kernel(
            logits, lst, seq, out, ost, cbits, cbst, stamps, max_ctas, Smem
        ).launch(grid=[T, 1, 1], block=[NT, 1, 1], stream=stream, use_pdl=True)

    @cute.jit
    def _val(self, logits: Int64, row: Int64, i: Int32, Lp: Int32) -> Float32:
        v = Float32(-math.inf)
        nan = False
        for e in cutlass.range_constexpr(CB):
            p = i * CB + e
            if p < Lp:
                x = ld_f32(logits + (row + Int64(p)) * 4)
                if x != x:
                    nan = True
                v = cutlass.max(v, x)
        if nan or i == (Lp - 1) // CB:
            v = Float32(math.inf)
        return v

    @cute.jit
    def _setbit(self, cbits: Int64, t: Int32, cbst: Int32, i: Int32):
        red_or_b32(
            cbits + (Int64(t) * cbst + Int64(i // 32)) * 4,
            Uint32(1) << Uint32(i % 32),
        )

    @cute.jit
    def _bin(self, v: Float32, lo: Float32, sc: Float32) -> Int32:
        b = Int32(0)
        if v == Float32(math.inf):
            b = Int32(NB - 1)
        elif v > Float32(-math.inf):
            x = (v - lo) * sc
            b = 1 + Int32(cutlass.min(cutlass.max(x, Float32(0.0)), Float32(NB - 3)))
        return b

    @cute.jit
    def _bmax(
        self, x: Float32, red, tid, lane, warp, slot: cutlass.Constexpr
    ) -> Float32:
        for o in cutlass.range_constexpr(5):
            x = cutlass.max(x, cute.arch.shuffle_sync_bfly(x, offset=1 << o))
        if lane == 0:
            red[slot * 16 + warp] = x
        cute.arch.sync_threads()
        y = red[slot * 16]
        for w in cutlass.range_constexpr(1, NT // 32):
            y = cutlass.max(y, red[slot * 16 + w])
        return y

    @cute.jit
    def _sortable(self, v: Float32) -> Uint32:
        """Order-preserving fp32 -> u32."""
        b = f32_bits(v)
        r = b | Uint32(0x80000000)
        if (b >> Uint32(31)) == Uint32(1):
            r = b ^ Uint32(0xFFFFFFFF)
        return r

    @cute.jit
    def _match(self, x: Uint32, s: Int32, p: Uint32) -> cutlass.Boolean:
        ok = cutlass.Boolean(True)
        if s < 32:
            ok = (x >> Uint32(s)) == p
        return ok

    @cute.jit
    def _active(
        self,
        v: Float32,
        i: Int32,
        L: Int32,
        lo: Float32,
        sc: Float32,
        bstar: Int32,
        ph: Int32,
        hp: Uint32,
        pl: Int32,
        lp: Uint32,
    ) -> cutlass.Boolean:
        """Whether block i is still a boundary candidate: in bin b* and on
        the current key prefix of both key words."""
        act = cutlass.Boolean(False)
        if i < L:  # noqa: SIM102 (CuTe DSL: dynamic conditions do not chain)
            if self._bin(v, lo, sc) == bstar:  # noqa: SIM102
                if self._match(self._sortable(v), ph, hp):
                    act = self._match(Uint32(i) ^ Uint32(0xFFFFFFFF), pl, lp)
        return act

    @cute.jit
    def _xscan(self, c: Int32, wsum, lane, warp) -> Int32:
        """Exclusive block prefix sum of c."""
        inc = c
        for o in cutlass.range_constexpr(5):
            y = cute.arch.shuffle_sync_up(inc, offset=1 << o, mask_and_clamp=0)
            if lane >= (1 << o):
                inc += y
        if lane == 31:
            wsum[warp] = inc
        cute.arch.sync_threads()
        wo = Int32(0)
        for w in cutlass.range_constexpr(NT // 32):
            if w < warp:
                wo += wsum[w]
        cute.arch.sync_threads()
        return wo + inc - c

    @cute.jit
    def _cut(self, hist, pre, wsum, ctl, target: Int32, tid, lane, warp):
        """The bin where the descending count reaches target: ctl[8] = bin,
        ctl[9] = count strictly above it."""
        s = Int32(0)
        for e in cutlass.range_constexpr(NB // NT):
            s += hist[tid * (NB // NT) + e]
        pre[NT - 1 - tid] = s
        cute.arch.sync_threads()
        x = pre[tid]
        excl = self._xscan(x, wsum, lane, warp)
        pre[tid] = excl
        cute.arch.sync_threads()
        above = pre[NT - 1 - tid]
        if above < target and above + s >= target:
            acc = above
            for e in cutlass.range_constexpr(NB // NT):
                bi = tid * (NB // NT) + (NB // NT - 1 - e)
                hv = hist[bi]
                if acc < target and acc + hv >= target:
                    ctl[8] = bi
                    ctl[9] = acc
                acc += hv
        cute.arch.sync_threads()

    @cute.jit
    def _refine(
        self,
        vals,
        L,
        lo,
        sc,
        bstar,
        ctl,
        kst,
        hist,
        pre,
        wsum,
        cv,
        ci,
        so,
        tid,
        lane,
        warp,
    ):
        """Narrow a boundary bin of more than CAND blocks. Key words: value
        (phase 0) then inverted index (phase 1); state in ctl[4..7], kst[0..1].
        Ends with the at most CAND remaining blocks in cv/ci and ctl[3]."""
        K = self.K
        nk = Int32(self.NPT)
        if const_expr(self.row_loops):
            nk = (L + NT - 1) // NT
        for _ in cutlass.range(12, unroll=1):
            cute.arch.sync_threads()
            if ctl[6] > CAND:
                ph, pl, phase = ctl[4], ctl[5], ctl[7]
                hp, lp = kst[0], kst[1]
                if tid == 0:
                    kst[2] = Uint32(0xFFFFFFFF)
                    kst[3] = Uint32(0)
                cute.arch.sync_threads()
                la = Uint32(0xFFFFFFFF)
                lr = Uint32(0)
                for k in cutlass.range(nk, unroll=4):
                    i = k * NT + tid
                    if self._active(vals[k], i, L, lo, sc, bstar, ph, hp, pl, lp):
                        x = self._sortable(vals[k])
                        if phase == 1:
                            x = Uint32(i) ^ Uint32(0xFFFFFFFF)
                        la = la & x
                        lr = lr | x
                cute.arch.atomic_and(kst.iterator + 2, la, scope="cta")
                cute.arch.atomic_or(kst.iterator + 3, lr, scope="cta")
                cute.arch.sync_threads()
                a = kst[2]
                diff = a ^ kst[3]
                if diff == Uint32(0):
                    # every remaining block has the same value: rank by index
                    cute.arch.sync_threads()
                    if tid == 0:
                        ctl[7] = 1
                        ctl[4] = 0
                        kst[0] = a
                else:
                    top = 31 - Int32(cute.arch.clz(diff))
                    sh = cutlass.max(top - 11, Int32(0))
                    for e in cutlass.range_constexpr(NB // NT):
                        hist[e * NT + tid] = 0
                    cute.arch.sync_threads()
                    for k in cutlass.range(nk, unroll=4):
                        i = k * NT + tid
                        if self._active(vals[k], i, L, lo, sc, bstar, ph, hp, pl, lp):
                            x = self._sortable(vals[k])
                            if phase == 1:
                                x = Uint32(i) ^ Uint32(0xFFFFFFFF)
                            dg = Int32((x >> Uint32(sh)) & Uint32(0xFFF))
                            cute.arch.atomic_add(
                                hist.iterator + dg, Int32(1), scope="cta"
                            )
                    cute.arch.sync_threads()
                    self._cut(hist, pre, wsum, ctl, ctl[1], tid, lane, warp)
                    d = ctl[8]
                    taken = ctl[9]
                    c = Int32(0)
                    for k in cutlass.range(nk, unroll=4):
                        i = k * NT + tid
                        if self._active(vals[k], i, L, lo, sc, bstar, ph, hp, pl, lp):
                            x = self._sortable(vals[k])
                            if phase == 1:
                                x = Uint32(i) ^ Uint32(0xFFFFFFFF)
                            if Int32((x >> Uint32(sh)) & Uint32(0xFFF)) > d:
                                c += 1
                    off = self._xscan(c, wsum, lane, warp) + K - ctl[1]
                    for k in cutlass.range(nk, unroll=4):
                        i = k * NT + tid
                        if self._active(vals[k], i, L, lo, sc, bstar, ph, hp, pl, lp):
                            x = self._sortable(vals[k])
                            if phase == 1:
                                x = Uint32(i) ^ Uint32(0xFFFFFFFF)
                            if Int32((x >> Uint32(sh)) & Uint32(0xFFF)) > d:
                                so[off] = i
                                off += 1
                    cute.arch.sync_threads()
                    if tid == 0:
                        ctl[1] = ctl[1] - taken
                        ctl[6] = hist[d]
                        np_ = ((a >> Uint32(sh)) & Uint32(0xFFFFF000)) | Uint32(d)
                        if phase == 0:
                            ctl[4] = sh
                            kst[0] = np_
                        else:
                            ctl[5] = sh
                            kst[1] = np_
        cute.arch.sync_threads()
        ph, pl = ctl[4], ctl[5]
        hp, lp = kst[0], kst[1]
        c = Int32(0)
        for k in cutlass.range(nk, unroll=4):
            if self._active(vals[k], k * NT + tid, L, lo, sc, bstar, ph, hp, pl, lp):
                c += 1
        pe = self._xscan(c, wsum, lane, warp)
        for k in cutlass.range(nk, unroll=4):
            i = k * NT + tid
            if self._active(vals[k], i, L, lo, sc, bstar, ph, hp, pl, lp):
                cv[pe] = vals[k]
                ci[pe] = i
                pe += 1
        if tid == NT - 1:
            ctl[3] = pe

    @cute.kernel
    def kernel(
        self,
        logits: Int64,
        lst: Int32,
        seq: Int64,
        out: Int64,
        ost: Int32,
        cbits: Int64,
        cbst: Int32,
        stamps: Int64,
        max_ctas: Int32,
        Smem: cutlass.Constexpr,
    ):
        K, NPT = self.K, self.NPT
        tid, _, _ = cute.arch.thread_idx()
        t, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = tid // 32
        ts = cute.make_rmem_tensor(8, Int64)
        if const_expr(self.stamp):
            for i in cutlass.range_constexpr(8):
                ts[i] = Int64(0)
            if tid == 0:
                ts[1] = globaltimer()
                ts[0] = begin(stamps, t)
        cute.arch.griddepcontrol_launch_dependents()
        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(Smem)
        hist = st.hist.get_tensor(cute.make_layout(NB))
        pre = st.pre.get_tensor(cute.make_layout(NT))
        red = st.red.get_tensor(cute.make_layout(64))
        wsum = st.wsum.get_tensor(cute.make_layout(16))
        ctl = st.ctl.get_tensor(cute.make_layout(16))
        kst = st.kst.get_tensor(cute.make_layout(8))
        cv = st.cv.get_tensor(cute.make_layout(CAND))
        ci = st.ci.get_tensor(cute.make_layout(CAND))
        so = st.so.get_tensor(cute.make_layout(2048))
        for i in cutlass.range_constexpr(NB // NT):
            hist[i * NT + tid] = 0
        for i in cutlass.range_constexpr(2048 // NT):
            so[i * NT + tid] = -1
        cute.arch.griddepcontrol_wait()
        if const_expr(self.stamp):  # noqa: SIM102
            if tid == 0:
                ts[2] = globaltimer()
        Lp = ld_nc_b32(seq + Int64(t) * 4)
        L = (Lp + CB - 1) // CB
        nk = Int32(NPT)
        if const_expr(self.row_loops):
            nk = (L + NT - 1) // NT
        for i in cutlass.range(tid, cbst, NT, unroll=1):
            st_global_b32(cbits + (Int64(t) * cbst + Int64(i)) * 4, Uint32(0))
        row = Int64(t) * Int64(lst)
        orow = out + Int64(t) * Int64(ost) * 4
        if L <= K:
            cute.arch.sync_threads()
            for i in cutlass.range(tid, K, NT, unroll=1):
                v = Int32(-1)
                if i < L:
                    v = i
                    self._setbit(cbits, t, cbst, i)
                st_global_b32(orow + Int64(i) * 4, Uint32(v))
        else:
            vals = cute.make_rmem_tensor(NPT, Float32)
            hi = Float32(-math.inf)
            nlo = Float32(-math.inf)  # max of -v over finite values (= -min)
            for k in cutlass.range(nk, unroll=4):
                i = k * NT + tid
                v = Float32(-math.inf)
                if i < L:
                    v = self._val(logits, row, i, Lp)
                vals[k] = v
                if v > Float32(-math.inf) and v < Float32(math.inf):
                    hi = cutlass.max(hi, v)
                    nlo = cutlass.max(nlo, -v)
            hi = self._bmax(hi, red, tid, lane, warp, 0)
            lo = -self._bmax(nlo, red, tid, lane, warp, 1)
            if const_expr(self.stamp):  # noqa: SIM102
                if tid == 0:
                    ts[3] = globaltimer()
            sc = Float32(0.0)
            if hi > lo:
                sc = Float32(NB - 3) / (hi - lo)
            for k in cutlass.range(nk, unroll=4):
                if k * NT + tid < L:
                    cute.arch.atomic_add(
                        hist.iterator + self._bin(vals[k], lo, sc),
                        Int32(1),
                        scope="cta",
                    )
            if tid == 0:
                ctl[2] = 0
                ctl[3] = 0
            cute.arch.sync_threads()
            # suffix scan over bins (descending); thread owns 8 bins
            s = Int32(0)
            for e in cutlass.range_constexpr(NB // NT):
                s += hist[tid * (NB // NT) + e]
            pre[NT - 1 - tid] = s
            cute.arch.sync_threads()
            x = pre[tid]
            inc = x
            for o in cutlass.range_constexpr(5):
                y = cute.arch.shuffle_sync_up(inc, offset=1 << o, mask_and_clamp=0)
                if lane >= (1 << o):
                    inc += y
            if lane == 31:
                wsum[warp] = inc
            cute.arch.sync_threads()
            woff = Int32(0)
            for w in cutlass.range_constexpr(NT // 32):
                if w < warp:
                    woff += wsum[w]
            excl = woff + inc - x
            cute.arch.sync_threads()
            pre[tid] = excl
            cute.arch.sync_threads()
            above = pre[NT - 1 - tid]
            if above < K and above + s >= K:
                acc = above
                for e in cutlass.range_constexpr(NB // NT):
                    bi = tid * (NB // NT) + (NB // NT - 1 - e)
                    hv = hist[bi]
                    if acc < K and acc + hv >= K:
                        ctl[0] = bi
                        ctl[1] = K - acc
                    acc += hv
            cute.arch.sync_threads()
            bstar = ctl[0]
            need = ctl[1]
            ngt = K - need
            if const_expr(self.stamp):  # noqa: SIM102
                if tid == 0:
                    ts[4] = globaltimer()
            # classify: count per thread, one block scan, then write at offsets
            cnt = Int32(0)  # (gt << 20) | eq
            for k in cutlass.range(nk, unroll=4):
                if k * NT + tid < L:
                    b = self._bin(vals[k], lo, sc)
                    if b > bstar:
                        cnt += Int32(1 << 20)
                    elif b == bstar:
                        cnt += 1
            inc2 = cnt
            for o in cutlass.range_constexpr(5):
                y = cute.arch.shuffle_sync_up(inc2, offset=1 << o, mask_and_clamp=0)
                if lane >= (1 << o):
                    inc2 += y
            if lane == 31:
                wsum[warp] = inc2
            cute.arch.sync_threads()
            wo = Int32(0)
            for w in cutlass.range_constexpr(NT // 32):
                if w < warp:
                    wo += wsum[w]
            ex = wo + inc2 - cnt
            pg = ex >> 20
            pe = ex & 0xFFFFF
            for k in cutlass.range(nk, unroll=4):
                i = k * NT + tid
                if i < L:
                    b = self._bin(vals[k], lo, sc)
                    if b > bstar:
                        so[pg] = i
                        pg += 1
                    elif b == bstar:
                        if pe < CAND:
                            cv[pe] = vals[k]
                            ci[pe] = i
                        pe += 1
            if tid == NT - 1:
                ctl[3] = pe
            cute.arch.sync_threads()
            if const_expr(self.stamp):  # noqa: SIM102
                if tid == 0:
                    ts[5] = globaltimer()
            if ctl[3] > CAND:
                if tid == 0:
                    ctl[4] = 32
                    ctl[5] = 32
                    ctl[6] = ctl[3]
                    ctl[7] = 0
                    kst[0] = Uint32(0)
                    kst[1] = Uint32(0)
                self._refine(
                    vals,
                    L,
                    lo,
                    sc,
                    bstar,
                    ctl,
                    kst,
                    hist,
                    pre,
                    wsum,
                    cv,
                    ci,
                    so,
                    tid,
                    lane,
                    warp,
                )
                cute.arch.sync_threads()
                need = ctl[1]
                ngt = K - need
            if const_expr(self.stamp):  # noqa: SIM102
                if tid == 0:
                    ts[6] = globaltimer()
            nc = cutlass.min(ctl[3], CAND)
            # exact rank inside the boundary bin (value desc, then index asc)
            for c in cutlass.range(tid, nc, NT, unroll=1):
                v = cv[c]
                ii = ci[c]
                rank = Int32(0)
                for d in cutlass.range(nc, unroll=4):
                    vd = cv[d]
                    if vd > v or (vd == v and ci[d] < ii):
                        rank += 1
                if rank < need:
                    so[ngt + rank] = ii
            cute.arch.sync_threads()
            for i in cutlass.range(tid, K, NT, unroll=1):
                oi = so[i]
                if oi >= L:
                    oi = Int32(-1)
                st_global_b32(orow + Int64(i) * 4, Uint32(oi))
                if oi >= 0:
                    self._setbit(cbits, t, cbst, oi)
        if const_expr(self.stamp):  # noqa: SIM102
            if tid == 0:
                ts[7] = globaltimer()
                record(stamps, max_ctas, t, ts)
