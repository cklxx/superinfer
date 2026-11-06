# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How much the mHC side-stream kernels inflate the attention chain (1 x H200).

Run 56's nsys shows the next boundary's mHC coefficients (``tf32_hc_prenorm_gemm``
+ the TileLang stats epilogue, ``mhc_pre_delayed_overlap``) on the mHC side
stream beside most attention layers. This replays the attention sublayer of a
Hopper executor verify step (TP4 rank-0 shapes, 6 rows, one request at
``--ctx``) from one CUDA graph, on the executor's own kernels and the fold
schedule of ``hopper/steps.py``:

  forward: fused_wqa_wkv -> wq_b (query norm + RoPE folded) -> [join KV] ->
           CuPrep3 (first layer of an index source) -> SmallDecode ->
           CombineInvRope -> wo_a -> wo_b
  KV side stream: QkvNorm (KV norm, RoPE, FP8 insert), forked after wqa_wkv
  mHC side stream: the next boundary's coefficients, forked at layer start and
                   joined after wo_b (``Boundaries.join``); arm ``late`` forks
                   them after wq_b (``SUPERINFER_MHC_LATE_FORK``)

Arms, on identical inputs (the chain's outputs are compared bitwise):
  off  no mHC side kernels
  ovl  side kernels on the mHC side stream, as served
  late the same, forked after wq_b instead of at layer start
  ser  the same side kernels on the forward stream, before the layer
  occ  instead of them, 22 CTAs that only spin for --occ-us (no smem: chain
       CTAs can share their SMs)
  occx 16 CTAs that spin for --occx-us holding the SM's whole opt-in smem, as
       tf32_hc_prenorm_gemm does (exclusive SMs)
  fork the side-stream fork and join around an empty kernel (graph structure)
  hc   the side GEMM (tf32_hc_prenorm_gemm) alone, without its epilogue
  gemv ovl with the side GEMM as the FP32 Triton GEMV (SUPERINFER_MHC_SIDE_GEMV)
  bw   instead of them, 22 CTAs that stream the side GEMM's 2 MB fp32 weight
       (memory traffic alone); both forked at layer start like ovl

Per arm: one graph of the whole step, replayed ``--reps`` times per timing,
arms alternated ``--runs`` times (the first round dropped), median per step.
  inflation = ovl - off (the side work runs beside the chain; any excess is
              the chain slowed by it, plus the join if the side work is longer)
  overlap gain = ser - ovl
  late gain = ovl - late (what the late fork saves)
  occ / bw inflation = occ - off / bw - off: which property of the side pair
  inflates the chain (SM occupancy or memory traffic)
Output lines (one per arm, then the verdict):
  CONTENTION arm <a> step_us <median> layer_us <median / layers> runs [...]
  CONTENTION inflation_us_per_layer <x> overlap_gain_us_per_layer <y>
             side_alone_us_per_layer <ser - off> late_gain_us_per_layer <z>
             occ_inflation_us_per_layer <o> bw_inflation_us_per_layer <w>
             bitwise <b> PASS|FAIL
``--arms a,b,..`` runs only those arms (off first); every arm prints
  CONTENTION vs_off <arm> <(arm - off) / layer> us/layer
``--side-splits N`` adds arms ovlN / lateN: the side GEMM on N K splits (CTAs,
``SUPERINFER_MHC_SIDE_SPLITS``), forked at layer start / after wq_b; prints
  CONTENTION side_splits N gain_ovl_us_per_layer <ovl - ovlN>
             gain_late_us_per_layer <ovl - lateN>
PASS = the chain replays bitwise reproducibly and equal across arms.

``--arm A`` runs only arm A's graph ``--reps`` x ``--runs`` times (under nsys).
``--compile-only`` compiles every CuTe kernel for sm_90a (any GPU, no launch).
``--stub`` swaps the kernels for torch ops: a plumbing check off SM90 only.
Synthetic weights and caches: kernel times do not depend on the values, but
the compressed union does: each row keeps ``--share`` of a common top-k (rows of
one request read mostly the same compressed entries).

Not covered: the MoE sublayer (its own mHC side pair overlaps LowBatchMoE) and
the Lamport all-reduce; the layer mix is ``--layout``, not the model's.
"""

import argparse
import json
import os
import statistics
import sys
from types import SimpleNamespace

ROWS_DEFAULT = 6
HEADS, LOCAL_HEADS, HEAD_DIM, WINDOW, TOP_K, PAGE = 64, 16, 512, 128, 512, 64
HIDDEN, HC, Q_LORA, KV, O_GROUPS, O_RANK = 5120, 4, 1280, 512, 2, 1024
ARMS = ("off", "ovl", "late", "ser", "occ", "bw", "occx", "fork", "hc", "gemv")
SYNTH_CTAS = 22
DENSE = {"wqa_wkv": (1792, 5120), "wq_b": (8192, 1280), "wo_b": (5120, 2048)}


try:
    import triton
    import triton.language as tl
except ImportError:  # only the occ / bw arms need it
    triton = None

if triton is not None:

    @triton.jit
    def _now(dummy):
        return tl.inline_asm_elementwise(
            "mov.u64 $0, %globaltimer;",
            "=l,r",
            [dummy],
            dtype=tl.int64,
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _spin_kernel(out_ptr, ns):
        pid = tl.program_id(0)
        t0 = _now(pid)
        t = t0
        while t - t0 < ns:
            t = _now(pid)
        tl.store(out_ptr + pid, t - t0)

    @triton.jit
    def _stream_kernel(src_ptr, out_ptr, per_prog, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for off in range(0, per_prog, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            acc += tl.load(src_ptr + pid * per_prog + idx, mask=idx < per_prog)
        tl.store(out_ptr + pid, tl.sum(acc))


_RAW_SRC = r"""
extern "C" __global__ void nop() {}
extern "C" __global__ void spin_smem(unsigned long long ns, unsigned long long* out) {
  extern __shared__ char s[];
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
  if (threadIdx.x == 0) { s[0] = 1; out[blockIdx.x] = t - t0 + s[0]; }
}
"""


def _ok(r):
    err, *rest = r
    assert int(err) == 0, err
    return rest[0] if len(rest) == 1 else rest


class RawKernels:
    """NVRTC ``nop`` and ``spin_smem`` (whole opt-in smem, max carveout)."""

    def __init__(self) -> None:
        import torch
        from cuda.bindings import driver, nvrtc

        self.driver = driver
        torch.zeros(1, device="cuda")  # the primary context, current
        dev = _ok(driver.cuCtxGetDevice())
        a = driver.CUdevice_attribute

        def attr(key):
            return _ok(driver.cuDeviceGetAttribute(key, dev))

        major = attr(a.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        minor = attr(a.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        arch = f"--gpu-architecture=sm_{major}{minor}".encode()
        prog = _ok(nvrtc.nvrtcCreateProgram(_RAW_SRC.encode(), b"side.cu", 0, [], []))
        if int(nvrtc.nvrtcCompileProgram(prog, 1, [arch])[0]) != 0:
            log = b" " * _ok(nvrtc.nvrtcGetProgramLogSize(prog))
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.decode())
        cubin = b" " * _ok(nvrtc.nvrtcGetCUBINSize(prog))
        assert int(nvrtc.nvrtcGetCUBIN(prog, cubin)[0]) == 0
        module = _ok(driver.cuModuleLoadData(cubin))
        self.nop = _ok(driver.cuModuleGetFunction(module, b"nop"))
        self.spin = _ok(driver.cuModuleGetFunction(module, b"spin_smem"))
        # The per-block opt-in maximum (227 KB on H200).
        self.smem = attr(
            getattr(
                a, "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_" + "OPT" + "IN"
            )
        )
        attr = driver.CUfunction_attribute
        for key, value in (
            (attr.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, self.smem),
            (attr.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100),
        ):
            assert int(driver.cuFuncSetAttribute(self.spin, key, value)[0]) == 0

    def launch_nop(self) -> None:
        import torch

        stream = torch.cuda.current_stream().cuda_stream
        r = self.driver.cuLaunchKernel(self.nop, 1, 1, 1, 32, 1, 1, 0, stream, 0, 0)
        assert int(r[0]) == 0, r

    def launch_spin(self, ctas: int, ns: int, out) -> None:
        import ctypes

        import torch

        stream = torch.cuda.current_stream().cuda_stream
        a_ns, a_out = ctypes.c_ulonglong(ns), ctypes.c_void_p(out.data_ptr())
        args = (ctypes.c_void_p * 2)(ctypes.addressof(a_ns), ctypes.addressof(a_out))
        r = self.driver.cuLaunchKernel(
            self.spin, ctas, 1, 1, 128, 1, 1, self.smem, stream,
            ctypes.addressof(args), 0,
        )  # fmt: skip
        assert int(r[0]) == 0, r


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ctx", type=int, default=136_000)
    ap.add_argument("--rows", type=int, default=ROWS_DEFAULT)
    ap.add_argument(
        "--layout",
        default="4x5,128x5",
        help="index sources in order, RATIOxLAYERS each (consecutive layers)",
    )
    ap.add_argument("--share", type=float, default=0.9)
    ap.add_argument("--runs", type=int, default=6)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--arm")
    ap.add_argument("--occ-us", type=float, default=14.0)
    ap.add_argument("--side-splits", type=int, default=0)
    ap.add_argument("--occx-us", type=float, default=12.0)
    ap.add_argument("--arms", help="comma-separated arms (default: all)")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument(
        "--stub", action="store_true", help="torch stand-ins for the SM90 kernels"
    )
    ap.add_argument("--json")
    return ap.parse_args()


def layout(spec: str) -> list[tuple[int, int]]:
    """(compress ratio, index source layer) per layer."""
    out: list[tuple[int, int]] = []
    for part in spec.split(","):
        ratio, n = (int(v) for v in part.split("x"))
        out += [(ratio, len(out))] * n
    return out


class Bench:
    def __init__(self, a: argparse.Namespace) -> None:
        import torch

        from vllm.models.deepseek_v41.nvidia.flashmla import (
            DeepseekV4FlashMLAAttention,
        )
        from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper import (
            dense,
            sparse_mla,
        )

        self.torch, self.a = torch, a
        dev = self.dev = torch.device("cuda")
        g = self.g = torch.Generator(device=dev).manual_seed(0)
        rows, ctx = a.rows, a.ctx
        self.layers_spec = layout(a.layout)
        self.positions = torch.arange(ctx - rows, ctx, device=dev)
        self.cos_sin = self._rope(ctx + 8)
        swa_lens = (self.positions + 1).clamp(max=WINDOW).to(torch.int32)
        self.by_layer: dict = {}
        self.groups = []
        for _ in range(2):
            cache = self._v4_cache(16)
            slots = torch.stack(
                [torch.randperm(16 * PAGE, generator=g, device=dev)[:WINDOW]] * rows
            ).to(torch.int32)
            slots[torch.arange(WINDOW, device=dev) >= swa_lens[:, None]] = -1
            self.groups.append(
                SimpleNamespace(
                    num_decodes=1,
                    num_prefills=0,
                    num_decode_tokens=rows,
                    max_decode_query_len=rows,
                    is_valid_token=torch.ones(rows, dtype=torch.bool, device=dev),
                    token_to_req_indices=torch.zeros(
                        rows, dtype=torch.int32, device=dev
                    ),
                    decode_swa_indices=slots.unsqueeze(1),
                    decode_swa_lens=swa_lens,
                    kv_cache=cache,
                    slot_mapping=slots[0, WINDOW - rows :].long(),
                    block_size=PAGE,
                )
            )
        self.topk = torch.zeros(rows, TOP_K, dtype=torch.int32, device=dev)
        self.sources: dict[int, torch.Tensor] = {}
        compressed: dict[int, tuple] = {}
        self.layers = []
        for i, (ratio, source) in enumerate(self.layers_spec):
            if source == i:
                valid = ctx // ratio
                pages = -(-valid // PAGE) + 1
                cache = self._v4_cache(pages)
                md = SimpleNamespace(
                    block_size=PAGE * ratio,
                    block_table=torch.randperm(pages, generator=g, device=dev)
                    .view(1, pages)
                    .to(torch.int32),
                )
                compressed[i] = (cache, md)
                self.by_layer[f"layers.{i}"] = md
                self.sources[i] = self._topk(valid, a.share)
            group = self.groups[i % 2]
            layer = object.__new__(DeepseekV4FlashMLAAttention)
            layer.compress_ratio = ratio
            layer.n_local_heads, layer.padded_heads = LOCAL_HEADS, HEADS
            layer.n_local_groups = O_GROUPS
            layer.index_source_layer_id = source
            layer.compressed_cache_prefix = f"layers.{source}"
            layer.topk_indices_buffer = self.topk
            layer.scale = HEAD_DIM**-0.5
            layer.attn_sink = torch.randn(HEADS, generator=g, device=dev)
            layer.eps = 1e-6
            layer.q_norm = SimpleNamespace(weight=self._weight(Q_LORA))
            layer.kv_norm = SimpleNamespace(weight=self._weight(KV))
            layer.rotary_emb = SimpleNamespace(cos_sin_cache=self.cos_sin)
            prefix = f"layers.{i}.swa_cache"
            layer.swa_cache_layer = SimpleNamespace(
                prefix=prefix, kv_cache=group.kv_cache
            )
            cache = compressed[source][0]
            layer._compressed_kv_cache = lambda cache=cache: cache
            self.by_layer[prefix] = group
            self.layers.append(layer)
        self.decode = sparse_mla.FlashMlaDecode(sparse_mla.FlashMlaTables(self.layers))
        assert (
            self.decode.tables.small is not None and self.decode.tables.small.supported
        )
        self.dense = {s: self._dense(dense, s, *nk) for s, nk in DENSE.items()}
        w, s = self._mxfp8(O_GROUPS * O_RANK, LOCAL_HEADS // O_GROUPS * HEAD_DIM)
        bf16 = (
            w.float().unflatten(-1, (-1, 32)) * torch.exp2(s.float() - 127)[..., None]
        )
        self.dense["wo_a"] = dense.fp8_wo_a(
            SimpleNamespace(weight=bf16.flatten(-2).bfloat16()), O_GROUPS
        )
        assert self.dense["wo_a"] is not None
        self.x = torch.randn(rows, HIDDEN, generator=g, device=dev).bfloat16()
        self.kv_stream = torch.cuda.Stream()
        self.kv_events = [torch.cuda.Event() for _ in range(2)]
        self.mhc_stream = torch.cuda.Stream()
        self.mhc = self._mhc_inputs()
        self.synth_out = torch.zeros(SYNTH_CTAS, device=dev)
        self.synth_ns = torch.zeros(SYNTH_CTAS, dtype=torch.int64, device=dev)
        self.raw: RawKernels | None = None
        self.hc_mix = torch.empty(16, a.rows, HC * (HC + 2), device=dev)
        self.hc_sqr = torch.empty(16, a.rows, device=dev)
        self.outputs: list = []

    # ------------------------------------------------------------- inputs
    def _rope(self, n: int):
        t = self.torch
        ang = t.rand(n, 32, generator=self.g, device=self.dev) * 6.28
        return t.cat([ang.cos(), ang.sin()], -1).contiguous()

    def _weight(self, n: int):
        t = self.torch
        return (1 + 0.1 * t.randn(n, generator=self.g, device=self.dev)).bfloat16()

    def _v4_cache(self, blocks: int):
        t, g, dev = self.torch, self.g, self.dev
        nope = t.randn(blocks, PAGE, 448, generator=g, device=dev).clamp(-6, 6)
        rope = t.randn(blocks, PAGE, 64, generator=g, device=dev).bfloat16()
        scales = t.randint(125, 130, (blocks, PAGE, 8), generator=g, device=dev)
        scales[..., 7] = 0
        data = t.cat(
            [nope.to(t.float8_e4m3fn).view(t.uint8), rope.view(t.uint8)], dim=-1
        )
        block = t.cat([data.flatten(1), scales.to(t.uint8).flatten(1)], dim=-1)
        return block.view(blocks, PAGE, 584)

    def _topk(self, valid: int, share: float):
        """Each row: ``share`` of a common top-k plus its own distinct picks."""
        t, g, dev, rows = self.torch, self.g, self.dev, self.a.rows
        count = min(TOP_K, valid)
        keep = int(count * share)
        perm = t.randperm(valid, generator=g, device=dev)
        common, rest = perm[:keep], perm[keep:]
        out = t.full((rows, TOP_K), -1, dtype=t.int32, device=dev)
        for r in range(rows):
            own = rest[t.randperm(len(rest), generator=g, device=dev)[: count - keep]]
            out[r, :count] = t.cat([common, own]).to(t.int32)
        return out

    def _mxfp8(self, n: int, k: int):
        t, g, dev = self.torch, self.g, self.dev
        w = t.randn(n, k, generator=g, device=dev).mul(100).clamp(-448, 448)
        s = t.randint(110, 122, (-(-n // 32), k // 32), generator=g, device=dev)
        s = s.to(t.uint8).repeat_interleave(32, 0)[:n].contiguous()
        return w.to(t.float8_e4m3fn), s

    def _dense(self, dense, seam: str, n: int, k: int):
        w, s = self._mxfp8(n, k)
        weight, scale = dense._humming_layout(w, s, n, k)
        linear = dense.DenseFp8Linear(seam, weight, scale, n, k)
        assert linear.serves(self.a.rows), seam
        return linear

    def _mhc_inputs(self) -> dict:
        t, g, dev, rows = self.torch, self.g, self.dev, self.a.rows
        mix = HC * (HC + 2)
        return dict(
            residual=t.randn(rows, HC, HIDDEN, generator=g, device=dev).bfloat16(),
            fn=t.randn(mix, HC * HIDDEN, generator=g, device=dev) * 0.02,
            scale=t.tensor([0.5, 0.25, 1.0], device=dev),
            base=t.randn(mix, generator=g, device=dev),
            weight=self._weight(HIDDEN),
            pre=t.rand(rows, HC, generator=g, device=dev),
            layer_input=t.empty(rows, HIDDEN, dtype=t.bfloat16, device=dev),
        )

    # -------------------------------------------------------------- step
    def _side(self, stream, forks: list | None = None) -> None:
        from vllm.models.deepseek_v41.nvidia.ops.mhc import mhc_pre_delayed_overlap

        m = self.mhc
        mhc_pre_delayed_overlap(
            m["residual"], m["fn"], m["scale"], m["base"], 1e-6, 1e-6, 1e-6, 2.0, 20,
            pre_mix=m["pre"], norm_weight=m["weight"], norm_eps=1e-6,
            stream=stream, layer_input=m["layer_input"], forks=forks,
        )  # fmt: skip

    def _synthetic(self, kind: str) -> None:
        """``occ`` or ``bw`` on the mHC side stream, forked from the forward."""
        import torch

        stream = self.mhc_stream
        stream.wait_stream(torch.cuda.current_stream())
        if kind in ("occx", "fork") and self.raw is None:
            self.raw = RawKernels()
        with torch.cuda.stream(stream):
            if kind == "occx":
                assert self.raw is not None
                self.raw.launch_spin(16, int(self.a.occx_us * 1e3), self.synth_ns)
            elif kind == "fork":
                assert self.raw is not None
                self.raw.launch_nop()
            elif kind == "hc":
                from vllm.utils.deep_gemm import tf32_hc_prenorm_gemm

                m = self.mhc
                x = m["residual"].view(self.a.rows, -1)
                tf32_hc_prenorm_gemm(x, m["fn"], self.hc_mix, self.hc_sqr, 16)
            elif kind == "occ":
                _spin_kernel[(SYNTH_CTAS,)](
                    self.synth_ns, int(self.a.occ_us * 1e3), num_warps=1
                )
            else:
                fn = self.mhc["fn"]
                per = fn.numel() // SYNTH_CTAS
                _stream_kernel[(SYNTH_CTAS,)](
                    fn, self.synth_out, per, BLOCK=1024, num_warps=4
                )

    def step(self, arm: str) -> list:
        """One step's attention sublayers on the current stream."""
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import ForwardContext, override_forward_context
        from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper import (
            attn_chain,
        )

        t = self.torch
        main = t.cuda.current_stream()
        outs = []
        context = ForwardContext(
            {}, self.by_layer, {}, cudagraph_runtime_mode=CUDAGraphMode.FULL
        )
        with override_forward_context(context):
            self.decode.tables.reset()
            for i, layer in enumerate(self.layers):
                forks: list = []
                if arm.rstrip("0123456789") in ("ovl", "late", "gemv"):
                    late = arm.startswith("late")
                    self._side(self.mhc_stream, forks if late else None)
                elif arm == "ser":
                    self._side(main)
                elif arm in ("occ", "bw", "occx", "fork", "hc"):
                    self._synthetic(arm)
                if i in self.sources:
                    self.topk.copy_(self.sources[i])
                qr_kv = self.dense["wqa_wkv"](self.x)
                forked, inserted = self.kv_events
                forked.record()
                with t.cuda.stream(self.kv_stream):
                    forked.wait()
                    md = self.by_layer[layer.swa_cache_layer.prefix]
                    attn_chain.norm_kv_insert(layer, qr_kv, self.positions, md)
                    inserted.record()
                q = self.dense["wq_b"].fold_q(
                    qr_kv, layer.q_norm.weight, layer.eps, self.cos_sin, self.positions
                )
                for fork in forks:
                    fork()
                inserted.wait()
                rotated = self.decode.run_rotated(layer, q, self.positions)
                out = self.dense["wo_b"](self.dense["wo_a"](rotated))
                outs.append(out)
                if arm != "off" and arm != "ser":
                    main.wait_stream(self.mhc_stream)
            main.wait_stream(self.kv_stream)
        return outs

    def compile_only(self) -> None:
        from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper import (
            attn_chain,
        )

        assert self.decode.tables.small is not None
        self.decode.tables.small.warm_up()
        attn_chain.warm_up(1e-6)
        attn_chain.compiled("combine", 40)
        for seam, linear in self.dense.items():
            linear.warm_up(self.a.rows)
        self.dense["wq_b"].warm_up_fold(self.a.rows, 1e-6)

    def graph(self, arm: str):
        from vllm.models.deepseek_v41.nvidia.ops import mhc

        mhc._SIDE_GEMV = arm == "gemv"
        digits = arm.removeprefix("ovl").removeprefix("late")
        mhc._SIDE_SPLITS = int(digits) if digits != arm and digits.isdigit() else 0
        t = self.torch
        s = t.cuda.Stream()
        s.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(s):
            self.step(arm)
        t.cuda.current_stream().wait_stream(s)
        t.accelerator.synchronize()
        g = t.cuda.CUDAGraph()
        with t.cuda.graph(g):
            outs = self.step(arm)
        return g, outs

    def time(self, g, reps: int) -> float:
        t = self.torch
        for _ in range(3):
            g.replay()
        e0, e1 = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps):
            g.replay()
        e1.record()
        e1.synchronize()
        return e0.elapsed_time(e1) * 1e3 / reps


def stub(bench: Bench) -> None:
    """Torch stand-ins with the kernels' shapes and streams."""
    import torch

    from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper import (
        attn_chain,
    )

    g, dev, rows = bench.g, bench.dev, bench.a.rows

    def linear(k, n):
        w = torch.randn(n, k, generator=g, device=dev).bfloat16() * 0.01
        return lambda x: x.reshape(rows, -1)[:, :k] @ w.t()

    for seam, (n, k) in {**DENSE, "wo_a": (O_GROUPS * O_RANK, 4096)}.items():
        bench.dense[seam] = linear(k, n)  # type: ignore[assignment]
    wq_b = linear(Q_LORA, LOCAL_HEADS * HEAD_DIM)
    bench.dense["wq_b"] = SimpleNamespace(  # type: ignore[assignment]
        fold_q=lambda qr_kv, *a: torch.nn.functional.pad(
            wq_b(qr_kv).view(rows, LOCAL_HEADS, HEAD_DIM),
            (0, 0, 0, HEADS - LOCAL_HEADS),
        )
    )

    def run_rotated(layer, q, positions):
        bench.decode.tables.join()
        return q[:, :LOCAL_HEADS].reshape(rows, O_GROUPS, -1) * 2

    bench.decode.run_rotated = run_rotated  # type: ignore[method-assign]
    attn_chain.norm_kv_insert = (
        lambda attn, qr_kv, *a: (  # type: ignore[assignment]
            attn.swa_cache_layer.kv_cache[0, 0, :64].add_(1)
        )
    )
    m = bench.mhc

    def side(stream, forks=None):
        def fork():
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                x = m["residual"].view(rows, -1).float()
                m["pre"].copy_((x @ m["fn"].t())[:, :HC])

        if forks is None:
            fork()
        else:
            forks.append(fork)

    bench._side = side  # type: ignore[method-assign]


def main() -> int:
    a = parse()
    if a.compile_only:
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_90a")
    import torch

    bench = Bench(a)
    if a.stub:
        stub(bench)
    if a.compile_only:
        bench.compile_only()
        print("CONTENTION-COMPILE PASS", flush=True)
        return 0
    arms = [a.arm] if a.arm else a.arms.split(",") if a.arms else list(ARMS)
    if a.side_splits and not a.arm:
        arms += [f"ovl{a.side_splits}", f"late{a.side_splits}"]
    graphs = {arm: bench.graph(arm) for arm in arms}

    def outputs(arm):
        g, outs = graphs[arm]
        g.replay()
        torch.accelerator.synchronize()
        return [o.clone() for o in outs]

    def same(x, y):
        return all(
            torch.equal(p.view(torch.uint8), q.view(torch.uint8)) for p, q in zip(x, y)
        )

    ref = outputs(arms[0])
    # A chain that is not bitwise reproducible by itself cannot gate the arms.
    deterministic = same(ref, outputs(arms[0]))
    equal = deterministic and all(same(ref, outputs(arm)) for arm in arms[1:])
    runs: dict[str, list[float]] = {arm: [] for arm in arms}
    for r in range(a.runs):
        for arm in arms if r % 2 == 0 else arms[::-1]:
            runs[arm].append(bench.time(graphs[arm][0], a.reps))
    n = len(bench.layers)
    med = {arm: statistics.median(v[1:] or v) for arm, v in runs.items()}
    for arm in arms:
        print(
            f"CONTENTION arm {arm} step_us {med[arm]:.2f} "
            f"layer_us {med[arm] / n:.2f} runs {[round(x, 2) for x in runs[arm]]}",
            flush=True,
        )
    result = {
        "args": vars(a),
        "layers": n,
        "median_step_us": med,
        "runs": runs,
        "bitwise": equal,
        "deterministic": deterministic,
        "device": torch.cuda.get_device_name(),
    }
    print(
        f"CONTENTION bitwise {equal} deterministic {deterministic} "
        f"{'PASS' if equal else 'FAIL'}",
        flush=True,
    )
    if "off" in med:
        for arm in arms:
            if arm != "off":
                vs_off = (med[arm] - med["off"]) / n
                print(f"CONTENTION vs_off {arm} {vs_off:+.2f} us/layer", flush=True)
                result[f"vs_off_{arm}"] = vs_off
    if not a.arm and not a.arms:
        infl = (med["ovl"] - med["off"]) / n
        gain = (med["ser"] - med["ovl"]) / n
        alone = (med["ser"] - med["off"]) / n
        late = (med["ovl"] - med["late"]) / n
        occ = (med["occ"] - med["off"]) / n
        bw = (med["bw"] - med["off"]) / n
        print(
            f"CONTENTION inflation_us_per_layer {infl:+.2f} "
            f"overlap_gain_us_per_layer {gain:+.2f} "
            f"side_alone_us_per_layer {alone:+.2f} "
            f"late_gain_us_per_layer {late:+.2f} "
            f"occ_inflation_us_per_layer {occ:+.2f} "
            f"bw_inflation_us_per_layer {bw:+.2f} bitwise {equal} "
            f"deterministic {deterministic} {'PASS' if equal else 'FAIL'}",
            flush=True,
        )
        if a.side_splits:
            k = a.side_splits
            split_ovl = (med["ovl"] - med[f"ovl{k}"]) / n
            split_late = (med["ovl"] - med[f"late{k}"]) / n
            print(
                f"CONTENTION side_splits {k} gain_ovl_us_per_layer {split_ovl:+.2f} "
                f"gain_late_us_per_layer {split_late:+.2f} (vs ovl, 16 splits)",
                flush=True,
            )
            result.update(split_gain_ovl=split_ovl, split_gain_late=split_late)
        result.update(
            inflation=infl,
            overlap_gain=gain,
            side_alone=alone,
            late_gain=late,
            occ_inflation=occ,
            bw_inflation=bw,
        )
    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, indent=1)
    return 0 if equal else 1


if __name__ == "__main__":
    sys.exit(main())
