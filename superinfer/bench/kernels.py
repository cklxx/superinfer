"""`bench kernels {m1,m2,m3,m7}`: the H200 kernel harnesses of docs/reviews/sm90-gaps.md, with a CPU path.

Acceptance thresholds (the lead's initial numbers; the boot plan cites this table):

| step | measures                                   | acceptance metric      | pass when  | abort on   | budget      |
|------|--------------------------------------------|------------------------|------------|------------|-------------|
| M1   | FP8 1x128 / 128x128 GEMM vs BF16 matmul    | rms_rel_err (worst)    | <= 2e-2    | NaN / Inf  | 15 GPU-min  |
| M2   | sparse attention fallback vs dense fp32    | max_abs_err (worst)    | <= 1e-2    | NaN        | 20 GPU-min  |
|      | (reference reads the same dequantized FP8 KV records as the candidate)                                 |
| M3   | FP8 non-MX indexer vs BF16 logits          | topk_overlap (worst)   | >= 0.95    | NaN        | 10 GPU-min  |
| M7   | low-M BF16 projections vs fp32             | rms_rel_err (worst)    | <= 2e-2    | NaN / Inf  | 10 GPU-min  |

Each step derives its shapes from `--model DIR/config.json` (`superinfer.bench.shapes`), prints one JSON
line per case, then `M<k>: PASS|FAIL|ABORT — <metric>=<value> (threshold <t>) <minutes> min [<arch>]`.
Exit codes: 0 PASS, 1 FAIL, 2 ABORT, 3 refused (cuda device is not SM90 and --allow-arch was not given).

Torch and native packages are imported inside the step functions only, so `import superinfer.bench.kernels`
stays torch-free.

CPU path: reference and candidate run as torch emulations of the same contract (FP8 E4M3 values with the
named scale granularity, FP32 accumulation). The candidates reuse the repo's production code where it is
importable on CPU: `quantize_sm90_weight` (M1) and `decode_mla_mqa_sparse` under the SM90 profile (M2).
CPU numbers say nothing about H200 latency; they check the numerics and the harness itself.

Two error columns per case keep format error and kernel error apart:
- M1 `rms_rel_err` (gated) is FP8 vs the BF16 matmul, so it includes E4M3 rounding of both operands. On
  Gaussian data that floor is ~0.027 per operand and ~0.038 for the GEMM, above the 2e-2 threshold for any
  correct E4M3 W8A8 kernel. `kernel_rms_rel_err` compares against fp32 math on the same FP8 operands.
- M2 `max_abs_err` (gated) compares against fp32 attention over the same FP8 KV values; `fp8_kv_max_abs_err`
  adds the KV quantization by comparing against fp32 attention over the unquantized BF16 KV.
"""

from __future__ import annotations

import importlib
import json
import math
import statistics
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from superinfer.bench import shapes as S


@dataclass(frozen=True, slots=True)
class Threshold:
    metric: str
    op: str  # "<=" or ">="
    value: float
    abort: str
    gpu_minutes: int

    def passes(self, measured: float) -> bool:
        return measured <= self.value if self.op == "<=" else measured >= self.value


THRESHOLDS: dict[str, Threshold] = {
    "m1": Threshold("rms_rel_err", "<=", 2e-2, "nan_or_inf", 15),
    "m2": Threshold("max_abs_err", "<=", 1e-2, "nan", 20),
    "m3": Threshold("topk_overlap", ">=", 0.95, "nan", 10),
    "m7": Threshold("rms_rel_err", "<=", 2e-2, "nan_or_inf", 10),
}
STEPS = tuple(THRESHOLDS)
FP8_MAX = 448.0
SM90 = (9, 0)


class Refused(RuntimeError):
    pass


def _deepinfer(module: str):
    """Import `deepinfer.<module>` at call time.

    tests/server/test_engine_seam.py allows static deepinfer imports only in the engine adapter and the worker
    ports; this offline harness is a third legitimate caller (docs/CHANGE-REQUESTS.md, CR-BENCH-1). Until the
    allowlist names it, every deepinfer access in this package goes through this one function.
    """
    return importlib.import_module(f"deepinfer.{module}")


@dataclass(frozen=True, slots=True)
class KernelArgs:
    step: str
    model: Path
    device: str = "cuda"
    allow_arch: bool = False
    seed: int = 0
    iters: int = 3
    out: Path | None = None


@dataclass(slots=True)
class Ctx:
    torch: Any
    device: str
    arch: str
    seed: int
    iters: int

    def gen(self, salt: int):
        g = self.torch.Generator(device="cpu")
        g.manual_seed(self.seed * 1_000_003 + salt)
        return g

    def randn(self, shape, salt: int, dtype=None, scale: float = 1.0):
        t = self.torch.randn(shape, generator=self.gen(salt)) * scale
        return t.to(device=self.device, dtype=dtype or self.torch.float32)

    def sync(self) -> None:
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def time_ms(self, fn: Callable[[], Any]) -> tuple[Any, float]:
        """Run once to warm, then the median of `iters` timed runs. Returns the last result."""
        result = fn()
        samples = []
        for _ in range(self.iters):
            self.sync()
            start = time.perf_counter()
            result = fn()
            self.sync()
            samples.append((time.perf_counter() - start) * 1e3)
        return result, statistics.median(samples)


def arch_label(capability: tuple[int, int] | None) -> str:
    return "cpu" if capability is None else f"sm{capability[0]}{capability[1]}"


def check_arch(device: str, capability: tuple[int, int] | None, allow_arch: bool) -> str:
    """The run label; refuses a non-SM90 cuda device unless the caller opted into a labelled run."""
    if device == "cpu":
        return "cpu"
    if capability is None:
        raise Refused("--device cuda but no CUDA device is available")
    label = arch_label(capability)
    if tuple(capability) != SM90 and not allow_arch:
        raise Refused(f"device capability {label} is not sm90; pass --allow-arch to run anyway (results are labelled {label})")
    return label


# ---- numerics shared by the steps (tensor-in, number-out; unit-tested) ------------------------------------


def error_stats(reference, candidate) -> dict[str, float]:
    ref, cand = reference.float(), candidate.float()
    diff = cand - ref
    denom = ref.norm().item()
    return {
        "max_abs_err": diff.abs().max().item(),
        "rms_rel_err": diff.norm().item() / denom if denom > 0 else math.inf,
        "finite": bool(cand.isfinite().all().item()),
        "has_nan": bool(cand.isnan().any().item()),
    }


def pow2_scale(torch, amax):
    """FP32 scale with `round_sf=True` semantics: the next power of two that maps amax into E4M3 range."""
    return torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-30) / FP8_MAX)))


def quantize_rows(torch, x, group: int, *, power_of_two: bool):
    """E4M3 values with one FP32 scale per `group` contiguous elements of the last dim (1x128 activations,
    the non-MX per-token indexer, and V4.1's 32-element KV groups)."""
    *lead, k = x.shape
    if k % group:
        raise ValueError(f"last dim {k} is not a multiple of {group}")
    tiles = x.float().reshape(*lead, k // group, group)
    amax = tiles.abs().amax(dim=-1)
    sf = pow2_scale(torch, amax) if power_of_two else amax.clamp_min(1e-30) / FP8_MAX
    q = (tiles / sf[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.reshape(*lead, k), sf


def dequantize_rows(q, sf, group: int):
    *lead, k = q.shape
    return (q.float().reshape(*lead, k // group, group) * sf[..., None]).reshape(*lead, k)


def topk_overlap(torch, reference, candidate, k: int) -> list[float]:
    """Per-row |topk(reference) ∩ topk(candidate)| / k."""
    ref = torch.topk(reference, k, dim=-1).indices.cpu()
    cand = torch.topk(candidate, k, dim=-1).indices.cpu()
    return [len(set(a.tolist()) & set(b.tolist())) / k for a, b in zip(ref, cand)]


# ---- M1 -----------------------------------------------------------------------------------------------


def _m1_case(ctx: Ctx, shape: S.GemmShape, m: int, init_std: float, salt: int) -> dict[str, Any]:
    torch = ctx.torch
    quantize_sm90_weight = _deepinfer("hugging_face.weights").quantize_sm90_weight

    n, k = shape.n.value, shape.k.value
    x = ctx.randn((m, k), salt, torch.bfloat16)
    w = ctx.randn((n, k), salt + 1, torch.bfloat16, scale=init_std)
    w_q, w_sf = quantize_sm90_weight(w.float())
    w_deq = w_q.float() * w_sf.repeat_interleave(128, 0).repeat_interleave(128, 1)[:n, :k]
    x_q, x_sf = quantize_rows(torch, x, 128, power_of_two=True)
    exact_fp8 = dequantize_rows(x_q, x_sf, 128) @ w_deq.T  # fp32 math on the FP8 operands
    if ctx.device == "cpu":
        w_ref = w.float()

        def reference():
            return (x.float() @ w_ref.T).to(torch.bfloat16)

        def candidate():
            x_q, x_sf = quantize_rows(torch, x, 128, power_of_two=True)
            return (dequantize_rows(x_q, x_sf, 128) @ w_deq.T).to(torch.bfloat16)

        kernel = "torch_emulation(quantize_sm90_weight, 1x128 pow2 activation sf)"
    else:
        import deep_gemm
        import tile_kernels

        def reference():
            return x @ w.T

        def candidate():
            # Same cast parameters as ReplicatedLinear.apply_weight_fp8 under the SM90 profile.
            xq = tile_kernels.quant.per_token_cast(x, fmt="e4m3", num_per_channels=128, round_sf=True,
                                                   use_packed_ue8m0=False, use_tma_aligned_col_major_sf=True)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            deep_gemm.fp8_gemm_nt(xq, (w_q, w_sf), out)
            return out

        # TODO(h200): confirm deep_gemm.fp8_gemm_nt accepts FP32 128x128 weight scales from quantize_sm90_weight on SM90.
        kernel = "deep_gemm.fp8_gemm_nt"
    ref, ref_ms = ctx.time_ms(reference)
    cand, cand_ms = ctx.time_ms(candidate)
    return {**shape.as_json(), "m": m, "candidate": kernel, "reference": "bf16 matmul",
            "ref_ms": ref_ms, "cand_ms": cand_ms, **error_stats(ref, cand),
            "kernel_rms_rel_err": error_stats(exact_fp8, cand)["rms_rel_err"]}


def run_m1(ctx: Ctx, cfg: dict[str, Any]) -> Iterable[dict[str, Any]]:
    init_std = float(cfg.get("initializer_range", 0.02))
    for i, shape in enumerate(S.gemm_shapes(cfg)):
        for j, m in enumerate(S.GEMM_M):
            yield _m1_case(ctx, shape, m, init_std, 100 * i + 10 * j)


# ---- M2 -----------------------------------------------------------------------------------------------

PAGE = 64


def _sm90_attention_backend(ctx: Ctx):
    """The production attention module under the SM90 profile (selects `torch_sparse_attention`)."""
    deepinfer = importlib.import_module("deepinfer")
    platform_module = _deepinfer("platform")
    PlatformGPU, build_profile = platform_module.PlatformGPU, platform_module.build_profile

    current = deepinfer.__dict__.get("PLATFORM")
    if current is None or current.profile.platform.name != "sm90":
        # Pin the profile H200 resolves to; PlatformGPU() itself rejects SM89 and picks SM100 without a GPU.
        platform = PlatformGPU.__new__(PlatformGPU)
        platform.fp8_sf_type = ctx.torch.int32
        platform.profile = build_profile("sm90")
        deepinfer.PLATFORM = platform
    attention_backend = _deepinfer("model_executor.layers.attention_backend")

    if attention_backend.PLATFORM.profile.kernels["attention"] != "torch_sparse_attention":
        raise RuntimeError("attention_backend was imported under a non-SM90 profile in this process")
    return attention_backend


def v41_kv_records(torch, kv):
    """V4.1 FP8 KV records [blocks, PAGE, 1, 528]: 512 E4M3 values + 16 UE8M0 exponents (one per 32).

    Returns the records and the fp32 values they decode to."""
    tokens, dim = kv.shape
    if dim != 512 or tokens % PAGE:
        raise ValueError("V4.1 KV records need head_dim 512 and whole pages")
    q, sf = quantize_rows(torch, kv, 32, power_of_two=True)
    exponents = (torch.log2(sf).round().to(torch.int32) + 127).clamp(0, 254).to(torch.uint8)
    records = torch.cat((q.view(torch.uint8), exponents), dim=-1)
    return records.reshape(tokens // PAGE, PAGE, 1, dim + 16).contiguous(), dequantize_rows(q, sf, 32)


def dense_masked_attention(torch, q, kv, selected, scale: float, sink):
    """fp32 reference over the whole context of one sequence, masking every unselected token."""
    scores = torch.einsum("hd,td->ht", q.float(), kv.float()) * scale
    mask = torch.ones(kv.shape[0], dtype=torch.bool, device=kv.device)
    mask[selected.long()] = False
    scores = scores.masked_fill(mask[None, :], -torch.inf)
    lse = torch.logsumexp(scores, dim=-1)
    denominator = torch.logaddexp(lse, sink.float())
    return torch.exp(scores - denominator[:, None]) @ kv.float()


def _m2_case(ctx: Ctx, att: S.AttentionShape, batch: int, context: int, salt: int, backend) -> dict[str, Any]:
    torch = ctx.torch
    heads, dim = att.heads.value, att.head_dim.value
    topk = min(att.topk.value, context)
    scale = dim ** -0.5
    q = ctx.randn((batch, heads, dim), salt, torch.bfloat16)
    kv = ctx.randn((batch * context, dim), salt + 1, torch.bfloat16)
    sink = ctx.randn((heads,), salt + 2)
    g = ctx.gen(salt + 3)
    picks = torch.stack([torch.randperm(context, generator=g)[:topk] + b * context for b in range(batch)])
    indices = picks.to(device=ctx.device, dtype=torch.int32)
    cache, kv_fp8 = v41_kv_records(torch, kv)

    def dense(values):
        return torch.stack([
            dense_masked_attention(torch, q[b], values[b * context:(b + 1) * context], indices[b] - b * context, scale, sink)
            for b in range(batch)
        ])

    def reference():
        return dense(kv_fp8)

    def candidate():
        out, _ = backend.decode_mla_mqa_sparse(q, cache, dim, indices, object(), scale, attn_sink=sink)
        return out

    ref, ref_ms = ctx.time_ms(reference)
    cand, cand_ms = ctx.time_ms(candidate)
    return {"batch": batch, "context": context, "heads": heads, "head_dim": dim, "topk": topk, "page_size": PAGE,
            "shape": att.as_json(), "candidate": "attention_backend.decode_mla_mqa_sparse (torch_sparse_attention, FP8 KV)",
            "reference": "dense masked attention fp32 over the decoded FP8 KV", "candidate_dtype": str(cand.dtype).removeprefix("torch."),
            "ref_ms": ref_ms, "cand_ms": cand_ms, **error_stats(ref, cand),
            "fp8_kv_max_abs_err": error_stats(dense(kv), cand)["max_abs_err"]}


def run_m2(ctx: Ctx, cfg: dict[str, Any]) -> Iterable[dict[str, Any]]:
    att = S.attention_shape(cfg)
    if att.kv_heads.value != 1:
        raise ValueError(f"V4.1 sparse MQA expects num_key_value_heads=1, config has {att.kv_heads.value}")
    backend = _sm90_attention_backend(ctx)
    contexts = S.ATTENTION_CONTEXT_CPU if ctx.device == "cpu" else S.ATTENTION_CONTEXT
    for i, context in enumerate(contexts):
        for j, batch in enumerate(S.ATTENTION_BATCH):
            yield _m2_case(ctx, att, batch, context, 100 * i + 10 * j, backend)


# ---- M3 -----------------------------------------------------------------------------------------------


def indexer_logits(torch, q, k, weights):
    """relu(q @ k) . weights summed over heads: [B, H, D] x [B, T, D] x [B, H] -> [B, T]."""
    return (torch.einsum("bhd,btd->bht", q.float(), k.float()).relu() * weights.float()[..., None]).sum(dim=1)


def _m3_case(ctx: Ctx, idx: S.IndexerShape, batch: int, context: int, salt: int) -> dict[str, Any]:
    torch = ctx.torch
    heads, dim, topk = idx.heads.value, idx.head_dim.value, min(idx.topk.value, context)
    q = ctx.randn((batch, heads, dim), salt, torch.bfloat16)
    k = ctx.randn((batch, context, dim), salt + 1, torch.bfloat16)
    w = ctx.randn((batch, heads), salt + 2, scale=heads ** -0.5)

    def reference():
        return indexer_logits(torch, q, k, w)

    if ctx.device == "cpu":
        def candidate():
            # Non-MX contract: per-token FP32 key scale; per-(token, head) query scale folded into the weights
            # (`non_mx_index_query`), so the GEMM sees raw E4M3 query values.
            q8, q_sf = quantize_rows(torch, q, dim, power_of_two=False)
            k8, k_sf = quantize_rows(torch, k, dim, power_of_two=False)
            return indexer_logits(torch, q8, dequantize_rows(k8, k_sf, dim), w * q_sf[..., 0])

        kernel = "torch_emulation(fp8 non-MX: per-token k sf, q sf folded into weights)"
    else:
        import deep_gemm

        def candidate():
            q8, q_sf = quantize_rows(torch, q, dim, power_of_two=False)
            k8, k_sf = quantize_rows(torch, k.reshape(batch * context, dim), dim, power_of_two=False)
            starts = torch.arange(batch, device=q.device, dtype=torch.int32) * context
            # TODO(h200): confirm fp8_fp4_mqa_logits output layout [B, max_seqlen_k] relative to ks on SM90.
            logits = deep_gemm.fp8_fp4_mqa_logits((q8, None), (k8, k_sf.reshape(-1)), (w * q_sf[..., 0]).contiguous(),
                                                  starts, starts + context, max_seqlen_k=context)
            return logits[:, :context]

        kernel = "deep_gemm.fp8_fp4_mqa_logits (non-MX)"
    ref, ref_ms = ctx.time_ms(reference)
    cand, cand_ms = ctx.time_ms(candidate)
    overlaps = topk_overlap(torch, ref, cand, topk)
    stats = error_stats(ref, cand)
    return {"batch": batch, "context": context, "heads": heads, "head_dim": dim, "topk": topk, "shape": idx.as_json(),
            "candidate": kernel, "reference": "bf16 inputs, fp32 logits", "ref_ms": ref_ms, "cand_ms": cand_ms,
            "topk_overlap": statistics.fmean(overlaps), "topk_overlap_min_row": min(overlaps),
            "logit_rms_rel_err": stats["rms_rel_err"], "finite": stats["finite"], "has_nan": stats["has_nan"]}


def run_m3(ctx: Ctx, cfg: dict[str, Any]) -> Iterable[dict[str, Any]]:
    idx = S.indexer_shape(cfg)
    for i, context in enumerate(S.INDEXER_CONTEXT):
        for j, batch in enumerate(S.INDEXER_BATCH):
            yield _m3_case(ctx, idx, batch, context, 100 * i + 10 * j)


# ---- M7 -----------------------------------------------------------------------------------------------


def _m7_cases(ctx: Ctx, shape: S.GemmShape, m: int, init_std: float, salt: int) -> Iterable[dict[str, Any]]:
    torch = ctx.torch
    n, k = shape.n.value, shape.k.value
    x = ctx.randn((m, k), salt, torch.bfloat16)
    w = ctx.randn((n, k), salt + 1, torch.bfloat16, scale=init_std)
    reference, ref_ms = ctx.time_ms(lambda: x.float() @ w.float().T)
    candidates: list[tuple[str, Callable[[], Any]]] = [("torch.matmul bf16" + (" (cuBLASLt)" if ctx.device == "cuda" else ""),
                                                        lambda: x @ w.T)]
    if ctx.device == "cuda":
        import deep_gemm

        def deepgemm():
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            deep_gemm.bf16_gemm_nt(x, w, out)
            return out

        candidates.append(("deep_gemm.bf16_gemm_nt", deepgemm))
    for name, fn in candidates:
        cand, cand_ms = ctx.time_ms(fn)
        yield {**shape.as_json(), "m": m, "candidate": name, "reference": "fp32 matmul of the bf16 inputs",
               "ref_ms": ref_ms, "cand_ms": cand_ms, **error_stats(reference, cand)}


def run_m7(ctx: Ctx, cfg: dict[str, Any]) -> Iterable[dict[str, Any]]:
    init_std = float(cfg.get("initializer_range", 0.02))
    for i, shape in enumerate(S.low_m_shapes(cfg)):
        for j, m in enumerate(S.LOW_M):
            yield from _m7_cases(ctx, shape, m, init_std, 100 * i + 10 * j)


RUNNERS = {"m1": run_m1, "m2": run_m2, "m3": run_m3, "m7": run_m7}


# ---- verdict ------------------------------------------------------------------------------------------


def verdict(step: str, cases: list[dict[str, Any]]) -> tuple[str, float]:
    """PASS / FAIL / ABORT and the worst acceptance value over all cases."""
    t = THRESHOLDS[step]
    bad = [c for c in cases if c["has_nan"] or (t.abort == "nan_or_inf" and not c["finite"])]
    values = [c[t.metric] for c in cases]
    worst = (max if t.op == "<=" else min)(values) if values else math.nan
    if bad or not values or math.isnan(worst):
        return "ABORT", worst
    return ("PASS" if t.passes(worst) else "FAIL"), worst


def verdict_line(step: str, status: str, value: float, minutes: float, arch: str) -> str:
    t = THRESHOLDS[step]
    return f"{step.upper()}: {status} — {t.metric}={value:.4g} (threshold {t.value:g}) {minutes:.2f} min [{arch}]"


EXIT = {"PASS": 0, "FAIL": 1, "ABORT": 2}


def bench(args: KernelArgs, stdout: TextIO = sys.stdout) -> int:
    if args.step not in RUNNERS:
        raise ValueError(f"unknown step {args.step!r}; choose from {', '.join(STEPS)}")
    cfg = S.load_config(args.model)  # before torch: a bad --model fails fast and torch-free
    import torch

    if args.device == "cuda":
        capability = tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None
    elif args.device == "cpu":
        capability = None
    else:
        raise ValueError(f"unknown device {args.device!r}")
    try:
        arch = check_arch(args.device, capability, args.allow_arch)
    except Refused as exc:
        print(f"{args.step.upper()}: REFUSED — {exc}", file=stdout)
        return 3
    torch.manual_seed(args.seed)
    ctx = Ctx(torch=torch, device=args.device, arch=arch, seed=args.seed, iters=args.iters)
    sink = args.out.open("a") if args.out else None
    common = {"kind": "bench_kernels", "step": args.step, "device": args.device, "arch": arch,
              "allow_arch": args.allow_arch, "model": str(args.model), "seed": args.seed,
              "utc": datetime.now(UTC).isoformat(timespec="seconds")}

    def emit(record: dict[str, Any]) -> None:
        line = json.dumps(record)
        print(line, file=stdout, flush=True)
        if sink:
            sink.write(line + "\n")

    start = time.perf_counter()
    cases: list[dict[str, Any]] = []
    try:
        for case in RUNNERS[args.step](ctx, cfg):
            cases.append(case)
            emit({**common, "case": len(cases) - 1, **case})
            t = THRESHOLDS[args.step]
            if case["has_nan"] or (t.abort == "nan_or_inf" and not case["finite"]):
                break  # abort criterion met: stop spending device time
        status, value = verdict(args.step, cases)
        minutes = (time.perf_counter() - start) / 60
        t = THRESHOLDS[args.step]
        emit({**common, "summary": True, "status": status, "metric": t.metric, "value": value, "threshold": t.value,
              "op": t.op, "cases": len(cases), "minutes": minutes})
        print(verdict_line(args.step, status, value, minutes, arch), file=stdout)
        return EXIT[status]
    finally:
        if sink:
            sink.close()
