"""Shared fixture of the kernel numerics tests: tolerances, the device profile, and the error record.

Every row compares the kernel the engine's profile selects for a role against a float32 torch reference
on small deterministic tensors. The metric is the same for every row:

    scaled max error = max |candidate - reference| / max |reference|

so a tolerance reads as "fraction of the output's largest magnitude". Each tolerance below carries the
reason for its size. A row that fails is a finding about the kernel; the fix is never a looser bound here.

Set KERNEL_NUMERICS_OUT=<file> to append one JSON line per row (scripts/kernel-numerics-report.sh does).
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[4]
# bf16 keeps 8 significant bits: round-to-nearest moves |x| by at most 2^-8 of itself (unit roundoff).
BF16_ROUNDOFF = 2.0**-8
# A bf16 output: one roundoff for the final cast, one more for fp32 reduction order.
BF16_OUT = 2 * BF16_ROUNDOFF


@dataclass(frozen=True, slots=True)
class Tolerance:
    bound: float
    reason: str


# (row, kernel) -> tolerance. A row is a role, or one stage of a role whose kernel is a composition.
# The kernel is the name the profile resolves (deepinfer/kernels.toml), split at "+" for compositions.
TOLERANCES: dict[tuple[str, str], Tolerance] = {
    ("attention.prefill", "torch_sparse_attention"): Tolerance(
        BF16_OUT,
        "bf16 output rounding (unit roundoff 2^-8) plus fp32 reduction order; the reference reads the same bf16 Q/KV",
    ),
    ("attention.decode", "torch_sparse_attention"): Tolerance(
        BF16_OUT,
        "bf16 output rounding plus fp32 reduction order; the reference decodes the same FP8/UE8M0-32 KV records, "
        "so FP8 storage error is excluded",
    ),
    ("moe", "m_grouped_bf16_gemm_nt_contiguous"): Tolerance(
        BF16_OUT,
        "bf16 output rounding (2^-8) plus fp32 accumulation order; bf16 products are exact in fp32",
    ),
    ("moe", "m_grouped_fp8_fp4_gemm_nt_contiguous"): Tolerance(
        1e-2,
        "the reference multiplies the same dequantized FP8 operands (no storage error); Hopper FP8 WGMMA "
        "accumulates a 128-wide K block at reduced (~14-bit) precision before FP32 promotion, plus bf16 output",
    ),
    ("gate.gemm", "bf16_gemm_nt"): Tolerance(
        1e-4,
        "fp32 output of bf16 operands: products are exact, only the K=1024 fp32 reduction order differs",
    ),
    ("gate.topk", "moe_topk_gate"): Tolerance(
        1e-5,
        "fp32 sqrt(softplus) and weight normalisation; fast-math exp/log/sqrt are a few fp32 ulps; the "
        "selected expert set must match exactly",
    ),
    ("mhc.prenorm_gemm", "tf32_hc_prenorm_gemm"): Tolerance(
        1e-3,
        "TF32 GEMM: the fp32 fn matrix is rounded to a 10-bit mantissa (2^-11 relative); bf16 residual is "
        "exact in TF32; split-K partials reduce in fp32",
    ),
    ("mhc.pre", "tile_kernels.mhc"): Tolerance(
        BF16_OUT,
        "layer input is bf16 (roundoff 2^-8); post/comb mixes are fp32 through sigmoid and Sinkhorn, fed by "
        "the TF32 prenorm GEMM on SM90",
    ),
    ("mhc.post", "tile_kernels.mhc"): Tolerance(
        BF16_OUT,
        "bf16 output rounding of x*post + comb^T*residual computed in fp32",
    ),
    ("index", "fp8_fp4_mqa_logits(non-MX)"): Tolerance(
        1e-2,
        "fp32 logits of the same FP8 operands the reference dequantizes; Hopper FP8 WGMMA reduced-precision "
        "accumulation; DeepGEMM's own SM90 bound is calc_diff<5e-6, ~3e-3 relative rms "
        "(DeepGEMM 1fc9c66 tests/test_attention.py:74)",
    ),
    ("candidate_index", "torch_candidate_mqa_logits"): Tolerance(
        1e-5,
        "fp32 einsum over the dequantized FP8 keys and fp32-folded query scales; only reduction order differs",
    ),
    ("candidate_index", "triton_candidate_mqa_logits"): Tolerance(
        1e-5,
        "FP8 operands upcast exactly to FP16 for the dot, fp32 accumulation; only reduction order and the "
        "key scale applied after the dot differ (docs/reports/index-idxc.md)",
    ),
    ("decode_index", "torch_candidate_mqa_logits"): Tolerance(
        1e-5,
        "fp32 einsum over the dequantized FP8 paged index cache; only reduction order differs",
    ),
    ("decode_index", "triton_paged_mqa_logits"): Tolerance(
        1e-3,
        "FP8 x FP8 tl.dot with fp32 accumulation over the same operands the reference dequantizes; observed "
        "~4e-4 of the row max on SM89 (FP8 MMA accumulator), bf16 MMA of the same values reaches ~4e-7",
    ),
    ("decode_index", "fp8_paged_mqa_logits+candidate_gather"): Tolerance(
        1e-2,
        "the dense `fp8_fp4_paged_mqa_logits` bound; the candidate gather copies values exactly",
    ),
    ("decode_index", "fp8_fp4_paged_mqa_logits"): Tolerance(
        1e-2,
        "as `index`: FP8 operands shared with the reference, Hopper FP8 WGMMA accumulation, fp32 logits",
    ),
    ("absorb_einsum", "torch_bf16_einsum"): Tolerance(
        2.0**-7,
        "dequant error: FP8 x fp32-block-scale weights are rounded once to bf16 (2^-8 relative each, random "
        "sign over the 512-term sum) plus bf16 output rounding (2^-8); the reference keeps them in fp32",
    ),
}

_recorded: set[str] = set()


def _current_test() -> str:
    return os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" (", 1)[0]


def record(row: str, kernel: str, **fields: Any) -> None:
    """Append one row to $KERNEL_NUMERICS_OUT; the report script turns these into the table."""
    test = _current_test()
    _recorded.add(test)
    out = os.environ.get("KERNEL_NUMERICS_OUT")
    if out:
        with open(out, "a") as sink:
            sink.write(json.dumps({"test": test, "row": row, "kernel": kernel, **fields}) + "\n")


def was_recorded(test: str) -> bool:
    return test in _recorded


def skip(row: str, kernel: str, reason: str, device: str = "") -> None:
    record(row, kernel, result="skip", reason=reason, device=device)
    pytest.skip(f"{row} [{kernel}]: {reason}")


@dataclass(slots=True)
class Env:
    """The device under test and the profile the engine would resolve on it."""

    torch: Any
    device: str
    capability: tuple[int, int]
    profile: Any
    platform: Any
    label: str

    def gen(self, salt: int):
        g = self.torch.Generator(device="cpu")
        g.manual_seed(20261025 + salt)
        return g

    def randn(self, shape, salt: int, dtype=None, scale: float = 1.0):
        t = self.torch.randn(shape, generator=self.gen(salt)) * scale
        return t.to(device=self.device, dtype=dtype or self.torch.float32)

    def kernel(self, role: str, **facts: object) -> str:
        return self.profile.kernels.select(role, **facts)

    def require_deep_gemm(self, row: str, kernel: str):
        """deep_gemm, or a recorded skip: it is SM90+ only and is not built on this machine's venvs."""
        if self.capability < (9, 0):
            skip(row, kernel, f"deep_gemm kernels need SM90+; device is {self.label}", self.label)
        try:
            return importlib.import_module("deep_gemm")
        except ImportError as exc:
            skip(row, kernel, f"deep_gemm is not importable ({exc})", self.label)

    def check(self, row: str, kernel: str, reference, candidate, *, case: str = "",
              tolerance: Tolerance | None = None) -> float:
        """Record and assert the scaled max error of `candidate` against the float32 `reference`.
        `tolerance` defaults to TOLERANCES[(row, kernel)]; a bucket file passes its own module-level one."""
        tolerance = tolerance or TOLERANCES[(row, kernel)]
        ref, cand = reference.float(), candidate.float()
        if ref.shape != cand.shape:
            raise AssertionError(f"{row} [{kernel}]: shape {tuple(cand.shape)} != reference {tuple(ref.shape)}")
        finite = bool(cand.isfinite().all().item())
        scale = ref.abs().max().item()
        error = (cand - ref).abs().max().item() / scale if finite and scale > 0 else float("inf")
        passed = error <= tolerance.bound
        record(row, kernel, case=case, observed=error, tolerance=tolerance.bound, result="pass" if passed else "fail",
               device=self.label, profile=self.profile.platform.name)
        print(f"[numerics] {row} [{kernel}] {case}: observed {error:.3e}, tolerance {tolerance.bound:.3e} on {self.label}")
        assert passed, (f"{row} [{kernel}] {case}: scaled max error {error:.3e} exceeds {tolerance.bound:.3e} "
                        f"({tolerance.reason}) on {self.label}; finite={finite}")
        return error


def no_runner(env: Env, row: str, kernel: str) -> None:
    skip(row, kernel, f"no numerics runner for {kernel!r}, the kernel profile {env.profile.platform.name} selects", env.label)


def make_env(monkeypatch) -> Env:
    """The CUDA device and the profile it resolves: SM90 for Hopper and for older parts (the H200 profile,
    labelled with the real arch), SM100 for Blackwell. Skips, saying why, when torch or CUDA is missing."""
    try:
        import torch
    except ImportError as exc:
        pytest.skip(f"numerics need torch with CUDA; torch is not importable here ({exc})")
    if not torch.cuda.is_available():
        pytest.skip(f"numerics need a CUDA device; torch {torch.__version__} reports torch.cuda.is_available() == False")
    import deepinfer
    from deepinfer.platform import PlatformGPU, build_profile, detect_capabilities, platform_facts

    capability = tuple(torch.cuda.get_device_capability())
    name = "sm100" if capability[0] >= 10 else "sm90"
    platform = PlatformGPU.__new__(PlatformGPU)  # PlatformGPU() rejects SM89; pin the profile instead
    platform.fp8_sf_type = torch.int32
    # Of the build capabilities only the in-tree Triton indexer kernels run on any CUDA arch; the others stay pinned off.
    facts = platform_facts(name)
    platform.profile = build_profile(name, capabilities=facts.capabilities | (detect_capabilities(facts) & {"triton_indexer"}))
    monkeypatch.setitem(deepinfer.__dict__, "PLATFORM", platform)
    arch = f"sm{capability[0]}{capability[1]}"
    label = f"{torch.cuda.get_device_name()} {arch}" + ("" if arch == name else f" ({name} profile)")
    return Env(torch, "cuda", capability, platform.profile, platform, label)


# ---- loading the engine's adapters without their CUDA-only imports ------------------------------------


def definitions(monkeypatch, path: str, names: set[str], **namespace):
    """Execute the named top-level definitions (or `Class.method` functions) of a deepinfer source file
    against `namespace`, so a module whose imports need SM90-only packages can still be exercised."""
    tree = ast.parse((ROOT / path).read_text())
    nodes = []
    for node in tree.body:
        label = getattr(node, "name", None)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            label = node.targets[0].id
        if label in names:
            nodes.append(node)
        if isinstance(node, ast.ClassDef):
            nodes.extend(item for item in node.body
                         if isinstance(item, ast.FunctionDef) and f"{node.name}.{item.name}" in names)
    found = {getattr(n, "name", None) or n.targets[0].id for n in nodes}
    missing = {name.rsplit(".", 1)[-1] for name in names} - found
    assert not missing, (path, missing)
    module = types.ModuleType("numerics_" + Path(path).stem)
    module.__dict__.update(namespace)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes]
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(ROOT / path), "exec"), module.__dict__)
    return module


def load_file(path: str, name: str):
    """A fresh copy of a deepinfer module, evaluated under the PLATFORM pinned by make_env."""
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---- FP8 helpers shared by the roles ------------------------------------------------------------------

FP8_MAX = 448.0


def fp8_rows(torch, x, group: int, *, power_of_two: bool):
    """E4M3 values with one fp32 scale per `group` contiguous elements of the last dim; returns
    (fp8, scales, dequantized fp32)."""
    *lead, k = x.shape
    tiles = x.float().reshape(*lead, k // group, group)
    amax = tiles.abs().amax(dim=-1).clamp_min(1e-30)
    sf = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX))) if power_of_two else amax / FP8_MAX
    q = (tiles / sf[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.reshape(*lead, k), sf, (q.float() * sf[..., None]).reshape(*lead, k)
