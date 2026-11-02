# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode index logits at next_n = 6 in one DeepGEMM call (CLAIMS.md record 1).

DeepGEMM's SM90 paged MQA logits kernel template takes 6 rows as 3 rows a CTA
on 2-CTA clusters; only its compiled launcher rejects next_n = 6. ``next_n6.cu``
is that launcher for the unchanged kernel. The pair of CTAs reads each K tile
together, so K enters SMs twice instead of once per row.

On by default on SM90 (SUPERINFER_INDEX_LOGITS_NEXT_N6=0 turns it off): the
indexer builder computes a 6-row schedule for eligible batches (``eligible``),
and the decode branch of ``sparse_attn_indexer`` calls ``paged_logits``
instead of the flattened 6-single-row DeepGEMM call. Top-k keeps the
flattened lengths. Any other batch, device or shape takes the flattened call.
"""

import hashlib
import importlib.util
import os
from functools import cache
from pathlib import Path

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger("vllm.superinfer.index_logits.next_n6")

ENV = "SUPERINFER_INDEX_LOGITS_NEXT_N6"
NEXT_N, HEADS, HEAD_DIM = 6, 32, 128
CLUSTER = 2
# The kernel headers instantiated here, byte-pinned to
# third_party/git/DeepGEMM (vllm-project/DeepGEMM 1e1842a8), which the image
# bundles unchanged under vllm/third_party/deep_gemm/include.
PINNED = {
    "deep_gemm/impls/sm90_fp8_paged_mqa_logits.cuh": (
        "556b45f66e74062dd02eefa2e1992d7f1fd772ca3687f75ea59d3b20b8f2ddec"
    ),
    "deep_gemm/scheduler/sm90_paged_mqa_logits.cuh": (
        "78dff045c138dbac29766856b2024fd042b48a905ae409bbc0684e588e4d81ee"
    ),
}
_DIR = Path(__file__).resolve().parent


def requested() -> bool:
    """On by default on SM90 (``vllm.superinfer_flags``); ``=0`` turns it off."""
    from vllm.superinfer_flags import flag  # overlay-only; the harness skips it

    return flag(ENV, needs_superinfer=True)


def include_dir() -> Path | None:
    override = os.environ.get("SUPERINFER_INDEX_LOGITS_DG_INCLUDE")
    if override:
        return Path(override)
    spec = importlib.util.find_spec("vllm.third_party.deep_gemm")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations))) / "include"


def header_mismatches(root: Path | None) -> list[str]:
    if root is None:
        return ["DeepGEMM include dir not found"]
    bad = []
    for rel, want in PINNED.items():
        path = root / rel
        if not path.is_file():
            bad.append(f"{rel} missing")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != want:
            bad.append(f"{rel} sha256 differs from the pin")
    return bad


@cache
def available() -> bool:
    """Requested, SM90, the bundled headers match the pin, and the extension
    builds; any miss logs a warning and keeps the flattened call."""
    if not requested():
        return False
    if not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(90)
    ):
        logger.warning("%s=1 ignored: not an SM90 device", ENV)
        return False
    bad = header_mismatches(include_dir())
    if bad:
        logger.warning("%s=1 ignored: %s", ENV, "; ".join(bad))
        return False
    try:
        _ext()
    except Exception as e:  # noqa: BLE001 - any build failure keeps stock
        logger.warning("%s=1 ignored: extension build failed: %s", ENV, e)
        return False
    logger.info("%s=1: 6-row index logits on 2-CTA clusters (%s)", ENV, build_dir())
    return True


def eligible(
    next_n: int,
    num_decode_tokens: int,
    decode_lens_cpu: torch.Tensor,
    *,
    fp4_cache: bool,
    varlen: bool,
    dcp: bool,
) -> bool:
    """Whether a flattened decode batch can take the 6-row call: every real
    request has 6 tokens (padding requests 0), so each group of 6 flattened
    rows is one request's L-5..L. The head count is checked at the call."""
    if not available():
        return False
    if next_n != NEXT_N or fp4_cache or varlen or dcp:
        return False
    if num_decode_tokens == 0 or num_decode_tokens % NEXT_N:
        return False
    lens = decode_lens_cpu
    return (
        bool(((lens == NEXT_N) | (lens == 0)).all())
        and int(lens.sum()) <= num_decode_tokens
    )


def schedule_slots(num_sms: int) -> int:
    return num_sms // CLUSTER


def _libcuda_ldflags(cuda_home: str | None) -> list[str]:
    """Link libcuda through the toolkit stub: images ship only the stub
    (cuda/lib64/stubs/libcuda.so); the driver's libcuda.so.1 is loaded at run
    time."""
    dirs = []
    if cuda_home:
        for sub in ("lib64/stubs", "targets/x86_64-linux/lib/stubs"):
            if (Path(cuda_home) / sub / "libcuda.so").is_file():
                dirs.append(f"-L{Path(cuda_home) / sub}")
    return [*dirs, "-lcuda"]


def build_dir() -> Path:
    """SUPERINFER_INDEX_LOGITS_BUILD, else a persistent dir under
    VLLM_CACHE_ROOT keyed by the source, the pinned headers and torch/CUDA, so
    a restart reuses the build and any change gets a fresh one."""
    override = os.environ.get("SUPERINFER_INDEX_LOGITS_BUILD")
    if override:
        return Path(override)
    key = hashlib.sha256()
    key.update((_DIR / "next_n6.cu").read_bytes())
    key.update("".join(PINNED.values()).encode())
    key.update(f"{torch.__version__} {torch.version.cuda}".encode())
    return (
        Path(envs.VLLM_CACHE_ROOT)
        / "superinfer"
        / f"index_logits_next_n6-{key.hexdigest()[:16]}"
    )


@cache
def _ext():
    from torch.utils.cpp_extension import CUDA_HOME, load

    root = include_dir()
    bad = header_mismatches(root)
    if bad:
        raise RuntimeError("; ".join(bad))
    build = build_dir()
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="index_logits_next_n6",
        sources=[str(_DIR / "next_n6.cu")],
        build_directory=str(build),
        extra_include_paths=[str(root)],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "--diag-suppress=39,161,174,177,186,940",
            "-gencode=arch=compute_90a,code=sm_90a",
        ],
        extra_ldflags=_libcuda_ldflags(CUDA_HOME),
        verbose=os.environ.get("SUPERINFER_INDEX_LOGITS_VERBOSE") == "1",
    )


def paged_logits(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    """Logits [B * 6, max_model_len] fp32, laid out as DeepGEMM's
    ``fp8_fp4_paged_mqa_logits`` output for the same rows.

    Args:
        q: [B * 6, 32, 128] or [B, 6, 32, 128] e4m3, request-major.
        kv_cache: [blocks, block_kv, 1, 132] uint8 indexer cache.
        weights: [B * 6, 32] fp32.
        context_lens: [B, 6] int32, row j of request b = its length.
        block_table: [B, W] int32 (any row stride).
        schedule: ``get_paged_mqa_logits_metadata(context_lens, block_kv,
            num_sms // 2)``, [num_sms // 2 + 1, 2] int32; launches
            num_sms CTAs in clusters of 2.
        max_model_len: logits columns.

    """
    batch = context_lens.shape[0]
    return _ext().paged_logits(
        q.view(batch, NEXT_N, HEADS, HEAD_DIM),
        kv_cache,
        weights,
        context_lens,
        block_table,
        schedule,
        max_model_len,
        CLUSTER * (schedule.shape[0] - 1),
    )
