# Copied from deepseek-ai/FlashMLA@ba89a3466e9470ad08ab39738d4e7bb66989e1e7 (MIT) and adapted; see NOTICE
# superinfer: only `flash_mla_sparse_fwd` is kept. `flash_mla.cuda` is replaced by `load_cuda()`, which JIT-builds
# the copied SM90 sources with the compile flags of FlashMLA's setup.py (SM90a target only).
from typing import Optional, Tuple
import functools
import os
from pathlib import Path

import torch

CSRC = Path(__file__).resolve().parents[1] / "csrc"
CUTLASS_ENV = "SUPERINFER_FLASHMLA_CUTLASS"
# FlashMLA ba89a34 pins csrc/cutlass at 147f5673d0c1c3dcf66f78d677fd647e4a020219.
DEFAULT_CUTLASS = Path(__file__).resolve().parents[5] / "vendor" / "FlashMLA" / "csrc" / "cutlass"
SOURCES = (
    "api/api.cpp",
    "api/sparse_prefill.cpp",
    "kernels/sm90/prefill/sparse/instantiations/phase1_k512.cu",
    "kernels/sm90/prefill/sparse/instantiations/phase1_k512_topklen.cu",
    "kernels/sm90/prefill/sparse/instantiations/phase1_k576.cu",
    "kernels/sm90/prefill/sparse/instantiations/phase1_k576_topklen.cu",
)
CXX_ARGS = ["-O3", "-std=c++20", "-DNDEBUG", "-Wno-deprecated-declarations"]
NVCC_ARGS = [
    "-O3",
    "-std=c++20",
    "-DNDEBUG",
    "-D_USE_MATH_DEFINES",
    "-Wno-deprecated-declarations",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "--use_fast_math",
    "-lineinfo",
    "-gencode", "arch=compute_90a,code=sm_90a",
]


def cutlass_dir() -> Path:
    path = Path(os.environ.get(CUTLASS_ENV, DEFAULT_CUTLASS))
    if not (path / "include" / "cute" / "tensor.hpp").is_file():
        raise ImportError(f"CUTLASS headers not found at {path}; set {CUTLASS_ENV} to a CUTLASS checkout (FlashMLA pins 147f567)")
    return path


@functools.cache
def load_cuda():
    """The SM90 sparse prefill extension, built once per process from the copied sources."""
    from torch.utils.cpp_extension import CUDA_HOME, load

    if CUDA_HOME is None or not torch.cuda.is_available():
        raise ImportError("FlashMLA SM90 sparse prefill needs a CUDA build of torch and nvcc")
    cutlass = cutlass_dir()
    includes = [CSRC, CSRC / "kerutils" / "include", cutlass / "include", cutlass / "tools" / "util" / "include",
                Path(CUDA_HOME) / "targets" / "x86_64-linux" / "include" / "cccl"]
    return load(
        name="superinfer_flash_mla_sm90",
        sources=[str(CSRC / source) for source in SOURCES],
        extra_cflags=CXX_ARGS,
        extra_cuda_cflags=NVCC_ARGS,
        extra_include_paths=[str(path) for path in includes],
    )


def flash_mla_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sparse attention prefill kernel

    Args:
        q: [s_q, h_q, d_qk], bfloat16
        kv: [s_kv, h_kv, d_qk], bfloat16
        indices: [s_q, h_kv, topk], int32. Invalid indices should be set to -1 or numbers >= s_kv
        sm_scale: float
        d_v: The dimension of value vectors. Can only be 512
        attn_sink: optional, [h_q], float32.
            If attn_sink is provided, when computing output, output will be additionally multiplied by exp(lse) / (exp(lse) + exp(attn_sink)).
            +-inf in attn_sink will be handled normally (i.e., -inf has no effect, +inf will make corresponding output all zeros).
            This argument has no effect on lse and max_logits.
        topk_length: optional, [s_q], int32. If provided, the i-th q token will only attend to k tokens specified by indices[i, :, :topk_length[i]], ignoring later k/v tokens (even if provided in indices).
            In extremely rare cases (topk_length provided, there is a valid topk index between topk_length[i] ~ s_kv, and that topk index points to a k token containing NaN), operator output will contain NaN, so please avoid this situation.

    Returns:
        (output, max_logits, lse)
        Please refer to tests/ref.py for the precise definitions of these parameters.
        - output: [s_q, h_q, d_v], bfloat16
        - max_logits:  [s_q, h_q], float
        - lse: [s_q, h_q], float, log-sum-exp of attention scores
    """
    results = load_cuda().sparse_prefill_fwd(
        q, kv, indices, sm_scale, d_v, attn_sink, topk_length
    )
    return results
