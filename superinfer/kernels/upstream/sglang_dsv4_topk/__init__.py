# Copied from https://github.com/sgl-project/sglang@c00e7e12b64b587da336c4350b1d2484c7dffcd6 (Apache-2.0) and adapted; see NOTICE
"""SGLang's DeepSeek-V4 fused top-k + page-table transform, built here with tvm-ffi.

Upstream entry points (python/sglang/kernels/ops/attention/dsv4/topk.py), CUDA only:

- `topk_transform_paged` (topk_v1.cuh): one 1024-thread CTA per row, the DSA radix select
  (sgl_kernel/dsa/legacy_radix_topk.cuh); k <= 1024.
- `plan_topk_v2` + `topk_transform_paged_v2` (topk_v2.cuh): register-resident rows up to 16384, streaming
  above, and on SM90/SM100 an 8-CTA cluster path for long rows (a persistent pool when the batch exceeds the
  resident clusters, routed by the plan); k <= 2048.

Row `b` selects the `k = out.shape[1]` best of `scores[b, :seq_lens[b]]` and writes each selected column `i`
as `page_table[b, i // page_size] * page_size + i % page_size` (the raw column when the page table is None,
v2 only), in no particular order, -1 filling slots `[min(k, seq_lens[b]), k)`. Exact selection; which of
the scores tied with the k-th fill the last slots is arbitrary.

Adapted: `load_jit` (sglang.kernels.jit.utils) is replaced by `_module`, which keeps its compile flags
(`-DSGL_CUDA_ARCH`, the `a`-suffixed SM90+ target, c++20, -O3, relaxed constexpr) and its generated
`TVM_FFI_DLL_EXPORT_TYPED_FUNC` wrapper; the ROCm and XPU branches are dropped; the cluster-occupancy probe
is not run, so v2 uses its compiled defaults (30 persistent 8-CTA clusters, the H200 figure; no 16-CTA
path). Imports without torch or tvm-ffi.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

Tensor = Any  # torch.Tensor; torch is imported inside the functions
ROOT = Path(__file__).resolve().parent
_SOURCES = ("csrc/deepseek_v4/topk_v1.cuh", "csrc/deepseek_v4/topk_v2.cuh")
# What tvm-ffi's own `_decorate_with_tvm_ffi` prepends (sglang spec.py `_FFI_INCLUDES`)
_FFI_INCLUDES = (
    "#include <tvm/ffi/container/tensor.h>",
    "#include <tvm/ffi/dtype.h>",
    "#include <tvm/ffi/error.h>",
    "#include <tvm/ffi/extra/c_env_api.h>",
    "#include <tvm/ffi/function.h>",
)
_WRAPPERS = {
    "topk_v1": ("csrc/deepseek_v4/topk_v1.cuh", (("topk_transform", "transform"),)),
    "topk_v2": ("csrc/deepseek_v4/topk_v2.cuh", (("topk_transform_paged", "transform_paged"), ("topk_plan", "plan"))),
}
_MODULES: dict[tuple[str, int, int], Any] = {}
# metadata is (batch+1, 2) int32: row 0 = {cluster_threshold, num_cluster_items};
# rows 1..N = {batch_id, seq_len} of items routed to the persistent cluster pool.
_PLAN_METADATA_INTS_PER_BATCH = 2


def available() -> bool:
    """tvm-ffi imports (flashinfer depends on it); the build itself needs nvcc on first use."""
    try:
        import tvm_ffi.cpp  # noqa: F401
    except ImportError:
        return False
    return True


def _source_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in ROOT.rglob("*") if p.suffix in (".h", ".cuh")):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def _module(name: str) -> Any:
    """Compile (once per device capability, cached by tvm-ffi) and load one upstream module."""
    import torch
    import tvm_ffi.cpp

    major, minor = torch.cuda.get_device_capability()
    key = (name, major, minor)
    if key not in _MODULES:
        source, wrappers = _WRAPPERS[name]
        suffix = "a" if major >= 9 else ""  # sglang arch.py `_cuda_arch_suffix` (12.0 "f" not mirrored)
        target = f"{major}{minor}{suffix}"
        pdl = "true" if major >= 9 else "false"  # sglang `is_arch_support_pdl`
        lines = [*_FFI_INCLUDES, f'#include "{ROOT / source}"', "namespace sglang {"]
        lines += [f"TVM_FFI_DLL_EXPORT_TYPED_FUNC({export}, (TopKKernel<{pdl}>::{method}));" for export, method in wrappers]
        lines.append("}  // namespace sglang")
        _MODULES[key] = tvm_ffi.cpp.load_inline(
            f"superinfer_sglang_{name}_sm{target}_{_source_digest()}",
            cuda_sources="\n".join(lines) + "\n",
            extra_include_paths=[str(ROOT / "include")],
            extra_cuda_cflags=[f"-gencode=arch=compute_{target},code=sm_{target}", f"-DSGL_CUDA_ARCH={major * 100 + minor * 10}",
                               "-std=c++20", "-O3", "--expt-relaxed-constexpr"],
        )
    return _MODULES[key]


def topk_transform_paged(
    scores: Tensor,
    seq_lens: Tensor,
    page_tables: Tensor,
    out_page_indices: Tensor,
    page_size: int,
    out_raw_indices: Tensor | None = None,
) -> None:
    _module("topk_v1").topk_transform(scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices)


def plan_topk_v2(seq_lens: Tensor, static_threshold: int = -1, *, out: Tensor | None = None) -> Tensor:
    """
    Preprocess the per-batch routing plan for :func:`topk_transform_paged_v2`.
    NOTE: every entry of ``seq_lens`` must be NON-NEGATIVE.

    :param static_threshold: If a batch item has `seq_len` > `static_threshold`,
                             prefer the cluster implementation.
                             Negative number means internal heuristic.
    """
    module = _module("topk_v2")
    bs = seq_lens.shape[0]
    metadata = seq_lens.new_empty(bs + 1, _PLAN_METADATA_INTS_PER_BATCH) if out is None else out
    module.topk_plan(seq_lens, metadata, static_threshold)
    return metadata


def topk_transform_paged_v2(
    scores: Tensor,
    seq_lens: Tensor,
    page_tables: Tensor | None,
    out_page_indices: Tensor,
    page_size: int,
    metadata: Tensor,
    out_raw_indices: Tensor | None = None,
) -> None:
    """Fused top-k + optional page-table transform (DeepSeek-V4 top-k v2 kernel).

    * ``page_tables=None`` -- ``out_page_indices`` receives the raw selected
      indices and no page table is read.
    * ``page_tables`` given -- ``out_page_indices`` receives the page-table
      transform of them.
    * Both outputs given -- ``out_page_indices`` receives the page-table
      transform and ``out_raw_indices`` receives the selected raw indices.

    NOTE: every entry of `seq_lens` must be NON-NEGATIVE, and `metadata` must
    come from :func:`plan_topk_v2` over the same `seq_lens` values.
    A length of 0 is the valid way to express "no tokens": the row takes the
    trivial path and the output is guaranteed to be all -1.
    """
    _module("topk_v2").topk_transform_paged(scores, seq_lens, page_tables, out_page_indices, page_size, metadata, out_raw_indices)
