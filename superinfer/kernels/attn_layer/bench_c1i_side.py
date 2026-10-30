# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""C1i one-launch timing for another tree's back_half (measurement only).

The harness inputs come from this tree's check_back_half (``--ctx`` index
keys, 2048 candidate blocks a row from 16384 on); the kernel from ``tree``.

    python superinfer/kernels/attn_layer/bench_c1i_side.py TREE [CTX ...]
"""

import os
import sys
from pathlib import Path

tree = sys.argv[1]
sys.path.insert(0, tree)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_back_half as cb  # noqa: E402
import torch  # noqa: E402

from superinfer.kernels.attn_layer import back_half as bh  # noqa: E402

assert bh.__file__.startswith(os.path.abspath(tree)), bh.__file__
cb.bh = bh
dev = torch.device("cuda")
for ctx in [int(c) for c in sys.argv[2:]] or [2400, 39000, 75000]:
    inp = cb.make_inputs(6, 1, 2, dev, ctx)
    packed = (
        bh.pack_tiles(*bh.requant_exact(inp["wa"])),
        bh.pack_tiles(*bh.requant_exact(inp["wb"])),
    )
    fa = cb.front_args(cb.make_front(inp, 12, dev))
    ia = cb.index_args(cb.make_index(inp, 22, dev, ctx))
    out = torch.empty(6, bh.HIDDEN, dtype=torch.bfloat16, device=dev)
    args = cb.kernel_args(inp)[1:]

    def fn(args=args, packed=packed, out=out, fa=fa, ia=ia):
        bh.launch(None, *args, *packed, out, front=fa, index=ia)

    fn()
    torch.accelerator.synchronize()
    a = torch.randn(4096, 4096, device=dev)
    for _ in range(300):
        a @ a
    p10, p50, p90 = cb.time_graph(fn, cb.make_flush("memset", dev), 300)
    print(
        f"MEASURED {tree} ctx {ctx}: one launch with the indexer p10 {p10:.2f} "
        f"p50 {p50:.2f} p90 {p90:.2f} us ({torch.cuda.get_device_name()})"
    )
