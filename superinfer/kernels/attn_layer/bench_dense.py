# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""M2: dense logits + grid top 512 (``indexer.launch_dense``) of a tree.

The cases come from this tree's check_indexer (6 rows, one request); the
kernel from ``tree``. Graph replays, memset flush, measurement only.

    python superinfer/kernels/attn_layer/bench_dense.py TREE [L ...]
"""

import os
import sys
from pathlib import Path

tree = sys.argv[1]
sys.path.insert(0, tree)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_back_half as cb  # noqa: E402
import check_indexer as ci  # noqa: E402
import torch  # noqa: E402

from superinfer.kernels.attn_layer import indexer  # noqa: E402

assert indexer.__file__.startswith(os.path.abspath(tree)), indexer.__file__
dev = torch.device("cuda")
flush = cb.make_flush("memset", dev)
gen = torch.Generator().manual_seed(0)
lens = [int(x) for x in sys.argv[2:]] or [16_384, 65_536, 94_000, 150_000, 188_000]
for n in lens:
    c = ci.make_case([n], 6, True, gen, dev, dense=True)

    def m2(c=c, n=n):
        indexer.launch_dense(
            c["q"], c["w"], c["cache"], c["bt"], c["lens"], n, c["out"]
        )

    m2()
    torch.accelerator.synchronize()
    a = torch.randn(4096, 4096, device=dev)
    for _ in range(300):
        a @ a
    p10, p50, p90 = cb.time_graph(m2, flush, 200)
    what = "S2 only" if os.environ.get("SUPERINFER_INDEXER_NO_SELECT") else "S2+S3"
    print(
        f"MEASURED {tree} M2 dense {what}, {n} positions: p10 {p10:.2f} p50 {p50:.2f} "
        f"p90 {p90:.2f} us ({torch.cuda.get_device_name()})",
        flush=True,
    )
    del c
