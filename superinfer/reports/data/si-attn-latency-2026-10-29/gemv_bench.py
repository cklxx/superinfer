import os
import sys
import tempfile
from pathlib import Path

import torch
from torch.utils.cpp_extension import load
K = int(sys.argv[1]); W = int(sys.argv[4])
os.makedirs(os.path.join(tempfile.gettempdir(), f"gemv_b{K}w{W}"), exist_ok=True)
ext = load(name=f"gemv_k{K}w{W}", sources=[str(Path(__file__).with_name("gemv_bench.cu"))],
           build_directory=os.path.join(tempfile.gettempdir(), f"gemv_b{K}w{W}"),
           extra_cuda_cflags=["-O3", f"-DKK={K}", f"-DWARPS={W}", "-gencode=arch=compute_89,code=sm_89"])
dev = "cuda"
tile = torch.randint(0, 120, (16 * K + 16 * K // 32,), dtype=torch.uint8, device=dev)
act = torch.randn(8, K, device=dev).to(torch.bfloat16)
props = torch.cuda.get_device_properties(0)
mult = int(sys.argv[2]) if len(sys.argv) > 2 else 1
var = int(sys.argv[3]) if len(sys.argv) > 3 else 0
reps, blocks = 200, props.multi_processor_count * mult
act = (act if var == 0 else act.float().half()).view(torch.int16)
out = torch.zeros(blocks * 128, device=dev)
cyc = torch.zeros(blocks * reps, dtype=torch.int64, device=dev)
ext.run(var, tile, act, out, cyc, reps, blocks); torch.accelerator.synchronize()
c = cyc.view(blocks, reps)[:, 10:].float()
print(f"K {K} warps {W} ctas/SM {mult} var {var}: median {c.median().item():.0f} cycles/tile (p10 {c.quantile(0.1).item():.0f}, p90 {c.quantile(0.9).item():.0f}) groups/warp {K//256}")
