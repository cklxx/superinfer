# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Router step 0 on one GPU: is the DSV4.1 router (gate GEMM + top-6) cold-bound?

Per-call times at M rows inside CUDA graph replays of COPIES calls (median of
SAMPLES replays, 128 MiB L2 flush before each replay, outside the timing):
  gate_cold    vLLM's ll_bf16_gemm cycling COPIES distinct [384, 5120] BF16 gates
               (COPIES x 3.93 MB > L2), so every call streams from HBM;
  gate_warm    the same call on one gate, L2-resident after the first call;
  topk         vLLM's dsv4_topk on FP32 logits;
  stock_*      gate + topk; fused_*  router.cu v2 (PDL off / on), cold and warm;
  *_spin/_read each call preceded by an attention stand-in on the main stream,
               a --sleep-us wall-clock spin (latency-bound, no HBM traffic) or one
               --read-mb read (HBM-bound), optionally while a side stream reads
               that call's gate into L2 (prefetch). raw_* are per call; the rest
               subtract the same graph without the gate ({spin,read}[_prefetch]
               _only). {stand-in}_prefetch_only - {stand-in}_only is what the
               prefetch costs the attention stand-in.
Random gate weights: timing does not depend on their values.
"""

import argparse
import ctypes
import json
import statistics
import subprocess
from pathlib import Path

EXPERTS, HIDDEN, TOPK, SCALE = 384, 5120, 6, 1.5
COPIES, SAMPLES = 48, 50
# Wall-clock spin (globaltimer): torch.cuda._sleep counts SM cycles, which
# stretch when the clock drops, so a cycle sleep is not a fixed stand-in.
SPIN = r"""
extern "C" __global__ void spin(long long ns) {
  long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}
extern "C" int launch_spin(long long ns, void* stream) {
  spin<<<1, 1, 0, (cudaStream_t)stream>>>(ns);
  return (int)cudaGetLastError();
}
"""


def build(build_dir):
    import torch

    major, minor = torch.cuda.get_device_capability()
    compiler = "/usr/local/cuda/bin/nvcc"
    build_dir.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).parents[1] / "kernels/moe_layer/router.cu"
    library = build_dir / "router.so"
    (build_dir / "spin.cu").write_text(SPIN)
    spin_src, spin_lib = build_dir / "spin.cu", build_dir / "spin.so"
    for src, lib_path in ((source, library), (spin_src, spin_lib)):
        subprocess.run(
            [compiler, "-std=c++17", "-O3", f"-arch=sm_{major}{minor}", "--shared"]
            + ["-Xcompiler=-fPIC", str(src), "-o", str(lib_path)],
            check=True,
            timeout=180,
        )
    spin = ctypes.CDLL(str(spin_lib))
    spin.launch_spin.argtypes = [ctypes.c_longlong, ctypes.c_void_p]
    spin.launch_spin.restype = ctypes.c_int
    lib = ctypes.CDLL(str(library))
    p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.router_scratch_bytes.restype = ctypes.c_size_t
    lib.launch_fused_router.argtypes = [p] * 5 + [i, ctypes.c_int64, f, i] + [p] * 3
    lib.launch_fused_router.argtypes += [i, p]
    lib.launch_fused_router.restype = i
    return lib, spin


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--rows", type=int, nargs="+", default=[6, 1])
    p.add_argument("--sleep-us", type=float, default=30.0)
    p.add_argument("--read-mb", type=int, default=120)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    import torch

    from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm
    from vllm.model_executor.layers.fused_moe.router.dsv4_topk import dsv4_topk

    lib, spin = build(args.build_dir)
    local = torch.cuda.get_device_capability() < (9, 0)
    if local:  # ll_bf16_gemm is SM90+: a torch stand-in, labeled LOCAL
        ll_bf16_gemm = lambda x, g: torch.mm(x, g.T).float()  # noqa: E731
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(20261030)
    gates = [
        (0.02 * torch.randn(EXPERTS, HIDDEN, device=dev, generator=gen)).bfloat16()
        for _ in range(COPIES)
    ]
    bias = 0.05 * torch.randn(EXPERTS, device=dev, generator=gen)
    scratch = torch.zeros(lib.router_scratch_bytes() // 4, device=dev)
    flush = torch.empty(128 * 1024**2, device=dev, dtype=torch.uint8)
    side = torch.cuda.Stream()
    sink = torch.empty(COPIES, device=dev)
    # HBM-bound attention stand-in: one read of READ_MB, ~30 us at H200 rates
    stream_buf = torch.ones(
        args.read_mb * 1024**2 // 2, device=dev, dtype=torch.bfloat16
    )
    read_out = torch.empty((), device=dev)
    sleep_ns = int(args.sleep_us * 1000)
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(True)
    keep = []
    stream = torch.cuda.current_stream

    def per_call(body):
        for _ in range(2):
            body()
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        keep.append(graph)
        samples = []
        for _ in range(SAMPLES):
            flush.zero_()
            start.record()
            graph.replay()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop) * 1000 / COPIES)
        return statistics.median(samples)

    result = {"copies": COPIES, "samples": SAMPLES, "sleep_us": args.sleep_us}
    result["read_mb"] = args.read_mb
    result["local_standin"] = local
    for m in args.rows:
        x = torch.randn(m, HIDDEN, device=dev, generator=gen).bfloat16()
        logits = torch.randn(m, EXPERTS, device=dev, generator=gen)
        w = torch.empty(m, TOPK, device=dev)
        i = torch.empty(m, TOPK, device=dev, dtype=torch.int32)
        keep.extend((x, logits, w, i))

        def gate(g, x=x):
            ll_bf16_gemm(x, g)

        def topk(_, logits=logits):
            dsv4_topk(logits, bias, torch.int32, SCALE)

        def stock(g, x=x):
            dsv4_topk(ll_bf16_gemm(x, g), bias, torch.int32, SCALE)

        def fused(g, pdl=0, x=x, m=m, w=w, i=i):
            status = lib.launch_fused_router(
                x.data_ptr(), g.data_ptr(), bias.data_ptr(), None, None, 0, 0,
                SCALE, m, scratch.data_ptr(), w.data_ptr(), i.data_ptr(),
                pdl, stream().cuda_stream,
            )  # fmt: skip
            assert status == 0, status

        def cold(call):
            return lambda: [call(g) for g in gates]

        def warm(call):
            return lambda: [call(gates[0]) for _ in gates]

        def with_sleep(call, prefetch, standin="spin"):
            def body():
                for k, g in enumerate(gates):
                    if prefetch:
                        side.wait_stream(stream())
                        with torch.cuda.stream(side):
                            torch.sum(g.view(-1), 0, dtype=torch.float32, out=sink[k])
                    if standin == "spin":
                        assert spin.launch_spin(sleep_ns, stream().cuda_stream) == 0
                    else:  # HBM-bound stand-in: contends with the prefetch
                        torch.sum(stream_buf, 0, dtype=torch.float32, out=read_out)
                    if prefetch:
                        stream().wait_stream(side)
                    if call is not None:
                        call(g)

            return body

        row = {
            "gate_cold": per_call(cold(gate)),
            "gate_warm": per_call(warm(gate)),
            "topk": per_call(cold(topk)),
            "stock_cold": per_call(cold(stock)),
            "stock_warm": per_call(warm(stock)),
            "fused_cold": per_call(cold(fused)),
            "fused_warm": per_call(warm(fused)),
            "fused_pdl_cold": per_call(cold(lambda g: fused(g, 1))),
            "fused_pdl_warm": per_call(warm(lambda g: fused(g, 1))),
        }
        for standin in ("spin", "read"):
            alone = per_call(with_sleep(None, False, standin))
            with_prefetch = per_call(with_sleep(None, True, standin))
            row[f"{standin}_only"] = alone
            row[f"{standin}_prefetch_only"] = with_prefetch
            raw = {
                f"raw_gate_cold_{standin}": per_call(with_sleep(gate, False, standin)),
                f"raw_stock_cold_{standin}": per_call(
                    with_sleep(stock, False, standin)
                ),
                f"raw_gate_prefetch_{standin}": per_call(
                    with_sleep(gate, True, standin)
                ),
                f"raw_stock_prefetch_{standin}": per_call(
                    with_sleep(stock, True, standin)
                ),
            }
            row.update(raw)
            for name, value in raw.items():
                base = with_prefetch if "prefetch" in name else alone
                row[name.removeprefix("raw_")] = value - base
        result[m] = row
        print(
            f"{'LOCAL' if local else 'MEASURED'}_ROUTER_STEP0_US rows={m} "
            + " ".join(f"{k}={v:.2f}" for k, v in row.items()),
            flush=True,
        )
    if args.output:
        args.output.write_text(json.dumps(result, indent=1))
    print("ROUTER_STEP0_DONE", flush=True)


if __name__ == "__main__":
    main()
