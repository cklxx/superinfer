# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-epoch 5120-element BF16 peer-reduction time vs vLLM's FlashInfer one-shot.

Both sides are timed the same way: a CUDA graph of N back-to-back reductions
(our protocol: one persistent launch running N epochs; FlashInfer: N
``FlashInferAllReduce.all_reduce`` calls). The per-epoch time is
``(T(288) - T(32)) / 256`` from slowest-rank medians, which cancels launch and
cross-process start skew. Requires build_peer_check.py SM90a artifacts.
"""

import argparse
import hashlib
import json
import os
import runpy
import statistics
from datetime import timedelta
from pathlib import Path

# Run with python -I, which drops the script directory from sys.path.
load_library = runpy.run_path(
    str(Path(__file__).with_name("moe_peer_physical_check.py"))
)["load_library"]

ELEMENTS = 5120
SHORT, LONG = 32, 288
SAMPLES = 50
PROBE_ITERS = 1000


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a fresh output path")
    import ctypes

    import torch
    import torch.distributed as dist
    from flashinfer.comm.comm_backend import TorchDistBackend
    from flashinfer.comm.mnnvl import McastGPUBuffer, create_tensor_from_cuda_memory

    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 4:
        raise ValueError("Launch exactly four processes")
    torch.accelerator.set_device_index(local_rank)
    device = torch.device("cuda", local_rank)
    props = torch.cuda.get_device_properties(device)
    if props.major != 9 or props.minor != 0 or "H200" not in props.name:
        raise ValueError("Timing requires four H200 GPUs")
    manifest = json.loads((args.build_dir / "manifest.json").read_text())
    record = manifest["variants"]["reference"]
    if manifest["arch"] != "sm_90a" or (
        hashlib.sha256(Path(record["library"]).read_bytes()).hexdigest()
        != record["library_sha256"]
    ):
        raise ValueError("Use the unchanged SM90a reference build")
    library = load_library(record["library"])
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    flush = torch.empty(128 * 1024**2, device=device, dtype=torch.uint8)
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def time_graph(graph):
        samples = []
        for _ in range(SAMPLES):
            dist.barrier()
            flush.zero_()
            start.record()
            graph.replay()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop) * 1000)
        gathered = [None] * 4
        dist.all_gather_object(gathered, samples)
        slowest = [max(r[i] for r in gathered) for i in range(SAMPLES)]
        return {
            "rank_samples_us": gathered,
            "slowest_median_us": statistics.median(slowest),
        }

    def summarize(name, short, long):
        per_epoch = (long["slowest_median_us"] - short["slowest_median_us"]) / (
            LONG - SHORT
        )
        if rank == 0:
            print(
                f"MEASURED_{name} per_epoch_us={per_epoch:.3f} "
                f"T{SHORT}_us={short['slowest_median_us']:.3f} "
                f"T{LONG}_us={long['slowest_median_us']:.3f}",
                flush=True,
            )
        return {"per_epoch_us": per_epoch, f"T{SHORT}": short, f"T{LONG}": long}

    comm = TorchDistBackend(group=dist.group.WORLD)
    metadata = (4 * ELEMENTS + 7) & ~7
    keepalive = []

    def peer_graph(steps, stamped=False):
        owner = McastGPUBuffer(metadata + 48, 4, rank, device, comm)
        bases = (ctypes.c_void_p * 4)(*(owner.get_unicast_ptr(i) for i in range(4)))
        local = create_tensor_from_cuda_memory(
            owner.get_unicast_ptr(rank), (metadata + 48,), torch.uint8, local_rank
        )
        local.zero_()
        torch.accelerator.synchronize()
        dist.barrier()
        inputs = torch.full(
            (steps, ELEMENTS), rank + 1, device=device, dtype=torch.bfloat16
        )
        outputs = torch.full_like(inputs, float("nan"))
        epochs = torch.zeros(1, device=device, dtype=torch.uint64)
        stamps = torch.zeros(2 * steps * 5 + 8, device=device, dtype=torch.uint64)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            status = library.launch_peer_physical(
                inputs.data_ptr(), outputs.data_ptr(), bases, epochs.data_ptr(),
                rank, ELEMENTS, steps, 0, -1, 2_000_000_000,
                stamps.data_ptr() if stamped else None,
                torch.cuda.current_stream().cuda_stream,
            )  # fmt: skip
        if status:
            raise RuntimeError(f"CUDA launch error {status}")
        keepalive.extend((owner, bases, local, inputs, epochs, stamps))
        for _ in range(3):
            graph.replay()
        if stamped:
            dist.barrier()
            graph.replay()
            result = phases(stamps.cpu().tolist(), steps)
            result |= probe(owner)
        else:
            result = time_graph(graph)
        torch.accelerator.synchronize()
        replays = 4 if stamped else 3 + SAMPLES
        error = local[metadata + 40 : metadata + 44].view(torch.int32).item()
        assert error == 0 and epochs.item() == replays * steps
        assert torch.equal(outputs, torch.full_like(outputs, 10))
        return result

    def phases(raw, steps):
        # Ticks to us from this block's own clock64/globaltimer span.
        tail = raw[2 * steps * 5 :]
        out = {}
        for block, names in (
            (0, ("reuse_wait", "copy", "fence_publish")),
            (1, ("ready_wait", "reduce", "ack")),
        ):
            clk0, ns0, clk1, ns1 = tail[4 * block : 4 * block + 4]
            us_per_tick = (ns1 - ns0) / (clk1 - clk0) / 1000
            rows = [raw[(block * steps + s) * 5 :][:5] for s in range(8, steps)]
            cycle = [b[0] - a[0] for a, b in zip(rows, rows[1:])]
            for i, name in enumerate(names):
                out[name] = statistics.median(r[i + 1] - r[i] for r in rows)
                out[name] *= us_per_tick
            out[("producer" if block == 0 else "consumer") + "_cycle"] = (
                statistics.median(cycle) * us_per_tick
            )
            out[names[0] + "_polls"] = statistics.median(r[4] for r in rows)
        return out

    def probe(owner):
        result = {}
        for target in ("local", "peer"):
            peer = rank if target == "local" else (rank + 1) % 4
            out = torch.zeros(6, device=device, dtype=torch.uint64)
            torch.accelerator.synchronize()
            dist.barrier()
            status = library.launch_peer_probe(
                owner.get_unicast_ptr(peer), ELEMENTS, PROBE_ITERS, out.data_ptr(),
                torch.cuda.current_stream().cuda_stream,
            )  # fmt: skip
            if status:
                raise RuntimeError(f"CUDA probe error {status}")
            ticks = out.cpu().tolist()
            us_per_tick = ticks[4] / ticks[5] / 1000
            for i, name in enumerate(("load16_dep", "acquire64", "fence_sys")):
                result[f"{target}_{name}"] = ticks[i] * us_per_tick / PROBE_ITERS
        return result

    peer = summarize("PEER_PROTOCOL_5120", peer_graph(SHORT), peer_graph(LONG))
    stamped = [None] * 4
    dist.all_gather_object(stamped, peer_graph(LONG, stamped=True))
    peer["stamps_us_per_rank"] = stamped
    if rank == 0:
        for key in stamped[0]:
            values = " ".join(f"{s[key]:.3f}" for s in stamped)
            print(f"MEASURED_STAMP {key} ranks0-3=[{values}]", flush=True)

    import vllm.distributed.device_communicators.flashinfer_all_reduce as fiar

    ar = fiar.FlashInferAllReduce(dist.group.WORLD, device)
    x = torch.full((1, ELEMENTS), rank + 1, device=device, dtype=torch.bfloat16)
    if not ar.should_use_fi_ar(x) or fiar._fi_ar_workspace.backend != "mnnvl":
        raise RuntimeError("vLLM did not select the FlashInfer mnnvl one-shot path")

    def fi_graph(calls):
        for _ in range(3):
            ar.all_reduce(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ys = [ar.all_reduce(x) for _ in range(calls)]
        keepalive.extend((graph, ys))
        for _ in range(3):
            graph.replay()
        result = time_graph(graph)
        torch.accelerator.synchronize()
        assert all(torch.equal(y, torch.full_like(y, 10)) for y in (ys[0], ys[-1]))
        return result

    flashinfer = summarize("FLASHINFER_ONESHOT_5120", fi_graph(SHORT), fi_graph(LONG))
    if rank == 0:
        report = {
            "status": "PEER_TIMING_PASS",
            "measurement": "MEASURED",
            "device": props.name,
            "elements": ELEMENTS,
            "dtype": "bfloat16",
            "method": f"slowest-rank median (T{LONG}-T{SHORT})/{LONG - SHORT}, "
            f"{SAMPLES} samples, 128 MiB L2 flush outside timing",
            "peer_protocol": peer,
            "flashinfer_oneshot": {
                "backend": fiar._fi_ar_workspace.backend,
                "call": "vLLM FlashInferAllReduce.all_reduce (kAllReduce, PDL)",
                **flashinfer,
            },
            "manifest": manifest,
        }
        with args.output.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print(f"PEER_TIMING_PASS source={args.output}", flush=True)
    dist.barrier()
    fiar.destroy_fi_ar_workspace()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
