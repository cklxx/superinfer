# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Four-process H200 peer proof using dedicated FlashInfer CUDA-VMM buffers.

Requires node_check.sh PASS and build_peer_check.py artifacts. This does not
borrow the serving communicator's workspace or claim a complete MoE kernel.
"""

import argparse
import ctypes
import hashlib
import json
import os
import statistics
from datetime import timedelta
from pathlib import Path


def load_library(path):
    library = ctypes.CDLL(str(path))
    library.check_peer_atomics.argtypes = [ctypes.c_int, ctypes.c_int]
    library.check_peer_atomics.restype = ctypes.c_int
    library.launch_peer_physical.argtypes = (
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        + [ctypes.c_int] * 5
        + [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]
    )
    library.launch_peer_physical.restype = ctypes.c_int
    library.launch_peer_probe.argtypes = [ctypes.c_void_p, ctypes.c_int] + [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    library.launch_peer_probe.restype = ctypes.c_int
    return library


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a fresh output path")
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
        raise ValueError("Physical proof requires four H200 GPUs")
    manifest = json.loads((args.build_dir / "manifest.json").read_text())
    if manifest["arch"] != "sm_90a":
        raise ValueError("Physical proof requires the SM90a build")
    libraries = {}
    for name, record in manifest["variants"].items():
        for kind in ("library", "ptx"):
            if (
                hashlib.sha256(Path(record[kind]).read_bytes()).hexdigest()
                != record[kind + "_sha256"]
            ):
                raise ValueError(f"Artifact changed: {name} {kind}")
        if name != "no_release_fence":
            libraries[name] = load_library(record["library"])
    ptx = Path(manifest["variants"]["no_release_fence"]["ptx"]).read_text()
    if all(s in ptx for s in ("ld.acquire.sys", "st.release.sys", "membar.sys")):
        raise ValueError("Publication mutant was not structurally rejected")
    for peer in range(4):
        if (
            peer != local_rank
            and libraries["reference"].check_peer_atomics(local_rank, peer) != 1
        ):
            raise RuntimeError(f"Native peer atomics unsupported: {local_rank}->{peer}")
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    comm = TorchDistBackend(group=dist.group.WORLD)
    keepalive = []

    def prepare(name, elements, steps, stress=False, suppress_ack_rank=-1):
        metadata = (4 * elements + 7) & ~7
        owner = McastGPUBuffer(metadata + 48, 4, rank, device, comm)
        keepalive.append(owner)
        bases = (ctypes.c_void_p * 4)(*(owner.get_unicast_ptr(i) for i in range(4)))
        local = create_tensor_from_cuda_memory(
            owner.get_unicast_ptr(rank), (metadata + 48,), torch.uint8, local_rank
        )
        local.zero_()
        torch.accelerator.synchronize()
        dist.barrier()
        inputs = torch.empty(steps, elements, device=device, dtype=torch.bfloat16)
        outputs = torch.full_like(inputs, float("nan"))
        epochs = torch.zeros(1, device=device, dtype=torch.uint64)
        flags = local[metadata:].view(torch.uint64)
        errors = local[metadata + 40 : metadata + 44].view(torch.int32)
        library = libraries[name]

        def call():
            status = library.launch_peer_physical(
                inputs.data_ptr(),
                outputs.data_ptr(),
                bases,
                epochs.data_ptr(),
                rank,
                elements,
                steps,
                int(stress),
                suppress_ack_rank,
                2_000_000_000,
                None,
                torch.cuda.current_stream().cuda_stream,
            )
            if status:
                raise RuntimeError(f"CUDA launch error {status}")

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        # Keep allocation, pointer table and graph buffers together for lifetime.
        keepalive.extend((bases, local, inputs, outputs, epochs, graph))
        return inputs, outputs, epochs, flags, errors, graph

    records = []
    for elements in (5120, 48 * 5120):
        inputs, outputs, epochs, flags, errors, graph = prepare(
            "reference", elements, 16
        )
        generator = torch.Generator(device=device).manual_seed(20261029)
        for replay in range(64):
            all_inputs = torch.randn(
                16,
                4,
                elements,
                device=device,
                dtype=torch.bfloat16,
                generator=generator,
            )
            all_inputs[:, 0, 0] = 2**26
            all_inputs[:, 1, 0] = 1
            all_inputs[:, 2, 0] = -(2**26)
            all_inputs[:, 3, 0] = 3 + replay % 5
            inputs.copy_(all_inputs[:, rank])
            expected = torch.zeros(16, elements, device=device)
            for peer in range(4):
                expected.add_(all_inputs[:, peer].float())
            expected = expected.bfloat16()
            outputs.fill_(float("nan"))
            graph.replay()
            torch.accelerator.synchronize()
            assert errors.item() == 0, f"Protocol timeout on rank {rank}"
            torch.testing.assert_close(outputs, expected, atol=0, rtol=0)
            assert epochs.item() == (replay + 1) * 16
            assert flags[2].item() == epochs.item()
        dist.barrier()
        if rank == 0:
            print(
                f"PHYSICAL_GRAPH_PASS elements={elements} "
                "epochs=1024 rank_order=bitwise",
                flush=True,
            )
        records.append({"elements": elements, "epochs": 1024, "bitwise": True})

    for name in ("reference", "skip_reuse"):
        inputs, outputs, _, _, errors, graph = prepare(name, 5120, 3, stress=True)
        for step in range(3):
            inputs[step].fill_(16 * (step + 1) + rank)
        graph.replay()
        torch.accelerator.synchronize()
        assert errors.item() == 0, "Stress case must test data, not timeout"
        matches = torch.equal(outputs[0], torch.full_like(outputs[0], 70))
        assert matches == (name == "reference"), f"Reuse hazard control failed: {name}"
        dist.barrier()
        if rank == 0:
            print(
                "REUSE_HAZARD_PASS"
                if matches
                else "MUTANT_DATA_FAIL_EXPECTED: skip_reuse",
                flush=True,
            )

    inputs, _, _, _, errors, graph = prepare("reference", 5120, 4, suppress_ack_rank=0)
    inputs.fill_(rank + 1)
    graph.replay()
    torch.accelerator.synchronize()
    codes = [None] * 4
    dist.all_gather_object(codes, errors.item())
    assert any(code & 1 for code in codes), f"Withheld ack did not block reuse: {codes}"
    if rank == 0:
        print("WITHHELD_ACK_PASS: parity reuse blocked", flush=True)
        print(
            "MUTANT_FLAGGED: no_release_fence rejected by compiled PTX contract",
            flush=True,
        )

    inputs, outputs, epochs, _, errors, graph = prepare("reference", 5120, 1)
    inputs.fill_(rank + 1)
    for _ in range(10):
        graph.replay()
    torch.accelerator.synchronize()
    assert errors.item() == 0
    flush = torch.empty(128 * 1024**2, device=device, dtype=torch.uint8)
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = []
    for _ in range(100):
        dist.barrier()
        flush.zero_()
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000)
    assert errors.item() == 0 and epochs.item() == 110
    torch.testing.assert_close(outputs, torch.full_like(outputs, 10), rtol=0, atol=0)
    gathered = [None] * 4
    dist.all_gather_object(gathered, samples)
    if rank == 0:
        slowest = [max(rank_times[i] for rank_times in gathered) for i in range(100)]
        report = {
            "status": "PHYSICAL_PEER_PASS",
            "device": props.name,
            "allocator": "FlashInfer McastGPUBuffer / SymmDeviceMemory CUDA VMM",
            "transport": "unicast peer reads, no multicast arithmetic",
            "graph_cases": records,
            "reuse_mutant_data_failure": True,
            "release_fence_mutant": "structurally flagged; not executed",
            "withheld_ack": codes,
            "measurement": "MEASURED",
            "timing_boundary": "one 5120-element BF16 epoch, producer+consumer CTAs",
            "cold_l2_flush_bytes": flush.numel(),
            "rank_samples_us": gathered,
            "slowest_rank_median_us": statistics.median(slowest),
            "slowest_rank_p95_us": sorted(slowest)[94],
            "manifest": manifest,
        }
        with args.output.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print(
            f"MEASURED_PEER_5120 median_us={report['slowest_rank_median_us']:.3f} "
            f"p95_us={report['slowest_rank_p95_us']:.3f} source={args.output}",
            flush=True,
        )
        print("PHYSICAL_PEER_PASS", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
