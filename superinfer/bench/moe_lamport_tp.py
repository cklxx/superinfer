# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP4 H200 check and timing of the push / data-as-flag MoE TP sum.

Pushes go through a dedicated FlashInfer ``McastGPUBuffer`` multicast mapping.
Checks, at M = 1, 6 and 8 rows of 5120 BF16 over 1024 per-layer launches,
bitwise equality with vLLM's ``FlashInferAllReduce`` (mnnvl one-shot) and with
the FP32 rank-order sum; runs the in-launch reuse-guard stress and its
``no_reuse_guard`` mutant; and times per-layer launches, one multi-epoch launch
and FlashInfer as moe_peer_timing.py does. Requires
``moe_lamport_check.py --build-only --arch sm_90a`` artifacts.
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
load = runpy.run_path(str(Path(__file__).with_name("moe_lamport_check.py")))["load"]

HIDDEN = 5120
ROWS = (1, 6, 8)
CAPACITY = max(ROWS) * HIDDEN // 8  # 16-byte chunks per source slot.
POLLERS = 10  # One chunk per thread at 8 rows (512 threads per CTA).
SHORT, LONG, SAMPLES = 32, 288, 50
SENTINEL = -32768  # BF16 -0.0 as int16.
TIMEOUT_TICKS = 2_000_000_000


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
        raise ValueError("Requires four H200 GPUs")
    manifest = json.loads((args.build_dir / "manifest.json").read_text())
    if manifest["arch"] != "sm_90a":
        raise ValueError("Use the SM90a build")
    libraries = {}
    for name, record in manifest["variants"].items():
        if (
            hashlib.sha256(Path(record["library"]).read_bytes()).hexdigest()
            != (record["sha256"])
        ):
            raise ValueError(f"Artifact changed: {name}")
        libraries[name] = load(record["library"])
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    comm = TorchDistBackend(group=dist.group.WORLD)
    flush = torch.empty(128 * 1024**2, device=device, dtype=torch.uint8)
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    lamport_bytes = 3 * 4 * CAPACITY * 16
    keepalive = []

    import vllm.distributed.device_communicators.flashinfer_all_reduce as fiar

    ar = fiar.FlashInferAllReduce(dist.group.WORLD, device)
    probe = torch.zeros(max(ROWS), HIDDEN, device=device, dtype=torch.bfloat16)
    if not ar.should_use_fi_ar(probe) or fiar._fi_ar_workspace.backend != "mnnvl":
        raise RuntimeError("vLLM did not select the FlashInfer mnnvl one-shot path")

    def workspace(name):
        """Fresh dedicated multicast workspace and a launch closure."""
        owner = McastGPUBuffer(lamport_bytes + 64, 4, rank, device, comm)
        local_ptr, mcast_ptr = owner.get_unicast_ptr(rank), owner.get_multicast_ptr()
        if not mcast_ptr:
            raise RuntimeError("No multicast mapping")
        local = create_tensor_from_cuda_memory(
            local_ptr, ((lamport_bytes + 64) // 2,), torch.int16, local_rank
        )
        local[: lamport_bytes // 2].fill_(SENTINEL)
        local[lamport_bytes // 2 :].zero_()
        gate_ptr = owner.get_unicast_ptr(0) + lamport_bytes
        state = torch.zeros(3, device=device, dtype=torch.uint64)
        error = torch.zeros(1, device=device, dtype=torch.int32)
        torch.accelerator.synchronize()
        dist.barrier()
        keepalive.extend((owner, local, state, error))

        def launch(inputs, outputs, lengths, steps, stress=False):
            status = libraries[name].launch_lamport_sum(
                inputs.data_ptr(), outputs.data_ptr(), lengths.data_ptr(),
                local_ptr, mcast_ptr, None, state.data_ptr(), error.data_ptr(),
                gate_ptr, rank, CAPACITY, POLLERS, steps, int(stress),
                TIMEOUT_TICKS, torch.cuda.current_stream().cuda_stream,
            )  # fmt: skip
            if status:
                raise RuntimeError(f"CUDA launch error {status}")

        return launch, state, error

    def codes(error):
        gathered = [None] * 4
        dist.all_gather_object(gathered, error.item())
        return gathered

    # 1. Per-layer launches, bitwise against FlashInfer and the rank-order sum.
    steps, replays = 16, 64
    launch, state, error = workspace("reference")
    inputs = torch.empty(steps, CAPACITY * 8, device=device, dtype=torch.bfloat16)
    outputs = torch.full_like(inputs, float("nan"))
    lengths = torch.zeros(steps, device=device, dtype=torch.int32)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for s in range(steps):
            launch(inputs[s], outputs[s], lengths[s:], 1)
    keepalive.append(graph)
    generator = torch.Generator(device=device).manual_seed(20261029)
    for replay in range(replays):
        rows = [ROWS[(s + replay) % 3] for s in range(steps)]
        lengths.copy_(torch.tensor(rows) * (HIDDEN // 8))
        everyone = torch.randn(
            4, steps, CAPACITY * 8, device=device, dtype=torch.bfloat16,
            generator=generator,
        )  # fmt: skip
        everyone[:, :, 0] = torch.tensor([2**26, 1, -(2**26), 3 + replay % 5])[:, None]
        everyone[:, :, 1] = -0.0
        inputs.copy_(everyone[rank])
        expected = torch.zeros(steps, CAPACITY * 8, device=device)
        for peer in range(4):
            expected.add_(everyone[peer].float())
        expected = expected.bfloat16().view(torch.int16)
        outputs.fill_(float("nan"))
        graph.replay()
        torch.accelerator.synchronize()
        assert codes(error) == [0] * 4, f"Timeout in replay {replay}"
        for s, m in enumerate(rows):
            n = m * HIDDEN
            ours = outputs[s, :n].view(torch.int16)
            stock = ar.all_reduce(inputs[s, :n].view(m, HIDDEN)).view(-1)
            assert torch.equal(ours, expected[s, :n]), f"rank order {replay} {s}"
            assert torch.equal(ours, stock.view(torch.int16)), f"stock {replay} {s}"
            assert outputs[s, n:].isnan().all()
    assert state[0].item() == steps * replays
    dist.barrier()
    if rank == 0:
        print(
            f"LAMPORT_TP_BITWISE_PASS epochs={steps * replays} rows=1,6,8 "
            "epochs_per_launch=1 vs_flashinfer=bitwise vs_rank_order=bitwise",
            flush=True,
        )

    # 2. In-launch reuse guard on real multicast: the mutant must fail on data.
    mutant = {}
    for name in ("reference", "no_reuse_guard"):
        launch, _, error = workspace(name)
        inputs = torch.empty(4, CAPACITY * 8, device=device, dtype=torch.bfloat16)
        for step in range(4):
            inputs[step] = 16 * (step + 1) + rank
        outputs = torch.full_like(inputs, float("nan"))
        lengths = torch.full((4,), HIDDEN // 8, device=device, dtype=torch.int32)
        keepalive.extend((inputs, outputs, lengths))
        torch.accelerator.synchronize()
        dist.barrier()
        launch(inputs, outputs, lengths, 4, stress=True)
        torch.accelerator.synchronize()
        assert codes(error) == [0] * 4, f"Stress must test data: {name}"
        correct = all(
            torch.equal(outputs[s, :HIDDEN], torch.full_like(outputs[s, :HIDDEN], v))
            for s, v in enumerate((70, 134, 198, 262))
        )
        results = [None] * 4
        dist.all_gather_object(results, (correct, outputs[3, 0].item()))
        mutant[name] = results
        if name == "reference":
            assert all(c for c, _ in results), f"Reference failed: {results}"
            if rank == 0:
                print("LAMPORT_TP_REUSE_GUARD_PASS", flush=True)
        else:
            assert not results[0][0], f"Mutant not caught: {results}"
            if rank == 0:
                print(
                    "MUTANT_DATA_FAIL_EXPECTED: no_reuse_guard "
                    f"rank0_epoch4={results[0][1]}",
                    flush=True,
                )

    # 3. Timing, the same way as moe_peer_timing.py.
    def time_graph(graph):
        for _ in range(3):
            graph.replay()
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

    timing = {}
    for m in ROWS:
        n = m * HIDDEN
        inputs = torch.full(
            (LONG, CAPACITY * 8), rank + 1, device=device, dtype=torch.bfloat16
        )
        outputs = torch.full_like(inputs, float("nan"))
        lengths = torch.full((LONG,), n // 8, device=device, dtype=torch.int32)
        x = inputs[0, :n].view(m, HIDDEN)
        keepalive.extend((inputs, outputs, lengths))
        launch, _, error = workspace("reference")
        variants = {}
        for count in (SHORT, LONG):
            graphs = {
                "per_launch": torch.cuda.CUDAGraph(),
                "in_launch": torch.cuda.CUDAGraph(),
                "flashinfer": torch.cuda.CUDAGraph(),
            }
            with torch.cuda.graph(graphs["per_launch"]):
                for s in range(count):
                    launch(inputs[s], outputs[s], lengths[s:], 1)
            with torch.cuda.graph(graphs["in_launch"]):
                launch(inputs, outputs, lengths, count)
            for _ in range(3):
                ar.all_reduce(x)
            with torch.cuda.graph(graphs["flashinfer"]):
                ys = [ar.all_reduce(x) for _ in range(count)]
            keepalive.extend((graphs, ys))
            for key, g in graphs.items():
                variants.setdefault(key, {})[count] = time_graph(g)
            torch.accelerator.synchronize()
            assert codes(error) == [0] * 4
            assert torch.equal(
                outputs[:count, :n], torch.full_like(outputs[:count, :n], 10)
            )
            assert torch.equal(ys[-1], torch.full_like(ys[-1], 10))
        timing[m] = {}
        for key, results in variants.items():
            per_epoch = (
                results[LONG]["slowest_median_us"] - results[SHORT]["slowest_median_us"]
            ) / (LONG - SHORT)
            timing[m][key] = {"per_epoch_us": per_epoch, **results}
            if rank == 0:
                print(
                    f"MEASURED_LAMPORT_TIMING rows={m} {key} "
                    f"per_epoch_us={per_epoch:.3f} "
                    f"T{SHORT}_us={results[SHORT]['slowest_median_us']:.3f} "
                    f"T{LONG}_us={results[LONG]['slowest_median_us']:.3f}",
                    flush=True,
                )

    if rank == 0:
        report = {
            "status": "LAMPORT_TP_PASS",
            "measurement": "MEASURED",
            "device": props.name,
            "allocator": "FlashInfer McastGPUBuffer multicast push, local polls",
            "bitwise_epochs": steps * replays,
            "rows": ROWS,
            "stress": mutant,
            "method": f"slowest-rank median (T{LONG}-T{SHORT})/{LONG - SHORT}, "
            f"{SAMPLES} samples, 128 MiB L2 flush outside timing",
            "timing": timing,
            "pollers": POLLERS,
            "manifest": manifest,
        }
        with args.output.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print(f"LAMPORT_TP_PASS source={args.output}", flush=True)
    dist.barrier()
    fiar.destroy_fi_ar_workspace()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
