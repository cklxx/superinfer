# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU check of the push / data-as-flag TP sum and its reuse guard.

Builds lamport_sum.cu and a mutant without the in-launch reuse guard, then runs
four simulated ranks as four streams on one GPU, both one epoch per launch and
16 epochs per launch. It proves neither peer transport nor H200 behavior.
``--build-only --arch sm_90a`` prepares the H200 job's libraries.
"""

import argparse
import ctypes
import hashlib
import json
import subprocess
from pathlib import Path

GUARD = "    if (step + 1 < steps) reuse_guard(grid);\n"
SENTINEL = -32768  # BF16 -0.0 as int16.


def build(build_dir, arch):
    compiler = "/usr/local/cuda/bin/nvcc"
    version = subprocess.check_output([compiler, "--version"], text=True)
    if "release 13.0" not in version:
        raise RuntimeError("Use the pinned image CUDA 13.0 compiler")
    build_dir.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).parents[1]
    source = (root / "kernels/moe_layer/lamport_sum.cu").read_text()
    if source.count(GUARD) != 1:
        raise RuntimeError("Reuse guard call not found exactly once")
    manifest = {"arch": arch, "compiler": version, "variants": {}}
    for name, text in (
        ("reference", source),
        ("no_reuse_guard", source.replace(GUARD, "")),
    ):
        kernel = build_dir / f"{name}.cu"
        kernel.write_text(text)
        library = build_dir / f"{name}.so"
        subprocess.run(
            [compiler, "-std=c++17", "-O3", f"-arch={arch}", "--shared"]
            + ["-Xcompiler=-fPIC", str(kernel), "-o", str(library)],
            check=True,
            timeout=120,
        )
        manifest["variants"][name] = {
            "library": str(library.resolve()),
            "sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        }
    (build_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load(path):
    library = ctypes.CDLL(str(path))
    library.launch_lamport_sum.argtypes = (
        [ctypes.c_void_p] * 5
        + [ctypes.POINTER(ctypes.c_void_p)]
        + [ctypes.c_void_p] * 3
        + [ctypes.c_int] * 5
        + [ctypes.c_uint64, ctypes.c_void_p]
    )
    library.launch_lamport_sum.restype = ctypes.c_int
    return library


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--arch", help="Default: the local GPU's")
    p.add_argument("--build-only", action="store_true")
    args = p.parse_args()
    if args.build_only:
        if not args.arch:
            p.error("--build-only needs --arch")
        build(args.build_dir, args.arch)
        print(f"LAMPORT_BUILD_PASS arch={args.arch}", flush=True)
        return
    import torch

    major, minor = torch.cuda.get_device_capability()
    manifest = build(args.build_dir, args.arch or f"sm_{major}{minor}")
    libraries = {k: load(v["library"]) for k, v in manifest["variants"].items()}

    def ranks(name, elements, steps, stress=False):
        """Fresh workspace, per-rank tensors and a launch closure."""
        capacity = elements // 8
        arenas = [
            torch.full((3 * 4 * elements,), SENTINEL, device="cuda", dtype=torch.int16)
            for _ in range(4)
        ]
        bases = (ctypes.c_void_p * 4)(*(a.data_ptr() for a in arenas))
        inputs = torch.empty(4, steps, elements, device="cuda", dtype=torch.bfloat16)
        outputs = torch.full_like(inputs, float("nan"))
        lengths = torch.full((steps,), capacity, device="cuda", dtype=torch.int32)
        state = torch.zeros(4, 3, device="cuda", dtype=torch.uint64)
        errors = torch.zeros(4, device="cuda", dtype=torch.int32)
        gate = torch.zeros(1, device="cuda", dtype=torch.uint64)
        streams = [torch.cuda.Stream() for _ in range(4)]

        def launch(rank, first=0, count=steps):
            status = libraries[name].launch_lamport_sum(
                inputs[rank, first].data_ptr(), outputs[rank, first].data_ptr(),
                lengths[first:].data_ptr(), arenas[rank].data_ptr(), None, bases,
                state[rank].data_ptr(), errors[rank : rank + 1].data_ptr(),
                gate.data_ptr(), rank, capacity, 2, count, int(stress),
                2_000_000_000, streams[rank].cuda_stream,
            )  # fmt: skip
            if status:
                raise RuntimeError(f"CUDA launch error {status}")

        return arenas, inputs, outputs, lengths, state, errors, streams, launch

    for elements, per_launch in ((5120, 16), (5120, 1), (48 * 5120, 16)):
        steps, replays = 16, 64
        arenas, inputs, outputs, lengths, state, errors, streams, launch = ranks(
            "reference", elements, steps
        )
        graphs = []
        for rank in range(4):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=streams[rank]):
                for first in range(0, steps, per_launch):
                    launch(rank, first, per_launch)
            graphs.append(graph)
        capacity = elements // 8
        generator = torch.Generator(device="cuda").manual_seed(20261029)
        for replay in range(replays):
            inputs.copy_(
                torch.randn(
                    inputs.shape,
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
            )
            inputs[:, :, 0] = torch.tensor([2**26, 1, -(2**26), 3 + replay % 5])[
                :, None
            ]
            inputs[:, :, 1] = -0.0
            # Shrinking and growing lengths exercise clearing the previous size.
            lengths.copy_(
                torch.tensor(
                    [capacity, capacity // 3, 1, capacity - 1] * (steps // 4)
                ).roll(replay % 4)
            )
            expected = torch.zeros(steps, elements, device="cuda")
            for rank in range(4):
                expected.add_(inputs[rank].float())
            expected = expected.bfloat16()
            outputs.fill_(float("nan"))
            torch.accelerator.synchronize()
            for rank in range(4):
                with torch.cuda.stream(streams[rank]):
                    graphs[rank].replay()
            torch.accelerator.synchronize()
            assert errors.sum().item() == 0, f"Timeout: {errors.tolist()}"
            for step, length in enumerate(lengths.tolist()):
                written = outputs[:, step, : 8 * length]
                assert torch.equal(
                    written.view(torch.int16),
                    expected[step, : 8 * length].expand_as(written).view(torch.int16),
                ), f"Mismatch replay {replay} step {step}"
                assert outputs[:, step, 8 * length :].isnan().all()
            assert (state[:, 0] == (replay + 1) * steps).all()
        print(
            f"LAMPORT_GRAPH_PASS elements={elements} epochs={steps * replays} "
            f"epochs_per_launch={per_launch} rank_order=bitwise "
            "varying_lengths=True",
            flush=True,
        )

    for name in ("reference", "no_reuse_guard"):
        arenas, inputs, outputs, _, _, errors, streams, launch = ranks(
            name, 5120, 4, stress=True
        )
        for rank in range(4):
            for step in range(4):
                inputs[rank, step] = 16 * (step + 1) + rank
        torch.accelerator.synchronize()
        for rank in range(4):
            launch(rank)
        torch.accelerator.synchronize()
        assert errors.sum().item() == 0, f"Stress must test data: {errors.tolist()}"
        correct = all(
            torch.equal(outputs[:, step], torch.full_like(outputs[:, step], value))
            for step, value in enumerate((70, 134, 198, 262))
        )
        print(f"{name} rank0 epoch4 first-value {outputs[0, 3, 0].item()}", flush=True)
        if name == "reference":
            assert correct, "Reference failed the reuse stress"
            print("LAMPORT_REUSE_GUARD_PASS", flush=True)
        else:
            assert not correct, "Mutant without reuse guard was not caught"
            print("MUTANT_DATA_FAIL_EXPECTED: no_reuse_guard", flush=True)
    print("SINGLE_GPU_SIM_ONLY: multicast, NVLink and H200 timing NOT VERIFIED")


if __name__ == "__main__":
    main()
