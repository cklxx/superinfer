# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU state-machine check, NOT multi-GPU peer visibility validation.

Build peer_sim.cu into a shared library with the pinned image's CUDA compiler,
then pass --library. One resident CTA represents each simulated rank. Payload
and epoch buffers persist across changed-input CUDA graph replays; no flags are
cleared between launches. No latency or H200 performance result is produced.
"""

import argparse
import ctypes
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    import torch

    lib = ctypes.CDLL(str(args.library.resolve()))
    launch = lib.launch_peer_sim
    launch.argtypes = (
        [ctypes.c_void_p] * 7
        + [ctypes.c_int] * 3
        + [ctypes.c_uint64] * 2
        + [ctypes.c_int, ctypes.c_void_p]
    )
    launch.restype = ctypes.c_int
    steps, replays = 8, 4
    device = torch.device("cuda", 0)
    generator = torch.Generator(device=device).manual_seed(20261029)
    for ranks in (2, 3, 4):
        for elements in (1, 257, 5120, 48 * 5120):
            inputs = torch.empty(
                steps, ranks, elements, device=device, dtype=torch.bfloat16
            )
            outputs = torch.empty_like(inputs)
            payload = torch.full(
                (ranks, 2, elements), float("nan"), device=device, dtype=torch.bfloat16
            )
            tiles = (elements + 255) // 256
            ready = torch.zeros(ranks, 2, tiles, device=device, dtype=torch.uint64)
            consumed = torch.zeros(ranks, device=device, dtype=torch.uint64)
            epochs = torch.zeros_like(consumed)
            error = torch.zeros(1, device=device, dtype=torch.int32)
            tensors = (inputs, outputs, payload, ready, consumed, epochs, error)

            def call(
                suppress_ack_rank=-1, tensors=tensors, ranks=ranks, elements=elements
            ):
                status = launch(
                    *(t.data_ptr() for t in tensors),
                    ranks,
                    elements,
                    steps,
                    10000,
                    1_000_000_000,
                    suppress_ack_rank,
                    torch.cuda.current_stream().cuda_stream,
                )
                if status:
                    raise RuntimeError(f"CUDA launch error {status}")

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                call()
            for replay in range(replays):
                inputs.copy_(
                    torch.randn(
                        inputs.shape,
                        device=device,
                        dtype=inputs.dtype,
                        generator=generator,
                    )
                )
                if ranks == 4:
                    # Rank order matters even with BF16 input and FP32 accumulation.
                    inputs[:, 0, 0] = 2**26
                    inputs[:, 1, 0] = 1
                    inputs[:, 2, 0] = -(2**26)
                    inputs[:, 3, 0] = 3 + replay
                expected = torch.zeros(steps, elements, device=device)
                for rank in range(ranks):
                    expected.add_(inputs[:, rank, :].float())
                expected = expected.bfloat16()
                outputs.fill_(float("nan"))
                graph.replay()
                torch.accelerator.synchronize()
                assert error.item() == 0, f"Protocol timeout: {error.item()}"
                for rank in range(ranks):
                    torch.testing.assert_close(
                        outputs[:, rank], expected, rtol=0, atol=0
                    )
                want_epoch = (replay + 1) * steps
                assert epochs.cpu().tolist() == [want_epoch] * ranks
                assert consumed.cpu().tolist() == [want_epoch] * ranks
            print(
                f"PEER_SIM_PASS ranks={ranks} elements={elements} "
                f"epochs={steps * replays}",
                flush=True,
            )
    call(suppress_ack_rank=0)
    torch.accelerator.synchronize()
    assert error.item() == 1, "Withheld consumption acknowledgement was not detected"
    print("NEGATIVE_CONTROL_PASS: withholding acknowledgement blocks parity reuse")
    print("SINGLE_GPU_SIM_ONLY: peer transport and system visibility NOT VERIFIED")


if __name__ == "__main__":
    main()
