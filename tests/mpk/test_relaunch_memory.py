"""N sequential WiredKernel launches in one process hold the device memory of one.

The single-card W4A8 smoke died with "CUDA error at test.cu:223: out of memory" on the sixth launch. Before each
launch after the first, `wire.WiredKernel` called `init_func` again. That re-ran the generated
_init_persistent_kernel, which cudaMallocs every activation and concatenated weight (line 223 is the first large one,
the 23,592,960-byte shared_w13 codes; 213,870,122 B per init on the G3 fixture at prompt 2048 + 256), plus
init_persistent_kernel's task, event, queue and TMA tables. Nothing freed any of it. A launch now resets the request
state only (`init_request_func`, init_kernel) and runs on the first launch's allocations.

- CPU: three generate() calls make one launch each, no init_func call, and one init_request_func call before each
  launch after the first.
- GPU (`SUPERINFER_RUN_GPU=1`, any CUDA card, nvcc and the native Mirage build): tests/mpk/_relaunch_memory_probe.py
  compiles the tiny packed plan for sm_90a and launches it three times in one process. The device bytes in use
  after launches 2 and 3 do not exceed launch 1's plus MARGIN. The old re-init, run twice more in the same process,
  grows them by at least the generated cudaMalloc bytes each time. On an SM89 card the kernel's tasks do not execute
  (no sm_89 image), but every allocation at issue is a host-side cudaMalloc, which does run.

    SUPERINFER_RUN_GPU=1 pytest tests/mpk/test_relaunch_memory.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from superinfer.mpk.adapters.mirage import wire

ROOT = Path(__file__).resolve().parents[2]
PROBE = Path(__file__).with_name("_relaunch_memory_probe.py")
MARGIN = 2 << 20  # one 2 MiB cudaMalloc pool page: what a stray small allocation could add


class _CountingKernel:
    """The PersistentKernel calls WiredKernel makes, counted; a launch writes a 3-token continuation."""

    def __init__(self, meta):
        self.meta, self.calls = meta, []

    def init_func(self, *args):
        self.calls.append("init_func")

    def init_request_func(self):
        self.calls.append("init_request_func")
        self.meta["step"].zero_()

    def __call__(self):
        self.calls.append("launch")
        n = int(self.meta["prompt_lengths"][0])
        self.meta["tokens"][0, n:n + 3] = torch.tensor([7, 8, 9])
        self.meta["step"][0] = n + 2


def test_a_relaunch_resets_the_request_and_never_reallocates():
    meta = wire._meta_tensors(torch, 16, 1, "cpu")
    pk = _CountingKernel(meta)
    stub_torch = types.SimpleNamespace(tensor=torch.tensor, int64=torch.int64,
                                       cuda=types.SimpleNamespace(synchronize=lambda: None))
    kernel = wire.WiredKernel(pk, stub_torch, meta, "/nonexistent", 16)
    for prompt in ([1, 2], [3], [4, 5, 6]):
        assert kernel.generate(prompt) == prompt + [7, 8, 9]
    assert pk.calls == ["launch", "init_request_func", "launch", "init_request_func", "launch"]
    assert kernel.launches == 3 and not hasattr(kernel, "_reinit")


@pytest.mark.gpu
def test_three_launches_hold_the_first_launchs_device_bytes(tmp_path):
    if os.environ.get("SUPERINFER_RUN_GPU") != "1" or not torch.cuda.is_available():
        pytest.skip("needs SUPERINFER_RUN_GPU=1 and a CUDA device")
    from superinfer.mpk.adapters.mirage import BINDER

    reason = BINDER.unavailable()
    if reason:
        pytest.skip(f"needs the native Mirage build: {reason}")
    done = subprocess.run([sys.executable, str(PROBE), str(tmp_path)], cwd=ROOT, capture_output=True, text=True,
                          timeout=1800, env={**os.environ, "PYTHONPATH": os.pathsep.join(
                              [str(ROOT), *filter(None, [os.environ.get("PYTHONPATH")])])})
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    rows = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
    compiled = next(r for r in rows if r["event"] == "compiled")
    launches = [r["used"] for r in rows if r["event"] == "launch"]
    inits = [r["used"] for r in rows if r["event"] == "init_func"]
    assert len(launches) == 3 and len(inits) == 2, rows
    assert compiled["generated_bytes"] > 0
    assert max(launches[1:]) <= launches[0] + MARGIN, rows
    # the old re-init, for contrast: each call keeps at least the generated workspace on top
    for before, after in zip([launches[-1], *inits], inits):
        assert after - before >= compiled["generated_bytes"], rows
