"""Request boundaries must discard device history without reallocating the kernel."""

from __future__ import annotations

import types

import torch

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.adapters.mirage.bind import MirageRuntime
from superinfer.mpk.adapters.mirage.single_card import _generate_cpu


class _StatefulKernel:
    def __init__(self, meta):
        self.meta = meta
        self.launches = 0

    def init_request_func(self):
        # The native init resets allocator metadata, not the model's caches.
        self.meta["step"].zero_()

    def __call__(self):
        self.launches += 1
        n = int(self.meta["prompt_lengths"][0])
        cache = self.meta["request_buffers"]["index_k"]
        self.meta["tokens"][0, n:n + 3] = torch.tensor([7, 8, 9]) + int(cache[0])
        self.meta["step"][0] = n + 2
        cache.fill_(10)


def _kernel():
    meta = wire._meta_tensors(torch, 16, 1, "cpu")
    meta["request_buffers"] = {"index_k": torch.full((4,), 17.0)}
    pk = _StatefulKernel(meta)
    stub = types.SimpleNamespace(tensor=torch.tensor, int64=torch.int64,
                                 cuda=types.SimpleNamespace(synchronize=lambda: None))
    return wire.WiredKernel(pk, stub, meta, "/nonexistent", 16)


def test_identical_requests_clear_poisoned_state_on_first_launch_and_reuse():
    kernel = _kernel()
    cache = kernel.meta["request_buffers"]["index_k"]
    address = cache.data_ptr()
    a = kernel.generate([1, 2])
    b = kernel.generate([1, 2])
    assert a == b == [1, 2, 7, 8, 9]
    assert kernel.pk.launches == 2 and cache.data_ptr() == address


def test_serving_prefill_after_free_relaunches_even_for_an_identical_prompt():
    kernel = _kernel()
    runtime = object.__new__(MirageRuntime)
    runtime._wired, runtime._history, runtime._positions = kernel, {}, {}
    runtime._torch, runtime._decoding = torch, None
    runtime.max_batch_size, runtime.vocab, runtime._steps = 1, 64, 0
    runtime.kernel = lambda: kernel
    a = int(runtime.prefill(0, [1, 2]).argmax())
    runtime.free(0)
    b = int(runtime.prefill(0, [1, 2]).argmax())
    assert a == b == 7
    assert kernel.pk.launches == 2
    # Decoding within this request still consumes the launch's continuation.
    assert int(runtime.decode([0], [b], [2])[0].argmax()) == 8
    assert kernel.pk.launches == 2


def test_two_complete_greedy_serving_requests_reset_state_and_relaunch():
    kernel = _kernel()
    runtime = object.__new__(MirageRuntime)
    runtime._wired, runtime._history, runtime._positions = kernel, {}, {}
    runtime._torch, runtime._decoding = torch, None
    runtime.max_batch_size, runtime.vocab, runtime._steps = 1, 64, 0
    runtime.kernel = lambda: kernel

    first, _ = _generate_cpu(runtime, [1, 2], 3)
    second, _ = _generate_cpu(runtime, [1, 2], 3)
    assert first == second == [7, 8, 9]
    assert kernel.pk.launches == 2
    assert runtime._positions == {} and runtime._history == {}


def test_only_request_outputs_are_attached_for_in_place_reset():
    plan = types.SimpleNamespace(derived={"q_lora_rank": (1, "")})
    attached, native = {}, []

    def attach(*, torch_tensor, name):
        attached[name] = torch_tensor
        return torch_tensor

    pk = types.SimpleNamespace(attach_input=attach,
                              new_tensor=lambda **kw: native.append(kw) or kw)
    wiring = wire._Wiring(pk, types.SimpleNamespace(bfloat16="bf16"), torch, plan, {},
                          {"tokens": torch.zeros(1), "request_buffers": {}})
    op = types.SimpleNamespace(index=0, name="kv_compress", outputs={"kv_cache_c": (2, 4, 32), "x": (1, 32)})
    cache = wiring.output(op, "kv_cache_c", dtype="uint8")
    assert cache.dtype == torch.uint8 and torch.count_nonzero(cache) == 0
    assert wiring.meta["request_buffers"]["op0_kv_compress_kv_cache_c"] is cache
    wiring.output(op, "x")
    assert len(native) == 1 and native[0]["name"] == "op0_kv_compress_x"
