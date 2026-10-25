"""Mirage MPK device backend for `MPKEngine`, running superinfer.mpk.adapters.mirage.runtime.

One model is wired: qwen3, through the runtime's `models/qwen3/builder.py`, compiled by
`engine/model_runner.py` in `online_pinned` mode for one request at a time. Tokens stream from the
pinned per-row step counter. Capability limits come from the copied implementation:

- greedy argmax only: the sampling tasks are `sampling_*_sm100`, so an SM90 graph has no
  sampled decoding, and no logprobs are produced;
- the device stops a request at its compiled EOS id or at `max_seq_length`; the host can stop it
  earlier (budget, stop ids, abort), but the row stays owned by the GPU until it gets there;
- context is capped by the 4096 RoPE rows the builder attaches; `MPK.__init__` pins CUDA device 0.

The native core, torch and CUDA are imported in `start`, never at import time.
`python -m superinfer.mpk.adapters.mirage.qwen3 MODEL_DIR [MAX_MODEL_LEN]` prints the SM90 plan without them:
it runs the owned builder and compile-command code against recording stand-ins.
"""

from __future__ import annotations

import abc
import ast
import asyncio
import contextlib
import io
import itertools
import json
import math
import os
import re
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from superinfer.engine.mpk import MPKEngineConfig, _Step, _Unsupported
from superinfer.engine.types import EngineRequest
from superinfer.mpk.adapters.mirage.runtime import RUNTIME_ROOT, load_runner

# MPKEngineConfig.model_family -> (upstream builder registry name, config.json model_type).
_BUILDERS = {"qwen3": ("Qwen3", "qwen3")}
_ROPE_ROWS = 4096  # Qwen3Builder.build_from_dict attaches position_embeddings[*][0, :4096, :]
_BATCHED_TOKENS = 8  # RunnerConfig.max_num_batched_tokens default: prefill chunk per iteration
_PAGE_SIZE = 4096  # RunnerConfig.page_size default
_RING = 8  # RunnerConfig.pinned_ring_capacity default
_H200_SMS = 132
_TARGET_CC = 90
_POLL_S = 0.0005


def _runtime_definitions(relpath: str, names: tuple[str, ...], env: dict[str, Any]) -> dict[str, Any]:
    """Execute only the named top-level definitions of an owned file, not its imports."""
    path = RUNTIME_ROOT / relpath
    keep = []
    for node in ast.parse(path.read_text(), str(path)).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            node.decorator_list = []  # registry decorators belong to the real import
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            keep.append(node)
    namespace = dict(env)
    exec(compile(ast.Module(keep, []), str(path), "exec"), namespace)
    missing = [name for name in names if name not in namespace]
    if missing:
        raise RuntimeError(f"owned {relpath} no longer defines {missing}")
    return {name: namespace[name] for name in names}


class _Shape:
    """Stands in for both a torch tensor and a Mirage DTensor; the builder reads only shapes."""

    def __init__(self, *dims: int) -> None:
        self.shape = tuple(dims)

    def dim(self, index: int) -> int:
        return self.shape[index]

    def stride(self) -> tuple[int, ...]:
        return tuple(math.prod(self.shape[i + 1:]) for i in range(len(self.shape)))

    def __getitem__(self, index: Any) -> _Shape:
        index = index if isinstance(index, tuple) else (index,)
        dims = []
        for size, item in itertools.zip_longest(self.shape, index):
            if item is None:
                dims.append(size)
            elif isinstance(item, slice):
                dims.append(len(range(*item.indices(size))))
        return _Shape(*dims)


def _shape_torch(sms: int) -> SimpleNamespace:
    """The torch names the planner touches, carrying shapes only: planning allocates nothing and runs nothing."""
    props = SimpleNamespace(major=_TARGET_CC // 10, minor=_TARGET_CC % 10, multi_processor_count=sms)

    def cat(tensors: tuple[_Shape, ...], dim: int) -> _Shape:
        first = tensors[0].shape
        return _Shape(*(sum(t.shape[d] for t in tensors) if d == dim else first[d] for d in range(len(first))))

    return SimpleNamespace(
        bfloat16="bfloat16", int64="int64", float32="float32", cat=cat,
        full=lambda size, value, **_: _Shape(*size), zeros=lambda *size, **_: _Shape(*size),
        cuda=SimpleNamespace(get_device_properties=lambda device: props),
    )


class _Recorder:
    """Takes the place of `PersistentKernel` for a builder: records every `*_layer` call."""

    def __init__(self, **attrs: Any) -> None:
        self.__dict__.update(attrs)
        self.calls: list[tuple[int | None, str, tuple[int, ...]]] = []
        self._layer: int | None = None

    def attach_input(self, torch_tensor: _Shape, name: str) -> _Shape:
        match = re.match(r"layer_(\d+)_", name)
        self._layer = int(match[1]) if match else None
        return _Shape(*torch_tensor.shape)

    def new_tensor(self, dims: tuple[int, ...], **_: Any) -> _Shape:
        return _Shape(*dims)

    def shuffle_tensors(self, inputs: list[_Shape], shuffled_dim: int, **_: Any) -> _Shape:
        dims = list(inputs[0].shape)
        dims[shuffled_dim] = sum(t.shape[shuffled_dim] for t in inputs)
        return _Shape(*dims)

    def __getattr__(self, name: str) -> Callable[..., None]:
        if not name.endswith("_layer"):
            raise AttributeError(name)

        def record(*_: Any, grid_dim: tuple[int, ...], **__: Any) -> None:
            self.calls.append((self._layer, name, tuple(grid_dim)))

        return record


_Op = tuple[str, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class _Plan:
    model: str
    builder: str
    num_layers: int
    before_layers: tuple[_Op, ...]
    layer: tuple[_Op, ...]  # identical for every layer
    after_layers: tuple[_Op, ...]
    eos_token_id: int
    num_workers: int
    num_schedulers: int
    max_seq_length: int
    max_num_batched_tokens: int
    page_size: int
    max_num_pages: int
    nvcc: tuple[str, ...]
    # The private build descriptor of docs/mpk-inside-the-seam.md, from the compiled graph.
    capabilities: dict[str, Any] = field(default_factory=lambda: {
        "max_batch_size": 1, "roles": ("unified",), "sampling_mode": "compiled",
        "sampling_values": {"do_sample": False}, "logprobs": False, "images": False,
        "structured_output": False, "speculation": False,
    })

    @property
    def tasks_per_layer(self) -> int:
        return sum(math.prod(grid) for _, grid in self.layer)

    @property
    def total_tasks(self) -> int:
        outside = sum(math.prod(grid) for _, grid in (*self.before_layers, *self.after_layers))
        return outside + self.num_layers * self.tasks_per_layer

    @property
    def arch_flags(self) -> tuple[str, ...]:
        return tuple(arg for arg in self.nvcc if "arch=" in arg or arg.startswith(("-DMPK_TARGET_CC", "-DMPK_ENABLE_TMA", "-DMIRAGE_GRACE")))

    def render(self) -> str:
        def ops(rows: tuple[_Op, ...]) -> list[str]:
            return [f"    {name:<28} grid={grid} tasks={math.prod(grid)}" for name, grid in rows]

        return "\n".join([
            f"model: {self.model} (builder {self.builder}, eos {self.eos_token_id})",
            f"layers: {self.num_layers}",
            f"workers/schedulers: {self.num_workers}/{self.num_schedulers} on {_H200_SMS} SMs",
            f"max_seq_length {self.max_seq_length}, batched tokens {self.max_num_batched_tokens}, "
            f"KV pages {self.max_num_pages} x {self.page_size}",
            "before layers:", *ops(self.before_layers),
            f"per layer ({self.tasks_per_layer} tasks):", *ops(self.layer),
            "after layers:", *ops(self.after_layers),
            f"total tasks: {self.total_tasks}",
            "arch flags: " + " ".join(self.arch_flags),
            "nvcc: " + " ".join(self.nvcc),
        ])


def _hf_config(config: MPKEngineConfig) -> tuple[str, dict[str, Any]]:
    if config.model_family not in _BUILDERS:
        raise RuntimeError(
            f"no verified Mirage MPK model adapter for model family {config.model_family!r}; "
            f"the owned builders cover {sorted(_BUILDERS)} (D-13)"
        )
    builder, model_type = _BUILDERS[config.model_family]
    if config.max_batch_size != 1:
        raise RuntimeError("the MPK backend compiles for one request at a time; max_batch_size must be 1")
    if config.device != 0:
        raise RuntimeError("upstream MPK.__init__ pins CUDA device 0; select the GPU with CUDA_VISIBLE_DEVICES")
    if not 1 < config.max_model_len <= _ROPE_ROWS:
        raise RuntimeError(
            f"the owned {builder} builder attaches {_ROPE_ROWS} RoPE rows; "
            f"max_model_len must be in 2..{_ROPE_ROWS}, got {config.max_model_len}"
        )
    path = Path(config.model_path) / "config.json"
    if not path.is_file():
        raise RuntimeError(f"the MPK backend needs a local checkpoint with config.json, missing {path}")
    hf = json.loads(path.read_text())
    hf = hf.get("text_config", hf)
    if hf.get("model_type") != model_type:
        raise RuntimeError(f"{path} has model_type {hf.get('model_type')!r}, the {builder} builder needs {model_type!r}")
    return builder, hf


def _plan(config: MPKEngineConfig, sms: int = _H200_SMS) -> _Plan:
    """Run the owned builder against a recorder, then the owned compile-command builder."""
    builder_name, hf = _hf_config(config)
    torch = _shape_torch(sms)
    with contextlib.redirect_stdout(io.StringIO()):  # upstream prints the SM count
        workers, schedulers = _runtime_definitions(
            "_native/utils.py",
            ("get_scheduler", "get_configurations_from_gpu"),
            {"torch": torch},
        )["get_configurations_from_gpu"](0)
    seq, tokens = config.max_model_len, _BATCHED_TOKENS
    pages = _runtime_definitions("kv_planner.py", ("KV_WINDOW_TILE", "pages_per_request"), {})["pages_per_request"](
        _PAGE_SIZE, 0, seq, tokens
    )

    hidden, inter, vocab = hf["hidden_size"], hf["intermediate_size"], hf["vocab_size"]
    heads, kv_heads, layers = hf["num_attention_heads"], hf["num_key_value_heads"], hf["num_hidden_layers"]
    head_dim = hf.get("head_dim") or hidden // heads
    state = {"lm_head.weight": _Shape(vocab, hidden), "model.embed_tokens.weight": _Shape(vocab, hidden),
             "model.norm.weight": _Shape(hidden)}
    for i in range(layers):
        p = f"model.layers.{i}."
        state |= {
            p + "input_layernorm.weight": _Shape(hidden), p + "post_attention_layernorm.weight": _Shape(hidden),
            p + "self_attn.q_proj.weight": _Shape(heads * head_dim, hidden),
            p + "self_attn.k_proj.weight": _Shape(kv_heads * head_dim, hidden),
            p + "self_attn.v_proj.weight": _Shape(kv_heads * head_dim, hidden),
            p + "self_attn.q_norm.weight": _Shape(head_dim), p + "self_attn.k_norm.weight": _Shape(head_dim),
            p + "self_attn.o_proj.weight": _Shape(hidden, heads * head_dim),
            p + "mlp.gate_proj.weight": _Shape(inter, hidden), p + "mlp.up_proj.weight": _Shape(inter, hidden),
            p + "mlp.down_proj.weight": _Shape(hidden, inter),
        }
    cache = _Shape(layers, pages, _PAGE_SIZE, kv_heads, head_dim)
    model_config = SimpleNamespace(
        position_embeddings=(_Shape(1, 32768, head_dim), _Shape(1, 32768, head_dim)), k_cache=cache, v_cache=cache,
        hidden_size=hidden, intermediate_size=inter, vocab_size=vocab, local_num_q_heads=heads,
        local_num_kv_heads=kv_heads, head_dim=head_dim, num_layers=layers, state_dict=state, with_lm_head=True,
    )
    base = _runtime_definitions("models/graph_builder.py", ("GraphBuilder",), {"abc": abc, "Optional": Optional, "Dict": dict, "Any": Any})
    grids = _runtime_definitions("models/utils.py", ("grid_for_rmsnorm_linear_layer", "grid_for_splitk_linear_layer"), {})
    cls = _runtime_definitions(
        "models/qwen3/builder.py",
        ("Qwen3Builder",),
        {
            **base,
            **grids,
            "torch": torch,
            "Optional": Optional,
            "PersistentKernel": object,
            "MirageModelConfig": object,
            "bfloat16": "bfloat16",
            "int64": "int64",
            "float32": "float32",
        },
    )["Qwen3Builder"]
    recorder = _Recorder(
        mode="online_pinned", world_size=1, mpi_rank=0, max_num_pages=pages, page_size=_PAGE_SIZE,
        max_num_batched_tokens=tokens, max_num_batched_requests=1, num_workers=workers, do_sample=False,
        meta_tensors={"input_tokens": _Shape(tokens, 1), "output_tokens": _Shape(tokens, 1)},
    )
    builder = cls(recorder)
    builder.build_from_config(model_config)

    by_layer = {i: tuple((name, grid) for layer, name, grid in recorder.calls if layer == i) for i in range(layers)}
    if len(set(by_layer.values())) != 1:
        raise RuntimeError("the owned builder emits different tasks per layer; the plan needs one row each")
    first = next(i for i, (layer, _, _) in enumerate(recorder.calls) if layer is not None)
    outside = [(name, grid) for layer, name, grid in recorder.calls if layer is None]

    compile_env = {"os": os, "subprocess": subprocess}
    command = _runtime_definitions(
        "persistent_kernel.py", ("_detect_cxx_standard", "_spec_decode_enabled", "get_compile_command"), compile_env
    )["get_compile_command"]
    kernel = SimpleNamespace(
        mode="online_pinned", pinned_ring_capacity=_RING, max_num_batched_requests=1, max_num_batched_tokens=tokens,
        max_tokens_per_request=tokens, max_num_pages=pages, kv_groups=[None], meta_tensors={}, max_seq_length=seq,
        spec_decode_config=None,
    )
    nvcc = command(
        mpk=kernel,
        target_cc=_TARGET_CC,
        cc="nvcc",
        file_name="permanent_output_dir/test.cu",
        py_include_dir="<python-include>",
        mirage_home_path=str(RUNTIME_ROOT),
        mirage_inc_path=str(RUNTIME_ROOT / "include"),
        mirage_deps_path=str(RUNTIME_ROOT / "deps"),
        nvshmem_inc_path=None,
        nvshmem_lib_path=None,
        mpi_inc_path=None,
        mpi_lib_path=None,
        py_so_path="permanent_output_dir/test.so",
        profiling=False,
        use_nvshmem=False,
        num_workers=workers,
        num_local_schedulers=schedulers,
        num_remote_schedulers=0,
        use_cutlass_kernel=True,
    )
    return _Plan(
        model=config.model_path, builder=builder_name, num_layers=layers,
        before_layers=tuple(outside[:first]), layer=by_layer[0], after_layers=tuple(outside[first:]),
        eos_token_id=builder.eos_token_id, num_workers=workers, num_schedulers=schedulers, max_seq_length=seq,
        max_num_batched_tokens=tokens, page_size=_PAGE_SIZE, max_num_pages=pages, nvcc=tuple(nvcc),
    )


@dataclass(frozen=True, slots=True)
class _Runner:
    runtime: Any  # superinfer.mpk.adapters.mirage.runtime.online_pinned_runtime.OnlinePinnedRuntime API
    launch: Callable[[], None]  # runs the persistent kernel until request_shutdown
    tensor: Callable[[tuple[int, ...]], Any]  # prompt ids -> what runtime.submit takes


def _load_runner(config: MPKEngineConfig, plan: _Plan) -> _Runner:
    """Build and compile the owned runtime; needs torch, CUDA, SM90 and the built Mirage core."""
    import torch

    # MPK.build looks the builder up by the model name it then loads with from_pretrained.
    runner = load_runner(
        builder=plan.builder,
        model=config.model_path,
        max_num_batched_requests=1,
        max_num_batched_tokens=plan.max_num_batched_tokens,
        max_seq_length=plan.max_seq_length,
        max_num_pages=plan.max_num_pages,
        page_size=plan.page_size,
        pinned_ring_capacity=_RING,
        output_dir=config.kernel_cache_dir,
        do_sample=False,
    )
    return _Runner(runner.runtime, runner, lambda ids: torch.tensor(ids, dtype=torch.int64))


@dataclass(slots=True)
class _Stream:
    rid: int
    cursor: int  # next token position to read: generated tokens start at the prompt length
    row: int = -1
    final: int | None = None
    ready: deque[int] = field(default_factory=deque)


class _MirageBackend:
    """`_DeviceBackend` over the owned online_pinned runtime API."""

    def __init__(self, config: MPKEngineConfig) -> None:
        self._config = config
        self._plan = _plan(config)
        self._runner: _Runner | None = None
        self._kernel: threading.Thread | None = None
        self._kernel_error: BaseException | None = None
        self._streams: dict[str, _Stream] = {}
        self._next_rid = 0

    async def start(self) -> None:
        self._runner = await asyncio.to_thread(_load_runner, self._config, self._plan)
        self._runner.runtime.reset()
        self._runner.runtime.start()
        self._kernel = threading.Thread(target=self._run_kernel, name="mpk-kernel", daemon=True)
        self._kernel.start()

    def _run_kernel(self) -> None:
        try:
            self._runner.launch()
        except BaseException as exc:
            self._kernel_error = exc

    async def shutdown(self) -> None:
        if self._runner is None:
            return
        runtime = self._runner.runtime
        # The kernel exits once idle, so abandoned requests first run to EOS or max_seq_length.
        runtime.request_shutdown()
        try:
            if self._kernel is not None:
                await asyncio.to_thread(self._kernel.join)
        finally:
            runtime.stop()

    def _check(self, request: EngineRequest) -> None:
        sampling = request.sampling
        refusals = [
            (not request.input_ids, "an empty prompt"),
            (sampling.temperature != 0.0 and sampling.top_k != 1,
             "sampled decoding; the SM90 graph is compiled greedy (temperature 0 or top_k 1)"),
            (sampling.return_logprobs or sampling.top_logprobs > 0, "logprobs"),
            (sampling.ignore_eos, f"ignore_eos; the device stops at EOS {self._plan.eos_token_id}"),
        ]
        for refused, what in refusals:
            if refused:
                raise _Unsupported(f"MPK {self._plan.builder} backend does not support {what}")

    async def submit(self, request: EngineRequest) -> None:
        self._check(request)
        if self._kernel_error is not None:
            raise RuntimeError("MPK persistent kernel exited") from self._kernel_error
        runner = self._runner
        stream = _Stream(self._next_rid, cursor=len(request.input_ids))
        self._next_rid += 1
        # Registered before publishing, so a cancelled submit is still abandoned by release.
        self._streams[request.request_id] = stream
        await asyncio.to_thread(runner.runtime.submit, stream.rid, runner.tensor(request.input_ids))

    def _poll(self, stream: _Stream) -> None:
        runtime = self._runner.runtime
        completion = runtime.get_completion(stream.rid)
        if completion is not None:
            stream.row, stream.final = completion
            end = stream.final
        else:
            if stream.row < 0:
                stream.row = runtime.find_row_for_rid(stream.rid)
                if stream.row < 0:
                    return
            end = runtime.get_current_step_at_row(stream.row)
        if end >= stream.cursor:
            stream.ready.extend(runtime.read_tokens_range(stream.row, stream.cursor, end).tolist())
            stream.cursor = end + 1

    async def step(self, request_id: str) -> _Step:
        stream = self._streams[request_id]
        while not stream.ready:
            if self._kernel_error is not None:
                raise RuntimeError("MPK persistent kernel exited") from self._kernel_error
            if stream.final is not None:
                raise RuntimeError(f"MPK finished rid {stream.rid} at step {stream.final} before the host budget")
            await asyncio.to_thread(self._poll, stream)
            if not stream.ready:
                await asyncio.sleep(_POLL_S)
        token = stream.ready.popleft()
        return _Step(token, eos=token == self._plan.eos_token_id)

    async def release(self, request_id: str) -> None:
        stream = self._streams.pop(request_id, None)
        if stream is None:
            return
        runtime = self._runner.runtime
        # A completed row is acknowledged now; a running one is reclaimed when the GPU finishes it.
        if not runtime.release_request(stream.rid):
            runtime.abandon_request(stream.rid)


if __name__ == "__main__":
    model = sys.argv[1]
    length = int(sys.argv[2]) if len(sys.argv) > 2 else _ROPE_ROWS
    print(_plan(MPKEngineConfig(model, model, "qwen3", length)).render())
