"""Every tensor the wiring hands a TMA task has a 16-byte aligned base and 16-byte strides, on every task.

The H200 run died on `[TMA ALIGN] task_type=155 param=2 base=...c02` (docs/reports/h200-run-2026-10-26.md): 64 linear
tasks over a 64-wide router output, one bf16 column each. This drives the real `PersistentKernel` layer methods (the
native core stubbed: `TBGraph.new_input` and `register_task` are recorded) from the wiring's registrars over whole
plans, and checks each task's slice the way Mirage cuts it: grid axis a takes `dims[imap[a]] / grid[a]` of the
tensor per task.

Which tasks build TMA descriptors, and on which params, is read from `create_tma_desc_by_task` in tma.cuh; the task
type of a register name from the plan's kernel table (`SM90_TASKS`) and the glue tasks' TaskType names. No literal
op list. On the CPU, no device.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.deepseek_v4_1 import SM90_TASKS, build_v41_graph

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "superinfer/mpk/adapters/mirage/runtime"
PK_PACKAGE = "superinfer.mpk.adapters.mirage.runtime"
TMA_ALIGN = 16
FULL = json.loads(weights.FIXTURE_CONFIG.read_text())
# The fixture the 2026-10-26 H200 run launched (docs/reports/h200-run-2026-10-26.md, "Config constraints")
H200_WIDTHS = {"hidden_size": 2048, "num_attention_heads": 8, "head_dim": 256, "qk_rope_head_dim": 64,
               "q_lora_rank": 512, "o_lora_rank": 512, "moe_intermediate_size": 512, "index_n_heads": 64,
               "index_head_dim": 128, "index_topk": 64, "sliding_window": 64}


# -- the kernel table: which task types build TMA descriptors, on which params ----------------------------------------

def _task_types() -> set[str]:
    header = (RUNTIME / "include/mirage/persistent_kernel/runtime_header.h").read_text()
    enum = header[header.index("enum TaskType {"):header.index("};", header.index("enum TaskType {"))]
    return set(re.findall(r"^\s*(TASK_\w+)\s*=", enum, re.M))


def _tma_params() -> dict[str, Any]:
    """TaskType -> f(inputs, outputs) giving the tensors create_tma_desc_by_task builds a descriptor on, for every
    case block that builds one."""
    src = (RUNTIME / "include/mirage/persistent_kernel/tma.cuh").read_text()
    body = src[src.index("__host__ inline void create_tma_desc_by_task("):]
    table: dict[str, Any] = {}
    for labels, block in re.findall(r"((?:\s*case TASK_\w+:)+)\s*\{(.*?)\n    \}", body, re.S):
        if "create_tma_desc_for_tensor" in block:
            table.update(dict.fromkeys(re.findall(r"TASK_\w+", labels), _resolver(block)))
    assert table, "tma.cuh: create_tma_desc_by_task has no case blocks"
    return table


def _resolver(block: str) -> Any:
    explicit = re.findall(r"create_tma_desc_for_tensor\(\s*task_desc,\s*task_desc\.(inputs|outputs)\[(\d+)\]", block)
    if explicit:
        return lambda inputs, outputs: [(inputs if k == "inputs" else outputs)[int(i)] for k, i in explicit]
    consts = {k: int(v) for k, v in re.findall(r"constexpr int (\w+) =\s*(\d+);", block)}
    split = re.search(r"\(param_id < (\d+)\)\s*\?\s*task_desc\.inputs\[param_id\]\s*:\s*task_desc\.outputs\[0\]",
                      block)
    if "param_id < task_desc.num_inputs + task_desc.num_outputs" in block:
        ids = None
    elif m := re.search(r"for \(size_t param_id = (\d+); param_id < (\w+);", block):
        ids = range(int(m[1]), int(consts.get(m[2], m[2])))
    elif m := re.search(r"size_t param_id = (\d+);", block):
        ids = [int(m[1])]
    else:
        raise AssertionError(f"tma.cuh: no rule reads which params this case block describes:\n{block}")

    def resolve(inputs: list, outputs: list) -> list:
        params = inputs + outputs
        if split:
            return [inputs[p] if p < int(split[1]) else outputs[0] for p in (ids or range(len(params)))]
        return [params[p] for p in (ids or range(len(params)))]

    return resolve


def _task_type(register_name: str, task_types: set[str]) -> str:
    """The plan's kernel table, then the glue tasks' TaskType (TASK_<name>, test_wire's header check)."""
    by_name = {t.register_name: t.task_type for t in SM90_TASKS.values()}
    task_type = by_name.get(register_name, f"TASK_{register_name.upper()}")
    assert task_type in task_types, f"register name {register_name} maps to no TaskType ({task_type})"
    return task_type


# -- the PersistentKernel, the native core stubbed -------------------------------------------------------------------

@dataclass
class _T:
    """A device tensor as Mirage describes it: dims, element strides, and its byte offset into its allocation."""

    dims: tuple[int, ...]
    itemsize: int
    strides: tuple[int, ...]
    offset: int = 0

    @property
    def num_dims(self) -> int:
        return len(self.dims)

    def dim(self, i: int) -> int:
        return self.dims[i]


def _dense(dims: Any, itemsize: int) -> _T:
    dims = tuple(int(d) for d in dims)
    return _T(dims, itemsize, tuple(torch.Size(dims[i + 1:]).numel() for i in range(len(dims))))


class _TBGraph:
    def __init__(self, cy: tuple) -> None:
        self.grid = tuple(cy[0])
        self.inputs: list[tuple[_T, tuple[int, int, int]]] = []

    def new_input(self, tensor: _T, imap: tuple, forloop_dim: int, store_in_dmem: bool = False) -> None:
        self.inputs.append((tensor, tuple(imap)))


class _KNGraph:
    def __init__(self) -> None:
        self.tasks: list[tuple[str, _TBGraph]] = []

    def customized(self, tensors: list, tb_graph: _TBGraph) -> None:
        pass

    def register_task(self, tb_graph: _TBGraph, name: str, params: Any = None) -> None:
        self.tasks.append((name, tb_graph))


def _load_persistent_kernel(monkeypatch: pytest.MonkeyPatch) -> type:
    """persistent_kernel.py as written, its native imports replaced by recorders (they need the built core)."""
    core = types.ModuleType(f"{PK_PACKAGE}._native.core")
    core.CyTBGraph = lambda *args: args
    core.DTensor = _T
    core.int64 = int
    kernel = types.ModuleType(f"{PK_PACKAGE}._native.kernel")
    kernel.get_key_paths, kernel.KNGraph, kernel.TBGraph = None, _KNGraph, _TBGraph
    native = types.ModuleType(f"{PK_PACKAGE}._native")
    native.__path__ = []
    spec_mod = types.ModuleType(f"{PK_PACKAGE}.speculative")
    spec_mod.SpecDecodeConfig = spec_mod.PromptLookupConfig = object
    multigpu = types.ModuleType(f"{PK_PACKAGE}.multigpu")
    multigpu.auto_select_allreduce_implementation = None
    for mod in (core, kernel, native, spec_mod, multigpu):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    name = f"{PK_PACKAGE}.persistent_kernel"
    spec = importlib.util.spec_from_file_location(name, RUNTIME / "persistent_kernel.py")
    for _ in range(64):  # the core's dtypes and enums: a name each, as the module's defaults and annotations need
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        try:
            spec.loader.exec_module(module)
            return module.PersistentKernel
        except NameError as exc:
            setattr(core, exc.name, exc.name)
    raise AssertionError("persistent_kernel.py: more than 64 names from the native core")


def _kernel(pk_class: type) -> Any:
    """A PersistentKernel at target_cc 90, one rank, batch 1, whose tensors are `_T`s."""

    class Kernel(pk_class):
        def __init__(self) -> None:  # the real one compiles and allocates; the layer methods read only these
            self.kn_graph = _KNGraph()
            self.target_cc, self.world_size, self.mpi_rank = 90, 1, 0
            self.max_num_batched_tokens = self.max_num_batched_requests = 1
            self.max_num_pages, self.max_seq_length, self.page_size = 64, 4096, wire.PAGE_SIZE
            self.created: list[_T] = []
            self.__finalized__ = True  # nothing compiled, nothing to finalize

        def new_tensor(self, *, dims: Any, dtype: Any, **_: Any) -> _T:
            t = _dense(dims, dtype)
            self.created.append(t)
            return t

        def attach_input(self, *, torch_tensor: Any, **_: Any) -> _T:
            return _dense(torch_tensor.shape, torch_tensor.element_size())

        def view(self, t: _T, dims: list) -> _T:
            assert t.strides == _dense(t.dims, t.itemsize).strides, "a view of a strided tensor"
            view = _dense(dims, t.itemsize)
            return _T(view.dims, t.itemsize, view.strides, t.offset)

        def narrow(self, t: _T, dim: int, start: int, length: int) -> _T:
            return _T(t.dims[:dim] + (length,) + t.dims[dim + 1:], t.itemsize, t.strides,
                      t.offset + start * t.strides[dim] * t.itemsize)

        def split(self, t: _T, n: Any, dim: int) -> list[_T]:
            sizes = [t.dims[dim] // n] * n if isinstance(n, int) else list(n)
            starts = [sum(sizes[:i]) for i in range(len(sizes))]
            return [self.narrow(t, dim, s, k) for s, k in zip(starts, sizes, strict=True)]

        def shuffle_tensors(self, tensors: list[_T], dim: int, num_groups: int, name: str = None) -> _T:
            return _dense((sum(t.dims[0] for t in tensors),) + tensors[0].dims[1:], tensors[0].itemsize)

    return Kernel()


# -- driving a plan --------------------------------------------------------------------------------------------------

def _h200_config() -> dict:
    cfg = weights.synthetic_config(4, 64)
    cfg["text_config"] |= H200_WIDTHS
    return cfg


def _plans() -> list[tuple[str, Any]]:
    return [("h200-fixture", build_v41_graph(_h200_config(), seq_len=64, max_new=8)),
            ("full", build_v41_graph(FULL, seq_len=2048, max_new=256))]


def _drive(pk: Any, plan: Any) -> tuple[list[tuple[Any, str, _TBGraph, list[_T]]], list[tuple[Any, str]]]:
    """Every op through its registrar: (op, register name, tb graph, the op's outputs) per registered task, and
    (op, refusal) for every op the wiring refuses."""
    pkm = type("pkm", (), {"bfloat16": 2, "float32": 4, "int32": 4, "int64": 8, "uint8": 1})
    meta = {"input_tokens": torch.empty(1, 1, dtype=torch.int64, device="meta"),
            "output_tokens": torch.empty(1, 1, dtype=torch.int64, device="meta")}
    meta["tokens"] = meta["input_tokens"]
    fused = {(op.index, key): torch.empty((op.repeat * shape[0], *shape[1:]), device="meta",
                                          dtype=torch.float32 if key in weights.COMPUTED_WEIGHTS else torch.bfloat16)
             for op in plan.ops for key, shape in op.weights.items()}
    w = wire._Wiring(pk, pkm, torch, plan, fused, meta)
    tasks, refused = [], []
    for op, _kernel_name, register in wire.resolve(plan):
        before, created = len(pk.kn_graph.tasks), len(pk.created)
        try:
            register(w, op)
        except wire.WiringError as exc:
            refused.append((op, str(exc)))
            for key, shape in op.outputs.items():  # stand in for what it would have written; later ops read it
                w.env[key] = _dense(shape, 2)
            continue
        outputs = pk.created[created:]
        tasks += [(op, name, tb, outputs) for name, tb in pk.kn_graph.tasks[before:]]
    return tasks, refused


def _misaligned(t: _T, imap: tuple, grid: tuple) -> list[str]:
    """Why some task's slice of `t` is not a TMA operand: its base, a per-task step, or a stride."""
    why = [f"base offset {t.offset} B"] if t.offset % TMA_ALIGN else []
    for axis, (d, n) in enumerate(zip(imap, grid, strict=True)):
        if d >= 0 and n > 1:
            step = t.dims[d] // n * t.strides[d] * t.itemsize
            if step % TMA_ALIGN:
                why.append(f"grid axis {axis} of {n} tasks steps {step} B along dim {d} of {t.dims}")
    why += [f"dim {d} stride {s * t.itemsize} B of {t.dims}" for d, s in enumerate(t.strides[:-1])
            if s * t.itemsize % TMA_ALIGN]
    return why


@pytest.mark.parametrize("label,plan", _plans(), ids=lambda v: v if isinstance(v, str) else "")
def test_every_tma_operand_the_wiring_hands_over_is_16_byte_aligned(monkeypatch: pytest.MonkeyPatch, label: str, plan: Any) -> None:
    task_types, tma = _task_types(), _tma_params()
    pk = _kernel(_load_persistent_kernel(monkeypatch))
    tasks, refused = _drive(pk, plan)
    checked, bad = set(), []
    for op, name, tb, outputs in tasks:
        task_type = _task_type(name, task_types)
        if task_type not in tma:
            continue
        ids = {id(t) for t in outputs}
        ins = [p for p in tb.inputs if id(p[0]) not in ids]
        outs = [p for p in tb.inputs if id(p[0]) in ids]
        checked.add(op.index)
        for i, (t, imap) in enumerate(tma[task_type](ins, outs)):
            bad += [f"{wire._label(op)} {name} ({task_type}) TMA operand {i}: {why}"
                    for why in _misaligned(t, imap, tb.grid)]
    assert not bad, "\n".join(bad)
    # not vacuous: every op whose task builds a descriptor was checked or refused in one line
    tma_names = {k for k in wire.REGISTRARS if _task_type(k, task_types) in tma}
    tma_ops = {op.index for op in plan.ops if wire.kernel_of(op) in tma_names}
    assert checked and checked == tma_ops - {op.index for op, _ in refused}, label
    assert all("no linear task count" in why for _, why in refused), refused


def test_the_h200_router_is_the_op_that_faulted_and_now_tiles_aligned(monkeypatch: pytest.MonkeyPatch) -> None:
    """task_type 155 param 2 is linear_swapAB_hopper's output: the 64-wide router took 64 one-column tasks."""
    assert _task_type("linear_swapAB_hopper", _task_types()) == "TASK_LINEAR_SWAPAB_HOPPER"
    assert re.search(r"TASK_LINEAR_SWAPAB_HOPPER = 155,", (RUNTIME / "include/mirage/persistent_kernel/"
                                                           "runtime_header.h").read_text())
    pk = _kernel(_load_persistent_kernel(monkeypatch))
    plan = build_v41_graph(_h200_config(), seq_len=64, max_new=8)
    tasks, refused = _drive(pk, plan)
    assert not refused
    routers = [(tb, outs) for op, name, tb, outs in tasks if op.name == "router_gate"]
    assert len(routers) == 4
    for tb, (out,) in routers:
        (t, imap), = [p for p in tb.inputs if p[0] is out]
        assert out.dims == (1, 64) and imap[0] == 1
        assert out.dims[1] // tb.grid[0] * out.itemsize % TMA_ALIGN == 0


@pytest.mark.parametrize("method", ["linear_layer", "linear_with_residual_layer"])
def test_the_sm90_linear_layers_refuse_a_misaligned_tiling_at_registration(monkeypatch: pytest.MonkeyPatch,
                                                                            method: str) -> None:
    """The H200 tiling (64 tasks over 64 columns) is refused on the CPU, before any descriptor is built."""
    pk = _kernel(_load_persistent_kernel(monkeypatch))
    x, weight, out = _dense((1, 2048), 2), _dense((64, 2048), 2), _dense((1, 64), 2)
    extra = {"residual": _dense((1, 64), 2)} if method == "linear_with_residual_layer" else {}
    with pytest.raises(AssertionError, match="multiple of 8"):
        getattr(pk, method)(input=x, weight=weight, output=out, grid_dim=(64, 1, 1), block_dim=wire.BLOCK, **extra)
    assert not pk.kn_graph.tasks
    getattr(pk, method)(input=x, weight=weight, output=out, grid_dim=(wire._linear_tasks(64), 1, 1),
                        block_dim=wire.BLOCK, **extra)
    assert [name for name, _ in pk.kn_graph.tasks] == [SM90_TASKS[method].register_name]
