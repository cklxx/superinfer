"""Wire a V4.1 `GraphPlan` into the copied Mirage `PersistentKernel` (MPKWIRE, docs/brief-mpkwire.md).

    resolve(plan) -> [(op, kernel, registrar)]       # CPU: every op to its registration function, or one-line refusal
    wire_plan(plan, weights, *, device) -> WiredKernel  # GPU-ONLY: buffers, PersistentKernel.<layer>, compile
    head_only(plan) -> GraphPlan                      # embedding + head: the one subplan every SM90 kernel covers
    python -m superinfer.mpk.adapters.mirage.wire --smoke DIR [--tokens 8]   # docs/mpk-v41-run.md "First smoke"

The interface is `REGISTRARS`: kernel name -> one function that registers one op through one `PersistentKernel`
layer method. An op's kernel name is `op.kernel`, or, for a glue op the plan emits with `kernel=None`, the name in
`GLUE_KERNELS`. `UNWIRED_GLUE` says, per remaining glue op, why no copied layer implements it on SM90.

Kernel facts are from the copied runtime (`superinfer/mpk/adapters/mirage/runtime`, mirage 63af900); line numbers are
persistent_kernel.py unless named:
* `moe_mul_sum_add_sm100` (moe_mul_sum_add_layer:2364) has no target_cc guard; its header
  tasks/blackwell/mul_sum_add_sm100.cuh is included by tasks/hopper/task_header.cuh:30 and is scalar CUDA computing
  residual + sum_k weight_k * input_k, which is moe_combine with residual = x_shared (shared_w2 already adds the stream).
* `argmax_partial_sm100` is the SM90 path: argmax_partial_layer:2629 registers it for target_cc 90 and 100, and
  tasks/hopper/task_header.cuh:26 includes tasks/blackwell/argmax_sm100.cuh (warp shuffles and a cutlass
  NamedBarrier, both SM90-legal). The generic `argmax_partial` is registered only below SM90.
`--compile-only` (no GPU, sm_90a, 2026-10-26) showed the native codegen emitting `argmax_partial_sm100_kernel` in an
SM90 build (test_rank0.cu line 199). `moe_mul_sum_add_sm100` has not been through codegen: the head-only subplan
does not contain it.

Importing this module imports neither torch nor Mirage. Everything that allocates, attaches, compiles or launches
runs inside `wire_plan` and `WiredKernel`, which are GPU-ONLY and were written without a device.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

PAGE_SIZE = 64
BLOCK = (128, 1, 1)

# Glue ops the plan emits with kernel=None that a copied layer does implement on SM90.
GLUE_KERNELS: dict[str, str] = {
    "moe_combine": "moe_mul_sum_add_sm100",
}

# Glue ops with kernel=None and no copied SM90 layer, with the candidate layer and why it does not fit. Each has a
# CR-WIRE-<op name> entry in docs/CHANGE-REQUESTS.md naming the runtime edits that would make it wireable.
UNWIRED_GLUE: dict[str, str] = {
    "attend_split": "paged_attention_split_kv_layer registers paged_attention_split_kv_hopper on SM90 (:1523), which "
                    "no tasks/hopper header implements, and it attends over the paged cache, not the top-k rows",
    "attend_merge": "paged_attention_split_kv_merge_layer needs the split pass's LSE, which the plan's partial lacks, "
                    "and its producer attend_split is unwired",
    "attn_inverse_rope": "dflash_norm_rope_layer is RMSNorm + forward NeoX RoPE, not the conjugate RoPE, and has no "
                         "SM90 TaskType (runtime_header.h has TASK_DFLASH_NORM_ROPE_SM100 only)",
    "router_topk": "V4.1 scoring_func is sqrtsoftplus with noaux_tc; moe_topk_softmax/sigmoid_routing_layer score "
                   "softmax/sigmoid and register sm100 tasks only",
    "index_logits": "v41_sm90_index_logits_fp8 has no task header in the copied runtime (v41_attention.SM90_TASKS)",
    "index_topk": "v41_sm90_index_topk_merge has no task header in the copied runtime (v41_attention.SM90_TASKS)",
}

# Plan weights whose rows are [gate | up] and feed a silu_mul: interleaved per silu task, as Qwen3Builder does.
_GATE_UP = {"mlp.w13", "shared_experts.w13"}


class WiringError(RuntimeError):
    """One line naming the op and the kernel (or input, or weight) that cannot be wired."""


def kernel_of(op: Any) -> str | None:
    return op.kernel or GLUE_KERNELS.get(op.name)


def _label(op: Any) -> str:
    return f"op {op.name}#{op.index} (layer {'-' if op.layer is None else op.layer})"


# -- dataflow: where each op input comes from ------------------------------------------------------------------------
# An input is the latest output of that name, or one of these. Anything else has no producer and is refused.
_META_INPUTS = {"tokens"}  # the runtime's input_tokens meta tensor
_DERIVED_INPUTS = {
    "q_a": "q_a_kv",  # the first q_lora_rank columns of q_a_kv (attn.py q_a_kv_swa_proj)
    "residual": "x",  # the residual stream as it stands
}


def _source(key: str, produced: set[str]) -> str:
    if key in produced or key in _META_INPUTS:
        return key
    if key in _DERIVED_INPUTS and _DERIVED_INPUTS[key] in produced:
        return _DERIVED_INPUTS[key]
    raise KeyError(key)


def resolve(plan: Any) -> list[tuple[Any, str, Callable[..., None]]]:
    """(op, kernel, registrar) for every op in order, or WiringError on the first op that cannot be wired."""
    steps, unwired = [], []
    for op in plan.ops:
        kernel = kernel_of(op)
        fn = REGISTRARS.get(kernel) if kernel else None
        if fn is None:
            unwired.append((op, kernel))
        else:
            steps.append((op, kernel, fn))
    if unwired:
        op, kernel = unwired[0]
        why = f": {UNWIRED_GLUE[op.name]}" if kernel is None and op.name in UNWIRED_GLUE else ""
        raise WiringError(f"MPK wiring: {_label(op)} kernel {kernel} has no registration function "
                          f"({len(unwired)} of {len(plan.ops)} plan ops unwired){why}")
    produced: set[str] = set()
    for op in plan.ops:
        for key in op.inputs:
            try:
                _source(key, produced)
            except KeyError:
                raise WiringError(f"MPK wiring: {_label(op)} kernel {kernel_of(op)} input {key} has no producer "
                                  "earlier in the plan") from None
        produced |= set(op.outputs)
    return steps


def unwired_kinds(plan: Any) -> list[str]:
    """Op names, sorted and unique, whose kernel has no registration function."""
    return sorted({op.name for op in plan.ops if REGISTRARS.get(kernel_of(op) or "") is None})


def head_only(plan: Any) -> Any:
    """The plan's embedding and head ops, re-indexed: token -> embed -> final norm -> lm_head -> argmax."""
    ops = [replace(op, index=i) for i, op in enumerate(op for op in plan.ops if op.stage in ("embed", "head"))]
    return replace(plan, ops=ops)


def _linear_tasks(out_dim: int) -> int:
    """Linear task count over `out_dim` output columns: models/utils.py grid_for_rmsnorm_linear_layer's rule."""
    if out_dim / 96 > 400 and out_dim % 256 == 0:
        return out_dim // 256
    for n in (96, 64):
        if out_dim % n == 0 and out_dim / n <= 400:
            return n
    raise WiringError(f"MPK wiring: no linear task count divides {out_dim} output columns (96, 64 or /256)")


# -- the registration functions: one op type each ------------------------------------------------------------------

def _embedding(w: _Wiring, op: Any) -> None:
    w.pk.embed_layer(input=w.input(op, "tokens"), weight=w.weight(op, "embed_tokens"), output=w.output(op, "x"),
                     grid_dim=(1, 1, 1), block_dim=BLOCK, input_source=1)


def _rmsnorm(w: _Wiring, op: Any) -> None:
    (src,), (dst,), (key,) = op.inputs, op.outputs, op.weights
    w.pk.rmsnorm_layer(input=w.input(op, src), weight=w.weight(op, key), output=w.output(op, dst),
                       grid_dim=(w.pk.max_num_batched_tokens, 1, 1), block_dim=BLOCK)


def _linear(w: _Wiring, op: Any) -> None:
    (src,), (dst,), (key,) = op.inputs, op.outputs, op.weights
    x, weight, out = w.input(op, src), w.weight(op, key), w.output(op, dst)
    if op.repeat > 1:  # wv_group: one task per o_group slice of the input, the weight rows and the output
        for xs, ws, ys in zip(w.pk.split(x, op.repeat, 1), w.pk.split(weight, op.repeat, 0),
                              w.pk.split(out, op.repeat, 1), strict=True):
            w.pk.linear_layer(input=xs, weight=ws, output=ys, grid_dim=(_linear_tasks(ys.dim(1)), 1, 1),
                              block_dim=BLOCK)
        return
    w.pk.linear_layer(input=x, weight=weight, output=out, grid_dim=(_linear_tasks(out.dim(1)), 1, 1),
                      block_dim=BLOCK)


def _linear_residual(w: _Wiring, op: Any) -> None:
    (src,) = [k for k in op.inputs if k != "residual"]
    (dst,), (key,) = op.outputs, op.weights
    residual = w.input(op, "residual")
    w.pk.linear_with_residual_layer(input=w.input(op, src), weight=w.weight(op, key), residual=residual,
                                    output=w.output(op, dst), grid_dim=(_linear_tasks(residual.dim(1)), 1, 1),
                                    block_dim=BLOCK)


def _silu_mul(w: _Wiring, op: Any) -> None:
    (src,), (dst,) = op.inputs, op.outputs
    x = w.input(op, src)
    w.pk.silu_mul_layer(input=x, output=w.output(op, dst), grid_dim=(_linear_tasks(x.dim(1)) // 2, 1, 1),
                        block_dim=BLOCK)


def _paged_attention(w: _Wiring, op: Any) -> None:
    out = w.output(op, "attn_out")
    k_cache, v_cache = w.kv_cache(op, "k_cache"), w.kv_cache(op, "v_cache")
    w.pk.paged_attention_layer(input=w.input(op, "qkv"), k_cache=k_cache, v_cache=v_cache,
                               q_norm=w.weight(op, "q_norm.weight"), k_norm=w.weight(op, "kv_norm.weight"),
                               cos_pos_embed=w.weight(op, "cos"), sin_pos_embed=w.weight(op, "sin"), output=out,
                               grid_dim=(w.pk.max_num_batched_requests, k_cache.dim(2), 1), block_dim=BLOCK,
                               rotary_dim=w.plan.derived["qk_rope_head_dim"][0])


def _moe_w13(w: _Wiring, op: Any) -> None:
    out = w.output(op, "expert_gate_up")
    w.pk.moe_w13_linear_layer(input=w.input(op, "x_norm"), weight=w.weight(op, "experts.w13"),
                              moe_routing_indices=w.input(op, "routing_indices"), moe_mask=w.input(op, "moe_mask"),
                              output=out, grid_dim=(_linear_tasks(out.dim(2)), 1, 1), block_dim=BLOCK)


def _moe_silu_mul(w: _Wiring, op: Any) -> None:
    x = w.input(op, "expert_gate_up")
    w.pk.moe_silu_mul_layer(input=x, output=w.output(op, "expert_act"), grid_dim=(x.dim(0), x.dim(1), 1),
                            block_dim=BLOCK)


def _moe_w2(w: _Wiring, op: Any) -> None:
    out = w.output(op, "expert_out")
    w.pk.moe_w2_linear_layer(input=w.input(op, "expert_act"), weight=w.weight(op, "experts.w2"),
                             moe_routing_indices=w.input(op, "routing_indices"), moe_mask=w.input(op, "moe_mask"),
                             output=out, grid_dim=(_linear_tasks(out.dim(2)), 1, 1), block_dim=BLOCK)


def _moe_combine(w: _Wiring, op: Any) -> None:
    out = w.output(op, "x")
    w.pk.moe_mul_sum_add_layer(input=w.input(op, "expert_out"), weight=w.input(op, "topk_weight"),
                               residual=w.input(op, "x_shared"), output=out,
                               grid_dim=(_linear_tasks(out.dim(1)), 1, 1), block_dim=BLOCK)


def _argmax_partial(w: _Wiring, op: Any) -> None:
    value = w.output(op, "partial_value")
    index = w.output(op, "partial_index", integer=True)
    w.pk.argmax_partial_layer(input=w.input(op, "logits"), output=(value, index), grid_dim=(value.dim(1), 1, 1),
                              block_dim=BLOCK, vocab_size=w.plan.derived["vocab_size"][0])


def _argmax_reduce(w: _Wiring, op: Any) -> None:
    w.pk.argmax_reduce_layer(input=(w.input(op, "partial_value"), w.input(op, "partial_index")),
                             output=w.output_tokens(op), grid_dim=(1, 1, 1), block_dim=BLOCK)


REGISTRARS: dict[str, Callable[[_Wiring, Any], None]] = {
    "embedding": _embedding,
    "rmsnorm_hopper": _rmsnorm,
    "linear_swapAB_hopper": _linear,
    "linear_swapAB_with_residual_hopper": _linear_residual,
    "silu_mul": _silu_mul,
    "paged_attention_hopper": _paged_attention,
    "moe_w13_linear_sm90": _moe_w13,
    "moe_silu_mul": _moe_silu_mul,
    "moe_w2_linear_sm90": _moe_w2,
    "moe_mul_sum_add_sm100": _moe_combine,
    "argmax_partial_sm100": _argmax_partial,
    "argmax_reduce": _argmax_reduce,
}


# -- GPU-ONLY below: written without a device ------------------------------------------------------------------------

class _Wiring:
    """What a registration function sees: the PersistentKernel and the plan's buffers by name."""

    def __init__(self, pk: Any, pkm: Any, torch: Any, plan: Any, weights: Mapping[tuple[int, str], Any],
                 meta: dict[str, Any]) -> None:
        self.pk, self.pkm, self.torch, self.plan, self.weights, self.meta = pk, pkm, torch, plan, weights, meta
        self.env: dict[str, Any] = {}
        self.q_lora_rank = plan.derived["q_lora_rank"][0]

    @staticmethod
    def _name(op: Any, key: str) -> str:
        safe = "".join(c if c.isalnum() else "_" for c in key)
        return f"op{op.index}_{op.name}_{safe}"

    def input(self, op: Any, key: str) -> Any:
        try:
            source = _source(key, set(self.env))
        except KeyError:
            raise WiringError(f"MPK wiring: {_label(op)} input {key} has no producer earlier in the plan") from None
        if source == "tokens":
            return self.pk.attach_input(torch_tensor=self.meta["input_tokens"], name="input_token")
        if key == "q_a":
            return self.pk.narrow(self.env["q_a_kv"], 1, 0, self.q_lora_rank)
        return self.env[source]

    def output(self, op: Any, key: str, *, integer: bool = False) -> Any:
        t = self.pk.new_tensor(dims=tuple(op.outputs[key]), dtype=self.pkm.int64 if integer else self.pkm.bfloat16,
                               name=self._name(op, key), io_category="cuda_tensor")
        self.env[key] = t
        return t

    def output_tokens(self, op: Any) -> Any:
        t = self.pk.attach_input(torch_tensor=self.meta["output_tokens"], name="output_token")
        self.env["token"] = t
        return t

    def weight(self, op: Any, key: str) -> Any:
        tensor = self.weights.get((op.index, key))
        if tensor is None:
            raise WiringError(f"MPK wiring: {_label(op)} kernel {kernel_of(op)} weight {key} was not loaded")
        if key in _GATE_UP:  # [w1 | w3] -> per silu task [w1_c | w3_c]
            half = tensor.shape[0] // 2
            gate = self.pk.attach_input(torch_tensor=tensor[:half], name=self._name(op, key + "_gate"))
            up = self.pk.attach_input(torch_tensor=tensor[half:], name=self._name(op, key + "_up"))
            return self.pk.shuffle_tensors([gate, up], 0, _linear_tasks(tensor.shape[0]) // 2, self._name(op, key))
        return self.pk.attach_input(torch_tensor=tensor, name=self._name(op, key))

    def kv_cache(self, op: Any, key: str) -> Any:
        _, kv_heads, head_dim = op.buffers[key]
        cache = self.torch.zeros((self.pk.max_num_pages, PAGE_SIZE, kv_heads, head_dim), dtype=self.torch.bfloat16,
                                 device=self.meta["tokens"].device)
        return self.pk.attach_input(torch_tensor=cache, name=self._name(op, key))


def fuse_weights(plan: Any, pmap: Any, tensors: dict[str, Any]) -> dict[tuple[int, str], Any]:
    """GPU-ONLY. (op index, weight key) -> one bf16 device tensor of the plan's shape, from the uploaded checkpoint
    tensors. Many tensors feeding one weight concatenate along dim 0 in `pmap.entries` order; each source is freed
    as soon as its weight is built."""
    import torch

    groups: dict[tuple[int, str], list[str]] = {}
    for name, (index, key) in pmap.entries.items():
        groups.setdefault((index, key), []).append(name)
    out = {}
    for (index, key), names in groups.items():
        op = plan.ops[index]
        shape = tuple(op.weights[key])
        if op.repeat > 1:
            shape = (op.repeat * shape[0], *shape[1:])
        missing = [n for n in names if n not in tensors]
        if missing:
            raise WiringError(f"MPK wiring: {_label(op)} weight {key} misses checkpoint tensor {missing[0]}")
        parts = [tensors.pop(n) for n in names]
        # row-major sources with equal trailing dims: flat concatenation is concatenation along dim 0
        fused = parts[0] if len(parts) == 1 else torch.cat([p.reshape(-1) for p in parts])
        if fused.numel() != _numel(shape):
            raise WiringError(f"MPK wiring: {_label(op)} weight {key} has {fused.numel()} elements, plan shape {shape}")
        out[(index, key)] = fused.to(torch.bfloat16).reshape(shape).contiguous()
        del parts, fused
    return out


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


class WiredKernel:
    """GPU-ONLY. A compiled offline PersistentKernel for one request row.

    One launch prefills the prompt and decodes greedily to `max_seq_length`. `next_token(history)` serves a greedy
    continuation from the last launch when `history` is a prefix of it, so a request costs one launch; any other
    history re-initialises the request and launches again.
    """

    def __init__(self, pk: Any, torch: Any, meta: dict[str, Any], output_dir: str, max_seq_length: int) -> None:
        self.pk, self.torch, self.meta, self.output_dir = pk, torch, meta, output_dir
        self.max_seq_length = max_seq_length
        self.launches = 0
        self._sequence: list[int] = []

    def _reinit(self) -> None:
        """The compile() init_func call again (persistent_kernel.py compile), with the task graph it saved."""
        pk = self.pk
        order = ["step", "tokens", "input_tokens", "output_tokens", "num_new_tokens", "prompt_lengths",
                 "qo_indptr_buffer"]
        for g in range(len(pk.kv_groups)):
            order += [f"paged_kv_indptr_buffer_{g}", f"paged_kv_indices_buffer_{g}",
                      f"paged_kv_last_page_len_buffer_{g}", f"paged_kv_indices_snapshot_{g}"]
        pk.init_func([pk.meta_tensors[k].data_ptr() for k in order], 0, pk.mpi_rank, pk.num_workers,
                     pk.num_local_schedulers, pk.num_remote_schedulers, pk.max_seq_length, pk.total_num_requests,
                     pk.eos_token_id, pk.allocate_nvshmem_teams, list(pk._model_tensors),
                     [t.data_ptr() for t in pk._model_tensors.values()],
                     str(Path(self.output_dir) / f"task_graph_rank{pk.mpi_rank}.json"),
                     [g.block_size for g in pk.kv_groups], [g.window_size for g in pk.kv_groups])

    def generate(self, prompt: list[int]) -> list[int]:
        """Prompt plus its greedy continuation, as the device wrote it into the tokens row."""
        if not 0 < len(prompt) < self.max_seq_length:
            raise RuntimeError(f"MPK wiring: prompt of {len(prompt)} tokens outside [1, {self.max_seq_length})")
        m = self.meta
        m["tokens"].zero_()
        m["tokens"][0, :len(prompt)] = self.torch.tensor(prompt, dtype=self.torch.int64)
        m["prompt_lengths"].fill_(len(prompt))
        m["step"].zero_()
        m["num_new_tokens"].fill_(1)
        if self.launches:
            self._reinit()
        self.pk()
        self.torch.cuda.synchronize()
        self.launches += 1
        end = int(m["step"][0]) + 1
        return [int(t) for t in m["tokens"][0, :end].tolist()]

    def next_token(self, history: list[int]) -> int:
        n = len(history)
        if not (n < len(self._sequence) and self._sequence[:n] == history):
            self._sequence = self.generate(history)
            if n >= len(self._sequence):
                raise RuntimeError(f"MPK wiring: the device stopped at {len(self._sequence)} tokens, before "
                                   f"position {n}")
        return self._sequence[n]


def _meta_tensors(torch: Any, max_seq_length: int, max_num_pages: int, device: str) -> dict[str, Any]:
    """One request row, one batched token: mpk.py compensate_meta_tensors' defaults at those sizes. The indices
    snapshot is passed too, so PersistentKernel does not allocate it itself (persistent_kernel.py:519)."""
    def i32(*shape: int, fill: int = 0) -> Any:
        return torch.full(shape, fill, dtype=torch.int32, device=device)

    def i64(*shape: int) -> Any:
        return torch.zeros(shape, dtype=torch.int64, device=device)

    return {"step": i32(1), "tokens": i64(1, max_seq_length), "input_tokens": i64(1, 1), "output_tokens": i64(1, 1),
            "num_new_tokens": i32(1, fill=1), "prompt_lengths": i32(1), "qo_indptr_buffer": i32(2),
            "paged_kv_indptr_buffer": i32(2), "paged_kv_indices_buffer": i32(max_num_pages),
            "paged_kv_last_page_len_buffer": i32(1), "paged_kv_indices_snapshot": i32(max_num_pages)}


def wire_plan(plan: Any, weights: Mapping[tuple[int, str], Any], *, device: str,
              max_seq_length: int | None = None) -> WiredKernel:
    """GPU-ONLY. Register every plan op through REGISTRARS on one offline PersistentKernel and compile it.

    `weights`: (op index, weight key) -> bf16 device tensor of the plan's shape (`fuse_weights`), plus
    (op index, "cos"/"sin") for a paged attention op. `max_seq_length` defaults to seq_len + max_new.
    Refuses, before touching the device, any plan `resolve` refuses.
    """
    steps = resolve(plan)
    if plan.batch != 1:
        raise WiringError(f"MPK wiring: plan batch {plan.batch}; rmsnorm_hopper asserts batch 1 (task_register.cc)")
    import tempfile

    import torch

    from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu

    index = torch.device(device).index or 0
    torch.cuda.set_device(index)
    length = max_seq_length or plan.seq_len + plan.max_new
    pk, meta = _register(plan, steps, weights, length=length, device="cuda",
                         configuration=get_configurations_from_gpu(index))
    output_dir = tempfile.mkdtemp(prefix="mpk-v41-")
    pk.compile(output_dir=output_dir)
    return WiredKernel(pk, torch, meta, output_dir, length)


def _register(plan: Any, steps: list[tuple[Any, str, Callable[..., None]]], weights: Mapping[tuple[int, str], Any],
              *, length: int, device: str, configuration: tuple[int, int]) -> tuple[Any, dict[str, Any]]:
    """One offline PersistentKernel with every step registered; meta tensors on `device`."""
    import torch

    from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm

    pages = -(-length // PAGE_SIZE)
    meta = _meta_tensors(torch, length, pages, device)
    workers, schedulers = configuration
    pk = pkm.PersistentKernel(
        mode="offline", world_size=1, mpi_rank=0, num_workers=workers, num_local_schedulers=schedulers,
        num_remote_schedulers=0, max_seq_length=length, max_num_batched_requests=1, max_num_batched_tokens=1,
        max_num_pages=pages, page_size=PAGE_SIZE, meta_tensors=meta, profiler_tensor=None, trace_name="",
        spec_decode_config=None, use_cutlass_kernel=True)
    wiring = _Wiring(pk, pkm, torch, plan, weights, meta)
    for op, _kernel, register in steps:
        register(wiring, op)
    return pk, meta


# -- the first smoke (docs/mpk-v41-run.md) ---------------------------------------------------------------------------

def smoke(root: Path, tokens: int, prompt: list[int]) -> int:
    """GPU-ONLY. The full plan's refusal, then the head-only subplan wired, compiled, launched and checked."""
    import torch

    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.builders.bind import bind_runtime
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.weights import map_parameters, open_checkpoint
    from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu

    index = open_checkpoint(root)
    cfg = index.config
    vocab = cfg.get("text_config", cfg)["vocab_size"]
    workers, _ = get_configurations_from_gpu(0)
    tasks = workers if vocab % workers == 0 else 1
    plan = build_v41_graph(cfg, seq_len=len(prompt), max_new=tokens, argmax_tasks=tasks)
    print(f"SMOKE full plan: {len(plan.ops)} ops, {plan.param_bytes / 1e9:.2f} GB")
    try:
        bind_runtime(plan, device="mirage", max_batch_size=1, max_model_len=len(prompt) + tokens,
                     weights=map_parameters(index, plan))
        print("SMOKE full plan: bound (unexpected: unwired ops remain)")
    except RuntimeError as exc:  # WiringError is one
        print(f"SMOKE full plan refused: {exc}")

    head = head_only(plan)
    runtime = bind_runtime(head, device="mirage", max_batch_size=1, max_model_len=len(prompt) + tokens,
                           weights=map_parameters(index, head))
    report = load_checkpoint(root, runtime.load_weight)
    print(f"SMOKE head plan: {len(head.ops)} ops, loaded {report.tensors} tensors")
    print(f"SMOKE runtime {runtime.metrics()['runtime']}")
    # The synthetic writer stores zeros for tensors over 1 MB (embed, head): seed them so the argmax means something.
    g = torch.Generator(device=runtime.device).manual_seed(0)
    for name in ("embed.weight", "head.weight", "norm.weight"):
        t = runtime.tensors[name]
        t.copy_(torch.randn(t.shape, generator=g, device=t.device, dtype=torch.float32).to(t.dtype)
                * (1.0 if name == "norm.weight" else 0.02))
    embed, norm, lm = (runtime.tensors[n].float() for n in ("embed.weight", "norm.weight", "head.weight"))

    def reference(token: int) -> tuple[int, float]:
        x = embed[token]
        x = x * torch.rsqrt(x.pow(2).mean() + 1e-6) * norm
        logits = lm @ x
        top = torch.topk(logits, 2).values
        return int(logits.argmax()), float(top[0] - top[1])

    def run(ids: list[int]) -> list[int]:
        out = [int(runtime.prefill(0, ids).argmax())]
        while len(out) < tokens:
            out.append(int(runtime.decode([0], [out[-1]], [len(ids) + len(out) - 1])[0].argmax()))
        runtime.free(0)
        return out

    def expected(ids: list[int]) -> tuple[list[int], list[float]]:
        want, margins, last = [], [], ids[-1]
        for _ in range(tokens):
            last, margin = reference(last)
            want.append(last)
            margins.append(round(margin, 4))
        return want, margins

    # The second prompt differs, so it cannot be served from the first launch: it re-initialises and relaunches.
    ok = runtime.metrics()["runtime"] == "mirage"
    for ids in (prompt, [*prompt[:-1], (prompt[-1] + 1) % vocab]):
        got = run(ids)
        want, margins = expected(ids)
        print(f"SMOKE prompt {ids}: device {got}")
        print(f"SMOKE prompt {ids}: reference {want}  (fp32, top-2 logit margins {margins})")
        ok &= got == want
    print(f"SMOKE launches {runtime.metrics()['launches']} (expect 2)")
    print(f"SMOKE {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


class _Compiled(Exception):
    """nvcc returned 0: compile-only stops here, before PersistentKernel loads the launcher and calls init_func."""


def compile_only(root: Path, tokens: int, prompt: list[int], *, target_cc: int, num_sms: int) -> int:
    """No GPU. Wire the head-only subplan exactly as `smoke` does, on CPU tensors, and run PersistentKernel.compile
    up to and including nvcc: codegen of test_rank0.cu, the task graph json, the sm_90a build. Never launches.

    Stubbed inside this function only, restored on return: torch.cuda.get_device_properties, the one device read
    in the runtime (persistent_kernel.py:536, and _native/utils.py get_configurations_from_gpu for the SM count),
    and persistent_kernel.subprocess.check_call, wrapped to stop after nvcc succeeds.
    """
    import shutil
    import tempfile
    import types

    import torch

    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.weights import map_parameters, open_checkpoint
    from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm
    from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu

    print("COMPILE-ONLY: offline, not a launch")
    props = types.SimpleNamespace(major=target_cc // 10, minor=target_cc % 10, multi_processor_count=num_sms,
                                  name=f"stub sm_{target_cc} ({num_sms} SMs)", total_memory=0)
    output_dir = Path(tempfile.mkdtemp(prefix="mpk-v41-compile-only-"))
    real_props, real_call = torch.cuda.get_device_properties, pkm.subprocess.check_call

    def nvcc_then_stop(cmd: list[str], *args: Any, **kw: Any) -> int:
        print(f"COMPILE-ONLY nvcc: {' '.join(cmd[:2])} ... ({len(cmd)} args)")
        real_call(cmd, *args, **kw)  # pkm.subprocess is the subprocess module itself
        so = cmd[cmd.index("-o") + 1]
        shutil.copy(so, output_dir / Path(so).name)
        raise _Compiled

    torch.cuda.get_device_properties = lambda *a, **k: props
    pkm.subprocess.check_call = nvcc_then_stop
    try:
        configuration = get_configurations_from_gpu(0)
        index = open_checkpoint(root)
        cfg = index.config
        vocab = cfg.get("text_config", cfg)["vocab_size"]
        tasks = configuration[0] if vocab % configuration[0] == 0 else 1
        head = head_only(build_v41_graph(cfg, seq_len=len(prompt), max_new=tokens, argmax_tasks=tasks))
        pmap = map_parameters(index, head)
        tensors: dict[str, Any] = {}
        dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}

        def keep(name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> None:
            if name in pmap.entries:
                tensors[name] = torch.frombuffer(data, dtype=dtypes[dtype]).reshape(shape).clone()

        load_checkpoint(root, keep)
        steps = resolve(head)
        print(f"COMPILE-ONLY head plan: {len(head.ops)} ops ({', '.join(k for _, k, _ in steps)}), "
              f"{len(tensors)} tensors, workers/schedulers {configuration}, argmax tasks {tasks}")
        pk, _ = _register(head, steps, fuse_weights(head, pmap, tensors), length=len(prompt) + tokens,
                          device="cpu", configuration=configuration)
        try:
            pk.compile(output_dir=str(output_dir))
        except _Compiled:
            pass
        else:
            print("COMPILE-ONLY: compile returned without reaching nvcc")
            return 1
        finally:
            pk.__finalized__ = True  # nothing was loaded, so there is nothing to finalize
    finally:
        torch.cuda.get_device_properties, pkm.subprocess.check_call = real_props, real_call
    cu = output_dir / "test_rank0.cu"
    graph = output_dir / "task_graph_rank0.json"
    sos = sorted(output_dir.glob("*.so"))
    print(f"COMPILE-ONLY {cu}: {len(cu.read_text().splitlines())} lines")
    print(f"COMPILE-ONLY {graph}: {graph.stat().st_size} bytes")
    for so in sos:
        print(f"COMPILE-ONLY {so}: {so.stat().st_size} bytes")
    print("COMPILE-ONLY PASS" if sos else "COMPILE-ONLY FAIL: no .so")
    return 0 if sos else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m superinfer.mpk.adapters.mirage.wire", description=__doc__.splitlines()[0])
    p.add_argument("--smoke", type=Path, metavar="DIR", help="GPU-ONLY: first smoke on a synthetic checkpoint")
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--prompt", default="0", help="comma-separated prompt ids")
    p.add_argument("--coverage", type=Path, metavar="CONFIG", help="CPU: wired/total ops of a config.json plan")
    p.add_argument("--compile-only", type=Path, metavar="DIR",
                   help="no GPU: wire the head-only smoke subplan and stop after nvcc; never launches")
    p.add_argument("--target-cc", type=int, default=90)
    p.add_argument("--num-sms", type=int, default=132)
    a = p.parse_args(argv)
    if a.coverage:
        from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

        plan = build_v41_graph(json.loads(a.coverage.read_text()), seq_len=2048, max_new=256)
        wired = sum(1 for op in plan.ops if REGISTRARS.get(kernel_of(op) or "") is not None)
        counts: dict[str, int] = {}
        for op in plan.ops:
            if REGISTRARS.get(kernel_of(op) or "") is None:
                counts[op.name] = counts.get(op.name, 0) + 1
        print(json.dumps({"ops": len(plan.ops), "wired": wired, "unwired": counts}))
        return 0
    if a.compile_only:
        return compile_only(a.compile_only, a.tokens, [int(t) for t in a.prompt.split(",")], target_cc=a.target_cc,
                            num_sms=a.num_sms)
    if a.smoke:
        return smoke(a.smoke, a.tokens, [int(t) for t in a.prompt.split(",")])
    p.error("one of --smoke, --compile-only or --coverage")
    return 2


if __name__ == "__main__":
    sys.exit(main())
