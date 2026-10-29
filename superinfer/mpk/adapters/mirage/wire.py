"""Wire a V4.1 `GraphPlan` into the copied Mirage `PersistentKernel` (MPKWIRE, docs/brief-mpkwire.md).

    resolve(plan) -> [(op, kernel, registrar)]       # CPU: every op to its registration function, or one-line refusal
    wire_plan(plan, weights, *, device) -> WiredKernel  # GPU-ONLY: buffers, PersistentKernel.<layer>, compile
    head_only(plan) -> GraphPlan                      # embedding + head: the one subplan every SM90 kernel covers
    python -m superinfer.mpk.adapters.mirage.wire --smoke DIR [--tokens 8]   # docs/mpk-v41-run.md "First smoke"
    python -m superinfer.mpk.adapters.mirage.wire --register-only DIR|CONFIG  # no GPU: every op registered natively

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
* The six V4.1 glue kinds (GLUE6, docs/glue6-summary.md) run SIMT tasks superinfer wrote, in tasks/hopper/v41_*.cuh,
  registered natively by scripts/mirage-native-patches/0001-v41-sm90-glue-tasks.patch (graph.cc, task_register.cc,
  runtime.cc; TaskType 165-170) and from Python by the `PersistentKernel.v41_*_layer` methods. They were checked
  against the numpy references on an SM89 card (tests/mpk/test_glue6_device.py), not on an H200.
  attend_split, attend_merge and attn_inverse_rope do not collapse into the registered paged_attention_hopper:
  window and sink run only at cc 100 (persistent_kernel.py:1426) and V4.1 needs the sink; its kernel static_asserts
  PAGE_SIZE % 64 == 0 (multitoken_paged_attention_hopper.cuh:80, :276), so a page-size-1 table cannot gather the
  top-k rows; and it rotates Q/K forward only (:532, :552), with no conjugate rotation of the output.
* The V4.1 KV front end (glue6-fe, docs/glue6-fe-summary.md) runs SIMT tasks in tasks/hopper/v41_*.cuh on the shared
  helpers of v41_kv_common_hopper.cuh, registered natively by
  scripts/mirage-native-patches/0002-v41-sm90-front-end-tasks.patch (TaskType 171-175). They were checked against
  DeepInfer's unfused references on an SM89 card (tests/mpk/test_glue6_fe_device.py), not on an H200.
`--compile-only` (no GPU, sm_90a, 2026-10-26) showed the native codegen emitting `argmax_partial_sm100_kernel` in an
SM90 build (test_rank0.cu line 199). `moe_mul_sum_add_sm100` has not been through codegen: the head-only subplan
does not contain it.

Importing this module imports neither torch nor Mirage. Everything that allocates, attaches, compiles or launches
runs inside `wire_plan` and `WiredKernel`, which are GPU-ONLY and were written without a device.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from superinfer.mpk import port
from superinfer.mpk.adapters.mirage import diagnostic
import re

from superinfer.mpk.builders import dspark_draft, dspark_graph, dspark_heads, dspark_step
from superinfer.mpk.dspark_cap import cap_threshold
from superinfer.mpk.port import WiringError

PAGE_SIZE = 64
BLOCK = (128, 1, 1)
TMA_COLS = 8  # bf16 columns in 16 bytes: a TMA descriptor's base and strides are multiples of 16 bytes
# The SM90 MoE linear task splits two ways. grid.x walks the active experts: the runtime sets expert_offset = bid.x
# (Mirage runtime.cc:358) and the task steps it by an EXPERT_STRIDE that register_moe_linear_sm90_task hardcodes
# (task_register.cc:3664, `w13_linear ? 5 : 4`), so grid.x must equal that stride or experts are skipped (fewer) or
# recomputed (more). grid.y cuts the output columns: the weight's map (-1, 1, -1) and the output's (-1, 2, -1)
# (persistent_kernel.py moe_w13_linear_layer / moe_w2_linear_layer). The upstream Hopper demo gives each task one
# 64-row MMA tile (demo_30B_A3B_hopper.py: grid (5, 24, 1) and (4, 32, 1)).
SM90_MOE_EXPERT_STRIDE = {"moe_w13_linear_sm90": 5, "moe_w2_linear_sm90": 4}
MOE_TILE_COLS = 64  # moe_linear_swapAB_hopper.cuh OUTPUT_ATOM_SIZE

# Glue ops the plan emits with kernel=None that a runtime task implements on SM90. Paths are under
# superinfer/mpk/runtime/tasks/; the v41_* tasks are superinfer's (GLUE6), the others copied.
GLUE_KERNELS: dict[str, str] = {
    "moe_combine": "moe_mul_sum_add_sm100",  # blackwell/mul_sum_add_sm100.cuh:26, scalar, in the hopper header
    "router_topk": "v41_router_topk_sm90",  # hopper/v41_router_topk_hopper.cuh:40
    "attn_inverse_rope": "v41_inverse_rope_sm90",  # hopper/v41_inverse_rope_hopper.cuh:39
    "attend_split": "v41_sparse_mla_split_sm90",  # hopper/v41_sparse_mla_hopper.cuh:40
    "attend_merge": "v41_sparse_mla_merge_sm90",  # hopper/v41_sparse_mla_hopper.cuh:140
    "index_logits": "v41_index_logits_sm90",  # hopper/v41_index_hopper.cuh:45
    "index_topk": "v41_index_topk_sm90",  # hopper/v41_index_hopper.cuh:106
    "swa_kv_store": "v41_swa_kv_store_sm90",  # hopper/v41_swa_kv_store_hopper.cuh:36
    "kv_gather": "v41_kv_gather_sm90",  # hopper/v41_kv_gather_hopper.cuh:40
    "index_q_prep": "v41_index_q_prep_sm90",  # hopper/v41_index_q_prep_hopper.cuh:33
    "index_k_store": "v41_index_k_store_sm90",  # hopper/v41_index_k_store_hopper.cuh:35
    "kv_compress": "v41_kv_compress_sm90",  # hopper/v41_kv_compress_hopper.cuh:43
    # a tensor-parallel rank plan's inserted ops (builders/tp_shard.py): the stream's and the slotted argmax's
    # allreduce run the runtime's NVLS tile allreduce (hopper/allreduce.cuh, bf16), the argmax's byte-lane slots
    # superinfer's task (hopper/v41_argmax_slots_hopper.cuh, patch 0006)
    "allreduce": "nvshmem_tile_allreduce",
    "argmax_allreduce": "nvshmem_tile_allreduce",
    "argmax_pack": "v41_argmax_slots_sm90",
    "argmax_unpack": "v41_argmax_slots_sm90",
    # the host-resident Engram module (builders/engram.py build_engram_host_plan; hopper/v41_engram_hopper.cuh,
    # patch 0008); the projection runs on the linear tasks (BF16 linear_swapAB_hopper or v41_linear_packed_sm90)
    "engram_hash": "v41_engram_hash_sm90",
    "engram_gather": "v41_engram_gather_host_sm90",
    "engram_projection": "v41_engram_projection",
    "engram_gate": "v41_engram_gate_sm90",
    # the decoder's window producer (builders/engram.py build_ngram_op): TaskType 190, its own native patch
    "engram_ngram": "v41_engram_ngram_sm90",
    # the DSpark heads module (builders/dspark_heads.py; hopper/v41_dspark_hopper.cuh, patch 0009); main_proj,
    # main_norm and the Markov head run on the linear, rmsnorm, embedding and argmax tasks
    "dspark_features": "v41_dspark_features_sm90",
    "dspark_confidence": "v41_dspark_confidence_sm90",
    # the DSpark step module (builders/dspark_step.py): verify, commit and the verify batch run on the speculative
    # tasks the hopper header includes since 3dfeb06; the golden token's gather is patch 0010
    "dspark_verify": "mtp_verify_strict",
    "dspark_commit": "mtp_accept_commit",
    "dspark_golden": "v41_dspark_golden_sm90",
    "dspark_accept": "v41_dspark_accept_sm90",  # the step graph's verify, prefill count, golden and position
    "dspark_collect": "v41_dspark_collect_sm90",  # the golden token and the drafts -> the chain and the drafts
    "dspark_draft_scatter": "mtp_token_scatter",
    "dspark_confidence_scatter": "mtp_float_scatter",
    "dspark_prepare_verify": "mtp_prepare_verify",
    "dspark_handoff": "eagle3_commit",  # the step graph's handoff to MPK_SPEC_DECODE's prepare_next_batch
    # the hyper-connection trunk (builders/deepseek_v4_1.py _hc_site, _hc_post; hopper/v41_hc_hopper.cuh, patch 0011)
    "hc_expand": "v41_hc_expand_sm90",
    "hc_pre_apply": "v41_hc_pre_apply_sm90",
    "hc_prenorm": "v41_hc_prenorm_sm90",
    "hc_split_mixes": "v41_hc_mixes_sm90",
    "hc_sinkhorn": "v41_hc_mixes_sm90",
    "hc_post": "v41_hc_post_sm90",
}
# Rank-plan tensors a collective reads or writes: NVLS one-shot pull reduces through the symmetric heap, so they
# are NVSHMEM tensors, not cuda_tensor buffers.
_SYMMETRIC = {"x_partial", "x", "argmax_slots"}
ALLREDUCE_TILE_COLS = 128  # columns per tile-allreduce task: 5120 -> 40 tasks; MPK_ALLREDUCE_TILE_COLS overrides it
# MPK_ALLREDUCE selects the collective: "nvls" (default) is the NVLS one-shot tile allreduce; "allgather" is the
# runtime's NVSHMEM put allgather + local reduction, which needs no NVLink multicast. allgather is UNTESTED on SM90.
# "oneshot" (patch 0030) puts each tile to every peer and sums locally in the same task: no multicast, one hop.
ALLREDUCE_STRATEGIES = ("nvls", "allgather", "oneshot")

# Glue ops with kernel=None and no SM90 task, with why. Empty since glue6-fe: the five front-end kinds glue6-kv
# planned (window store, row gather, index-query prep, index-K store, compressor) have tasks, and `plan_gaps` is empty.
UNWIRED_GLUE: dict[str, str] = {}

# V4.1 constants the wiring needs that the plan does not carry as dimensions.
V41_ROPE_INTERLEAVED = True  # superinfer/kernels/fused/rope_cast.py: the SM90 inverse RoPE is interleaved
# heads per attend_merge task (grid.x = heads / ATTN_MERGE_HEADS): a head's merge reads only its own partials, so the
# grid spreads the same sums over more tasks (16 heads a rank: 8 tasks a row, 4070 cold 4.90 -> 2.33 us a task)
ATTN_MERGE_HEADS = 2

# The V4.1 glue ops that read a RoPE table, and the tables: DeepInfer's (hugging_face/config.py _win_spec,
# _compress_spec; layers/rotary_embedding.py). A window-only layer rotates at rope_theta, base RoPE (the gpt-level
# rope_variant "base"); a compressed layer, its compressor and its indexer at compress_rope_theta, YaRN when the
# config has rope_scaling (mscale False, so unit magnitude). fp32 throughout, positions 0..max_seq_length - 1.
V41_ROPE_OPS = ("swa_kv_store", "attend_split", "attn_inverse_rope", "kv_compress", "index_q_prep", "index_k_store")


def v41_rope_kind(plan: Any, op: Any) -> tuple[str | None, str]:
    """(None, "window" | "compressed") for `op`'s layer, or (why the plan cannot give its table, "")."""
    from superinfer.mpk.builders.v41_rope import rope_kind

    return rope_kind(plan, op.layer)


def v41_rope_tables(torch: Any, plan: Any, kind: str, length: int) -> tuple[Any, Any]:
    """(cos, sin), each fp32 [length, qk_rope_head_dim / 2]: row p, column i is the rotation of pair i at p. The
    angle p * inv_freq[i] is float64 and rounded once, after cos/sin, as the CPU reference's _rotate does: a float32
    angle drifts by about p * 2^-24 rad (2.4e-3 to 3.4e-3 in cos at p = 65535, near a BF16 ulp)."""
    from superinfer.mpk.builders.v41_rope import rope_inv_freq

    inv_freq = rope_inv_freq(torch, plan.derived, kind, torch.float64)
    angle = torch.outer(torch.arange(length, dtype=torch.float64), inv_freq)
    return angle.cos().float().contiguous(), angle.sin().float().contiguous()


# Plan weights whose rows are [gate | up] and feed a silu_mul: interleaved per silu task, as Qwen3Builder does.
_GATE_UP = {"mlp.w13", "shared_experts.w13"}
_PK_DTYPES = {"bf16": "bfloat16", "fp32": "float32", "int32": "int32", "int64": "int64", "uint8": "uint8"}


def kernel_of(op: Any) -> str | None:
    return op.kernel or GLUE_KERNELS.get(op.name)


def _label(op: Any) -> str:
    return f"op {op.name}#{op.index} (layer {'-' if op.layer is None else op.layer})"


# -- dataflow: where each op input comes from ------------------------------------------------------------------------
# An input is the latest output of that name, or one of these. Anything else has no producer and is refused.
_META_INPUTS = {"tokens"}  # the runtime's input_tokens meta tensor
# An Engram module plan's host-fed inputs (builders/engram.py): the caller's compressed, newest-first token windows
# and the HC trunk. Each is a buffer the caller writes before the launch; no decoder op reads either.
_MODULE_INPUTS = {"ngram_token_ids": "int64", "engram_hidden": "bf16"}
# The DSpark heads module's (builders/dspark_heads.py): the target pass's three features, each draft row's hidden and
# logits (up to 8 rows, the bench's largest k), the golden token.
_MODULE_INPUTS |= dspark_heads.module_inputs(8) | dspark_step.MODULE_INPUTS
# The DSpark draft block pass's (builders/dspark_draft.py): its k token rows (golden, then noise written once) and,
# in a plan of its own, the block's first position and the draft-window store's accepted count (in the step kernel,
# dspark_step's commit and verify write them).
_MODULE_INPUTS |= {dspark_draft.BLOCK_TOKENS: "int64", dspark_draft.POSITION: "int32", dspark_draft.ACCEPTED: "int32"}
# The step graph's heads read draft row r of the draft pass's hidden / logits (dspark_heads.hidden_of, logits_of).
_DRAFT_ROW = re.compile(r"dspark_(hidden|logits)_(\d+)")
_DRAFT_ROWS = {"hidden": dspark_draft.HIDDEN, "logits": dspark_draft.LOGITS}
_DERIVED_INPUTS = {
    "q_a": "q_a_kv",  # the first q_lora_rank columns of q_a_kv (attn.py q_a_kv_swa_proj)
    "residual": "x",  # the residual stream as it stands
    # v41_attention plans the top-k's input as per-page candidates; with page_size <= index_topk every token of a
    # page is a candidate, so they are the logits index_logits writes as `out` (all pages x page_size of them)
    "candidates": "out",
}

# Why an input has no producer, where the plan is known to lack one (anything else gets the bare refusal).
_NO_PRODUCER = {
    ("attend_split", "rows"): "the plan has no op that writes the KV cache, compresses it, or gathers the top-k + "
                              "window rows (dequantized FP8 records) the split attends over",
    ("index_logits", "q"): "the plan has no index-query projection (its own wq_b branch, RoPE, FP4 cast)",
    ("index_logits", "k"): "the plan has no op that projects, compresses or caches the index keys",
    ("index_logits", "weights"): "the plan has no index head-weight projection (weights_proj)",
    ("index_logits", "k_scale"): "the plan has no index-key cache, so no per-token key scale",
}


DSPARK_RING = dspark_draft.RING  # + the draft layer: its window ring, beside the block buffer (patch 0038)


def _source(key: str, produced: set[str]) -> str:
    if (row := _DRAFT_ROW.fullmatch(key)) and _DRAFT_ROWS[row[1]] in produced:  # a row view of its buffer
        return _DRAFT_ROWS[row[1]]
    if key in produced or key in _META_INPUTS or key in _MODULE_INPUTS or key.startswith(DSPARK_RING):
        return key
    if key in _DERIVED_INPUTS and _DERIVED_INPUTS[key] in produced:
        return _DERIVED_INPUTS[key]
    raise KeyError(key)


def norm_epilogues(plan: Any) -> dict[int, Any]:
    """hc_pre_apply op index -> the rmsnorm it runs as its epilogue (patch 0021), one hop fewer per sub-layer: the
    next op touching `x` after the pre_apply is an rmsnorm_hopper reading only x, and the op touching `x` after that
    writes x without reading it (or there is none), so the pre_apply's unnormed x has no other reader. Reading `x`
    includes `residual` (_DERIVED_INPUTS). A pre_apply marked attrs["dspark_output"] keeps its x: the DSpark heads read
    it (the verify pass's features, dspark_heads.mark_features; the draft pass's pre-norm hidden, dspark_draft).
    MPK_HC_NORM_EPILOGUE=0: none (the unfused graph, for an A/B; its rmsnorm_hopper tasks take the plan's
    rms_norm_eps too, patch 0028)."""
    if os.environ.get("MPK_HC_NORM_EPILOGUE", "1") == "0":
        return {}

    def reads(op: Any) -> bool:
        return any(_DERIVED_INPUTS.get(k, k) == "x" for k in op.inputs)

    touching = [op for op in plan.ops if reads(op) or "x" in op.outputs]
    out = {}
    for i, op in enumerate(touching):
        if op.name != "hc_pre_apply" or "dspark_output" in op.attrs or i + 1 >= len(touching):
            continue
        norm, after = touching[i + 1], touching[i + 2] if i + 2 < len(touching) else None
        if (kernel_of(norm) == "rmsnorm_hopper" and list(norm.inputs) == ["x"] and "x" not in norm.outputs
                and (after is None or not reads(after))):
            out[op.index] = norm
    return out


def post_fusions(plan: Any) -> dict[int, Any]:
    """hc_post op index -> the hc_pre_apply right after it in the plan, which it runs in the same task (patch 0022):
    between sub-layers one task mixes the sub-layer's output into the trunk and reads the next input from it. Not a
    pre_apply whose output a DSpark pass reads (attrs dspark_output: the verify pass's features, the draft head's
    hidden), which keeps its own task. MPK_HC_POST_FUSION=0: none (the unfused graph, for an A/B)."""
    if os.environ.get("MPK_HC_POST_FUSION", "1") == "0":
        return {}
    return {op.index: nxt for op, nxt in zip(plan.ops, plan.ops[1:], strict=False)
            if op.name == "hc_post" and nxt.name == "hc_pre_apply" and "dspark_output" not in nxt.attrs}


def prenorm_split(hc: int, hidden: int) -> int:
    """G, the tasks one hc_prenorm runs over (patch 0023): MPK_HC_PRENORM_SPLIT [64], each a K = hc * hidden slice
    of whole 16-byte fn loads; 1 is the one-task prenorm. Its partials are reduced in hc_split_mixes, the next task,
    so the site keeps its hops; on a 4070 Ti 78.5 us becomes 3.5 + 2.8 (hc_device_check --time)."""
    g = int(os.environ.get("MPK_HC_PRENORM_SPLIT", "64"))
    k = hc * hidden
    if g < 1 or k % g or (k // g) % 4:
        raise WiringError(f"MPK wiring: MPK_HC_PRENORM_SPLIT {g} does not split K = {k} into slices of 4n columns")
    return g


def sinkhorn_fusions(plan: Any) -> dict[int, Any]:
    """hc_split_mixes op index -> the hc_sinkhorn right after it, run in the split's task (patch 0034): one task and
    one hop fewer per hc site. MPK_HC_SINKHORN_FUSION=0: none (the unfused graph, for an A/B)."""
    if os.environ.get("MPK_HC_SINKHORN_FUSION", "1") == "0":
        return {}
    return {op.index: nxt for op, nxt in zip(plan.ops, plan.ops[1:], strict=False)
            if op.name == "hc_split_mixes" and nxt.name == "hc_sinkhorn"}


def rope_fusions(plan: Any) -> dict[int, Any]:
    """attend_merge op index -> the attn_inverse_rope right after it, run as the merge's epilogue (patch 0036): one
    task and one hop fewer per attention block. Only when the rope is the merge output's one reader and neither is
    marked a DSpark output. MPK_ATTN_ROPE_FUSION=0: none (the unfused graph, for an A/B)."""
    if os.environ.get("MPK_ATTN_ROPE_FUSION", "1") == "0":
        return {}
    out = {}
    for i, (op, nxt) in enumerate(zip(plan.ops, plan.ops[1:], strict=False)):
        if op.name != "attend_merge" or nxt.name != "attn_inverse_rope" or list(nxt.inputs) != list(op.outputs):
            continue
        if op.attrs.get("dspark_output") or nxt.attrs.get("dspark_output"):
            continue
        (name,) = op.outputs
        readers = 0
        for later in plan.ops[i + 1:]:  # until the next op that writes that name
            readers += name in later.inputs
            if name in later.outputs:
                break
        if readers == 1:
            out[op.index] = nxt
    return out


def ar_post_fusions(plan: Any) -> dict[int, Any]:
    """allreduce op index -> the hc_post right after it, which its tiles run (patch 0044): each oneshot tile runs the
    post and the next site's pre_apply (post_fusions) on the columns it sums, so no x is stored and the post's task
    and hop go; a fused rmsnorm (norm_epilogues) stays a task of its own (v41_hc_norm). Only with
    MPK_ALLREDUCE=oneshot, the allreduce's x the post's only reader, whole ALLREDUCE_TILE_COLS tiles and a post that
    runs its pre_apply. MPK_HC_AR_POST=0: none (for an A/B)."""
    if (os.environ.get("MPK_HC_AR_POST", "1") == "0" or os.environ.get("MPK_ALLREDUCE", "nvls") != "oneshot"
            or diagnostic.local_allreduce()):
        return {}
    posts, ops = post_fusions(plan), plan.ops
    out = {}
    for op, post, nxt in zip(ops, ops[1:], ops[2:], strict=False):
        if (op.name == "allreduce" and post.name == "hc_post" and posts.get(post.index) is nxt
                and list(op.outputs) == ["x"] and op.outputs["x"][1] % ALLREDUCE_TILE_COLS == 0):
            out[op.index] = post
    return out


def markov_fusions(plan: Any) -> dict[int, tuple[Any, Any, Any | None]]:
    """argmax_allreduce op index -> (argmax_unpack, dspark_markov_token, the next row's dspark_markov_embed or None)
    of a DSpark Markov step, which the allreduce's tail runs (patch 0048): the slots exchanged as the oneshot
    exchanges a partial, then the unpack's decode, argmax_reduce's first-max-in-slot-order and the embed row, bit for
    bit, so the three tasks and their hops go. Only with MPK_MARKOV_FUSED=1 and MPK_ALLREDUCE=oneshot, the unpack
    right before its token's argmax_reduce and read by it alone, and an embed of exactly that token (the chain's last
    step has none: the tail then writes the token only)."""
    if (os.environ.get("MPK_MARKOV_FUSED", "0") != "1" or os.environ.get("MPK_ALLREDUCE", "nvls") != "oneshot"
            or diagnostic.local_allreduce()):
        return {}
    ops, out = plan.ops, {}
    for i, op in enumerate(ops[:-2]):
        unpack, token = ops[i + 1], ops[i + 2]
        if not (op.name == "argmax_allreduce" and unpack.name == "argmax_unpack" and token.name == "dspark_markov_token"
                and all(k in token.inputs for k in unpack.outputs)):
            continue
        if next(iter(token.outputs.values()))[0] != 1:
            continue  # the tail embeds the pass's rows (plan_rows), the embed task every row: one row, the chain's
        readers = [o for o in ops[i + 3:] if any(k in o.inputs for k in unpack.outputs)]
        writer = next((o for o in ops[i + 3:] if any(k in o.outputs for k in unpack.outputs)), None)
        if readers and (writer is None or ops.index(readers[0]) < ops.index(writer)):
            continue  # another reader of the unpacked candidates: keep the tasks
        (dst,) = token.outputs
        nxt = ops[i + 3] if i + 3 < len(ops) else None
        embed = nxt if nxt is not None and nxt.name == "dspark_markov_embed" and list(nxt.inputs) == [dst] else None
        out[op.index] = (unpack, token, embed)
    return out


def markov_head_fusions(plan: Any, steps: dict[int, Any]) -> dict[int, tuple[Any, Any, Any]]:
    """dspark_markov_head op index -> (its argmax_partial, argmax_pack, the step's argmax_allreduce) for a step
    markov_fusions fused (patch 0050): the head runs its argmax in the epilogue (v41_linear_bf16 format 3) and
    writes the rank's candidates straight as argmax slots, so the partial and pack tasks go and the exchange is
    the rank's candidates only. The grid stays the head's (_linear_tasks: 101 tasks of 320 rows a rank), not the
    partial's (one task a rank), and the exchange's tail takes that many candidates. Only the adjacent
    head -> partial -> pack -> allreduce run, each output read by the next alone until rewritten, the head's K
    a multiple of 256 and its rows split over that grid; anything else keeps the three tasks (0048's tail).
    MPK_MARKOV_HEAD=0: none (0048 alone, bit-identical drafts; the head's SIMT sums reassociate swapAB's wgmma
    ones, so a near-tie draft can flip by one bf16 ulp)."""
    if os.environ.get("MPK_MARKOV_HEAD", "1") == "0":
        return {}
    ops, out = plan.ops, {}

    def only_reader(after: int, names: Any, reader: Any) -> bool:
        for o in ops[after:]:
            if any(k in o.inputs for k in names) and o is not reader:
                return False
            if any(k in o.outputs for k in names):
                return True
        return True

    for i, op in enumerate(ops):
        if op.index not in steps or i < 3:
            continue
        head, partial, pack = ops[i - 3], ops[i - 2], ops[i - 1]
        if (head.name, partial.name, pack.name) != ("dspark_markov_head", "dspark_markov_argmax", "argmax_pack"):
            continue
        (dst,), (key,) = head.outputs, head.weights
        res = head.attrs.get("residual")
        if list(partial.inputs) != [dst] or dict(pack.inputs) != dict(partial.outputs) or res not in head.inputs:
            continue
        rows, width = head.outputs[dst]
        (src,) = [k for k in head.inputs if k != res]
        if (rows > 8 or width % _linear_tasks(width) or head.weights[key][1] % 256
                or head.inputs[src][1] != head.weights[key][1] or head.inputs[res] != (rows, width)):
            continue
        if not (only_reader(i - 2, [dst], partial) and only_reader(i - 1, partial.outputs, pack)):
            continue
        out[head.index] = (partial, pack, op)
    return out


def target_argmax_fusions(plan: Any) -> dict[int, tuple[Any, Any, Any, Any, Any]]:
    """lm_head op index -> (its argmax_partial, argmax_pack, argmax_allreduce, argmax_unpack, argmax_reduce) for a
    rank plan's target argmax (patch 0054): the lm_head's swapAB tasks find their own argmax and write it as
    argmax_pack's lanes over the first 8 columns of their logits slice (linear_argmax_lanes_layer), and the
    allreduce runs as one oneshot step that gathers the lanes, exchanges them and runs 0048's tail into the
    reduce's token (nvshmem_oneshot_argmax_lanes_step), so the partial, pack, unpack and reduce tasks and their hops
    go. Every value the tasks compare is the bf16 logit the partial would read, under its rules, so the token is the
    unfused one bit for bit. Only with MPK_TARGET_ARGMAX_FUSED=1 and MPK_ALLREDUCE=oneshot, the six ops adjacent as
    tp_shard emits them, every intermediate (the logits, whose lane columns are overwritten, included) read by the
    next op alone until rewritten, at most 16 rows, and the lm_head's tasks (_linear_tasks) whole 64-column atoms,
    at most 5 a task."""
    if (
        os.environ.get("MPK_TARGET_ARGMAX_FUSED", "0") != "1"
        or os.environ.get("MPK_ALLREDUCE", "nvls") != "oneshot"
        or diagnostic.local_allreduce()
    ):
        return {}
    ops, out = plan.ops, {}

    def only_reader(after: int, names: Any, reader: Any) -> bool:
        for o in ops[after:]:
            if any(k in o.inputs for k in names) and o is not reader:
                return False
            if any(k in o.outputs for k in names):
                return True
        return True

    for i, head in enumerate(ops[:-5]):
        if head.name != "lm_head" or kernel_of(head) != "linear_swapAB_hopper":
            continue
        partial, pack, ar, unpack, reduce = ops[i + 1 : i + 6]
        if (partial.name, pack.name, ar.name, unpack.name, reduce.name) != (
            "argmax_partial",
            "argmax_pack",
            "argmax_allreduce",
            "argmax_unpack",
            "argmax_reduce",
        ):
            continue
        (dst,) = head.outputs
        rows, width = head.outputs[dst]
        chunk = width // _linear_tasks(width)
        if (
            list(partial.inputs) != [dst]
            or dict(pack.inputs) != dict(partial.outputs)
            or list(ar.inputs) != list(pack.outputs)
            or list(unpack.inputs) != list(ar.outputs)
            or dict(reduce.inputs) != dict(unpack.outputs)
            or tuple(next(iter(reduce.outputs.values()))) != (rows, 1)
            or rows > 16
            or chunk % 64
            or chunk // 64 > 5
        ):
            continue
        if not (
            only_reader(i + 1, [dst], partial)
            and only_reader(i + 2, partial.outputs, pack)
            and only_reader(i + 3, pack.outputs, ar)
            and only_reader(i + 4, ar.outputs, unpack)
            and only_reader(i + 5, unpack.outputs, reduce)
        ):
            continue
        out[head.index] = (partial, pack, ar, unpack, reduce)
    return out


def store_fusions(plan: Any) -> dict[int, Any]:
    """kv_gather op index -> the swa_kv_store whose buffer it reads (the ring, or the DSpark block buffer), run in
    the gather's tasks (patch 0039): one hop fewer per attention block. Only when the gather is the buffer's one
    reader until it is written again, the store keeps every row (no dspark_accepted count), both take the same
    rows and position base, neither is marked a DSpark output, and the gather reads no draft-layer ring (another
    plan's store writes it in the step graph). MPK_KV_STORE_FUSION=0: none (for an A/B)."""
    if os.environ.get("MPK_KV_STORE_FUSION", "1") == "0":
        return {}
    out = {}
    for i, op in enumerate(plan.ops):
        if op.name != "swa_kv_store" or "dspark_accepted" in op.inputs or op.attrs.get("dspark_output"):
            continue
        (name,) = op.outputs
        readers = []
        for later in plan.ops[i + 1:]:
            if name in later.inputs:
                readers.append(later)
            if name in later.outputs:
                break
        if len(readers) != 1 or readers[0].name != "kv_gather" or readers[0].attrs.get("dspark_output"):
            continue
        # a DSpark draft gather whose ring (dspark_swa_l<layer>) another plan's store writes, in the step graph:
        # fused, the task would join that store with its q_a_kv projection while the projection also feeds the
        # q_a norm, a fork and a join producer at once, which the annotated graph cannot represent
        if any(key.startswith(DSPARK_RING) for key in readers[0].inputs):
            continue
        gather = readers[0]
        if (op.inputs["q_a_kv"][0] != gather.outputs["rows"][0]
                or op.attrs.get("position_from") != gather.attrs.get("position_from")):
            continue
        out[gather.index] = op
    return out


HC_DEFER_GROUP = ("hc_split_mixes", "hc_sinkhorn")


def hc_defer(steps: list[tuple[Any, str, Callable[..., None]]]) -> list[tuple[Any, str, Callable[..., None]]]:
    """MPK_HC_DEFER=1: each attention site's hc_split_mixes (with the hc_sinkhorn it runs, sinkhorn_fusions) registers
    just before its attend_split instead of before attn_norm. It feeds only the site's hc_post and the next site's
    hc_pre_apply, and it moves only if nothing it passes reads what it writes or writes what it touches, so the ops
    and the dataflow stay the same: only task positions change. The runtime prelaunches a step's tasks round robin
    (position p on worker (p - first) % W, each worker's queue in order: persistent_kernel.cuh execute_scheduler), and
    an event's waiting tasks take consecutive positions in the order their producers registered. Before, the split's
    tasks sat right before q_a_kv's, whose 128 tasks wrap onto the split's workers and queue behind it although the
    split is ready later (after the prenorm); after, they follow q_a_kv's. The prenorm cannot move this way: it waits
    on the same event as attn_norm. Default off (0) until a node A/B."""
    if os.environ.get("MPK_HC_DEFER", "0") != "1":
        return steps
    out, i = list(steps), 0
    while i < len(out):
        j = i
        while j < len(out) and out[j][0].name in HC_DEFER_GROUP and out[j][0].layer == out[i][0].layer:
            j += 1
        if out[i][0].name != HC_DEFER_GROUP[0]:
            i += 1
            continue
        group = out[i:j]
        touched = {key for op, *_ in group for key in (*op.inputs, *op.outputs)}
        written = {key for op, *_ in group for key in op.outputs}
        k = j
        while k < len(out) and out[k][0].name not in ("attend_split", "hc_post"):
            op = out[k][0]
            if set(op.outputs) & touched or set(op.inputs) & written:
                break
            k += 1
        if k > j and k < len(out) and out[k][0].name == "attend_split":
            out[i:k] = out[j:k] + group
            i = k
        else:
            i = j
    return out


def hc_row_grid(rows: int) -> tuple[int, int, int]:
    """The grid of hc_pre_apply, hc_split_mixes, hc_sinkhorn and hc_post (and their fusions) in an R-row plan:
    (1, R, 1), one task per row (patch 0035; every row's work is its own, so R rows take one row's time).
    MPK_HC_ROW_TASKS=0: (1, 1, 1), one task over the rows (the graph before, for an A/B)."""
    return (1, rows, 1) if rows > 1 and os.environ.get("MPK_HC_ROW_TASKS", "1") != "0" else (1, 1, 1)


def resolve(plan: Any) -> list[tuple[Any, str, Callable[..., None]]]:
    """Resolve emitted ops only; this structural audit does not validate omitted model features.

    Execution and registration must also call `require_engram_support` before accessing the runtime.
    """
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
    gaps = plan_gaps(plan)
    if gaps:
        op, why = gaps[0]
        raise WiringError(f"MPK wiring: {_label(op)} kernel {kernel_of(op)}: {why} ({len(gaps)} plan ops with a gap)")
    return steps


def require_engram_support(plan: Any, *, adapter: str = "mirage") -> None:
    """Validate the actual chain and adapter; CPU support never authorizes device registration.

    The default device refusal runs before imports, allocation or registration.
    `adapter='cpu'` also checks the CPU dispatch rather than accepting plan metadata alone.
    """
    from superinfer.mpk.builders.engram import has_engram

    gaps = []
    if has_engram(plan) and not getattr(plan, "dropped_engram_layers", ()):
        if adapter == "cpu":
            from superinfer.mpk.adapters.cpu.runtime import unsupported_ops

            gaps += [f"{_label(op)}: {why}" for op, why in unsupported_ops(plan)]
        elif adapter == "mirage":
            gaps += mirage_engram_gaps(plan)
        else:
            gaps.append(f"unknown Engram adapter {adapter}")
    port.require_engram_support(plan, capability_gaps=gaps)


def mirage_engram_gaps(plan: Any) -> list[str]:
    """What the SM90 Engram path (docs/reports/engram-host-resident.md) still lacks for `plan`; [] when it wires.

    Wired: the four ops of a module plan whose gathers read a whole, host-resident table (`residency: host`,
    `build_engram_host_plan`), and a decoder that carries the hc trunk, whose Engram layers are spliced
    (`build_decoder_engram_ops`) and fed by engram_ngram, once each of those kinds has a registration function.
    Still refused: a decoder without the trunk (hc=False: nothing for the gate to gate), and a device-sharded table
    (an off-rank row needs engram_nvshmem_get, which does not exist).
    """
    from superinfer.mpk.builders.engram import ENGRAM_OPS, HOST, NGRAM_OP

    ops = [op for op in plan.ops if op.name in (*ENGRAM_OPS, NGRAM_OP)]
    if not ops:
        return ["the decoder plan emits no Engram ops: it was built without the hc trunk (hc=False), which "
                "engram_gate gates; build_v41_graph with the trunk splices Engram, windows from engram_ngram, and the "
                "host-resident module plan wires alone (builders/engram.py build_engram_host_plan)"]
    gaps = []
    for op in ops:
        if op.name == "engram_gather" and (op.attrs.get("residency") != HOST or op.attrs.get("row_start") != 0):
            gaps.append(f"layer {op.layer}: engram_gather reads a device-sharded table block [{op.attrs.get('row_start')}, "
                        f"{op.attrs.get('row_end')}); off-rank rows need the unimplemented engram_nvshmem_get "
                        "capability (NVSHMEM across the Engram group); build_engram_host_plan keeps the whole table "
                        "in pinned host memory instead")
        if REGISTRARS.get(kernel_of(op) or "") is None:
            where = "the plan" if op.layer is None else f"layer {op.layer}"
            gaps.append(f"{where}: {op.name} ({kernel_of(op)}) has no SM90 registration function")
    return gaps


# -- what a glue task needs that the plan op does not give it -------------------------------------------------------
# Each check returns None or one line naming the missing operand. A registrar raises the same line on the device;
# `resolve` raises it on the CPU first, so a plan that would reach a different maths is refused before any upload.

def _dataflow_gaps(plan: Any) -> dict[int, list[str]]:
    """op index -> its inputs with no producer earlier in the plan, or resolving to a same-named tensor of another
    size (a view keeps the element count, so a different size is a different tensor)."""
    gaps: dict[int, list[str]] = {}
    produced: dict[str, tuple[Any, tuple[int, ...]]] = {}  # name -> (latest producer, its shape)
    for op in plan.ops:
        for key, shape in op.inputs.items():
            try:
                source = _source(key, set(produced))
            except KeyError:
                why = _NO_PRODUCER.get((op.name, key))
                gaps.setdefault(op.index, []).append(f"input {key} has no producer earlier in the plan"
                                                     + (f": {why}" if why else ""))
                continue
            if source == key and key in produced and _numel(produced[key][1]) != _numel(shape):
                src, have = produced[key]
                why = _NO_PRODUCER.get((op.name, key))
                gaps.setdefault(op.index, []).append(f"input {key} {tuple(shape)} resolves to {_label(src)}'s {key} "
                                                     f"{tuple(have)}, a different tensor" + (f": {why}" if why else ""))
        produced.update({key: (op, tuple(shape)) for key, shape in op.outputs.items()})
    return gaps


def _check_router(plan: Any, op: Any) -> str | None:
    if "routed_scaling_factor" not in plan.derived:
        return "plan.derived has no routed_scaling_factor (deepseek_v4_1.derive_dims carries dimensions only)"
    return None


def _check_merge(plan: Any, op: Any) -> str | None:
    if "attn_sink" not in op.weights:
        return "the plan op has no weight attn_sink; V4.1 attention has per-head sinks (attn.py runtime_attn_sink)"
    return None


def _check_index_logits(plan: Any, op: Any) -> str | None:
    missing = [k for k in ("weights", "k_scale") if k not in op.inputs]
    return "; ".join(f"the plan op has no input {k}: {_NO_PRODUCER[('index_logits', k)]}" for k in missing) or None


def _check_eps(plan: Any, op: Any) -> str | None:
    if "rms_norm_eps" not in plan.derived:
        return "plan.derived has no rms_norm_eps; the task's RMSNorm reads it"
    return None


_PLAN_CHECKS: dict[str, Callable[[Any, Any], str | None]] = {
    "v41_router_topk_sm90": _check_router,
    "v41_swa_kv_store_sm90": _check_eps,
    "v41_index_k_store_sm90": _check_eps,
    "v41_kv_compress_sm90": _check_eps,
    "v41_sparse_mla_merge_sm90": _check_merge,
    "v41_index_logits_sm90": _check_index_logits,
}


def plan_gaps(plan: Any) -> list[tuple[Any, str]]:
    """(op, one line) for every op whose inputs have no producer, or whose task needs an operand the plan does
    not give it. An op with no gap here, and a registration function, wires."""
    dataflow = _dataflow_gaps(plan)
    gaps = []
    for op in plan.ops:
        check = _PLAN_CHECKS.get(kernel_of(op) or "")
        reasons = dataflow.get(op.index, []) + [why for why in [check(plan, op) if check else None] if why]
        if reasons:
            gaps.append((op, "; ".join(reasons)))
    return gaps


def unwired_kinds(plan: Any) -> list[str]:
    """Op names, sorted and unique, whose kernel has no registration function."""
    return sorted({op.name for op in plan.ops if REGISTRARS.get(kernel_of(op) or "") is None})


def head_only(plan: Any) -> Any:
    """The plan's embedding and head ops, re-indexed: token -> embed -> final norm -> lm_head -> argmax."""
    ops = [replace(op, index=i) for i, op in enumerate(op for op in plan.ops if op.stage in ("embed", "head"))]
    # This explicit smoke subplan has no decoder layers and therefore no Engram consumer.
    return replace(plan, ops=ops, unmodeled={k: v for k, v in plan.unmodeled.items() if k != "engram_layer_ids"},
                   dropped_engram_layers=(), dropped_engram_tables=(), engram_layer_ids=())


def _linear_tasks(out_dim: int) -> int:
    """Linear task count over `out_dim` output columns: models/utils.py grid_for_rmsnorm_linear_layer's rule, with
    each task's column slice a multiple of TMA_COLS.

    Each task's output (and residual) is a column slice of the bf16 row. The swapAB output descriptor retains the
    allocation base and carries the slice in task_metadata.task_offset; the TMA store coordinate and the residual
    descriptor's slice base must both be 16-byte aligned (tma.cuh TASK_LINEAR_SWAPAB_HOPPER, param 2 / 3). The
    upstream rule was written for Qwen3 widths; on V4.1's narrow outputs it gave 64 tasks over a 64-wide router
    (one column, a 2-byte step per task: the H200 fault, docs/reports/h200-run-2026-10-26.md). Below 96 or 64 tasks
    the count drops until every slice is aligned, down to one task for a width under 64 columns. A width of 256
    columns per task (the tile the rule itself uses past 38400 columns) whenever 256 divides the width and no count
    under 64 keeps slices at or under 400 columns: q_b_proj's 32768 is 128 tasks. Failing all of those, the fewest
    tasks above 63 with aligned slices of at most 400 columns: a rank's 16160-column lm_head is 101 tasks of 160.
    """
    if out_dim / 96 > 400 and out_dim % 256 == 0:
        return out_dim // 256
    for n in (96, 64):
        if out_dim % n == 0 and out_dim / n <= 400 and out_dim // n % TMA_COLS == 0:
            return n
    for n in range(63, 0, -1):
        if out_dim % n == 0 and out_dim / n <= 400 and out_dim // n % TMA_COLS == 0:
            return n
    if out_dim % 256 == 0:
        return out_dim // 256
    # past that, the fewest tasks above 63 whose slices keep both rules: a tensor-parallel rank's lm_head (16160
    # columns, 1/8 of the vocab) is 101 tasks of 160
    for n in range(64, out_dim // TMA_COLS + 1):
        if out_dim % n == 0 and out_dim / n <= 400 and out_dim // n % TMA_COLS == 0:
            return n
    raise WiringError(f"MPK wiring: no linear task count divides {out_dim} output columns into 16-byte aligned "
                      f"slices of at most 400 (96, 64 or fewer tasks, or /256)")


def _packed_rows(n: int, tasks: int) -> int:
    """Rows per packed-operand task over `n` weight rows: the smallest divisor of `n` that gives at most `tasks`
    tasks and at least 8 rows. The packed tasks load through plain pointers, so no TMA alignment applies."""
    want = max(8, -(-n // tasks))
    return next((d for d in range(want, n + 1) if n % d == 0), n)


def packed_split(n: int, tasks: int, reserve: int, workers: int = 128) -> list[tuple[int, int]] | None:
    """[(tasks, rows a task), ...] for a packed linear of `n` weight rows in `tasks` equal tasks whose launch event also
    starts `reserve` other tasks, when tasks + reserve pass the `workers` (one task each): then two tasks share a
    worker and the later waits for the earlier, on the critical path. The rows go to workers - reserve tasks instead,
    most of them as wide as before and the rest 16 rows wider (the mma path's tile), so every task of the event has
    a worker of its own. None: no change (they fit, or no such split). MPK_QB_SPLIT=0: never (for an A/B)."""
    rows = n // tasks
    if os.environ.get("MPK_QB_SPLIT", "1") == "0" or reserve <= 0 or tasks + reserve <= workers or rows % 16:
        return None
    t = workers - reserve
    wide, rest = divmod(n - rows * t, 16)
    if t < 1 or rest or wide > t:
        return None
    return [(wide, rows + 16), (t - wide, rows)] if wide else [(t, rows)]


# Registrars that read a weight `fuse_weights` kept packed through the packed operand tasks instead of widening it.
PACKED_KERNELS = {"linear_swapAB_hopper", "linear_swapAB_with_residual_hopper", "moe_w13_linear_sm90",
                  "moe_w2_linear_sm90",
                  "v41_engram_projection"}  # its registrar runs a packed wkv on the packed linear tasks
PACKED_LINEAR_TASKS = 128  # about one task per H200 SM (132), each a whole number of weight rows
SM90_PACKED_FORMATS = {"fp8_block32": "fp8", "fp4_row32": "fp4"}  # packed.FP8 / packed.FP4 -> layer fmt


# -- the registration functions: one op type each ------------------------------------------------------------------

def _embedding(w: _Wiring, op: Any) -> None:
    if op.index in w.fused:  # a Markov row's embed, run by the step's argmax allreduce tail (markov_fusions)
        return
    (src,), (dst,), (key,) = op.inputs, op.outputs, op.weights  # tokens -> x, or a DSpark row's id -> its e
    w.pk.embed_layer(input=w.input(op, src), weight=w.weight(op, key), output=w.output(op, dst),
                     grid_dim=(1, 1, 1), block_dim=BLOCK, input_source=1)


def _conf_cap_on() -> bool:
    """MPK_CONF_CAP=1 (patch 0051, default 0): the draft pass's confidence caps the next launch's verify rows."""
    mode = os.environ.get("MPK_CONF_CAP") or "0"
    if mode not in ("0", "1"):
        raise WiringError(f"MPK wiring: MPK_CONF_CAP={mode!r}; expected 0 or 1")
    return mode == "1"


def _conf_cap(w: _Wiring) -> bool:
    """The cap bounds a wide plan only. A narrow plan is a fixed-row module (the draft block, the Markov chain) and
    reads its own row count, never the cap's."""
    return _conf_cap_on() and not _narrow(w)


def _cap_count(w: _Wiring):
    """The cap's count tensor when the cap is on, else None. Every registration of a capped task takes it, the narrow
    plans included, so the task type's input count stays constant; a narrow plan's task ignores the value."""
    return w.env.get("dspark_cap_count") if _conf_cap_on() else None


def _conf_threshold() -> float:
    try:
        return cap_threshold()  # the CPU reference reads the same knob
    except ValueError as e:
        raise WiringError(f"MPK wiring: {e}") from None


def _narrow(w: _Wiring) -> bool:
    """A plan of fewer rows than the kernel's batched tokens: the step graph's k-row draft pass in a kernel of k + 1
    (builders/dspark_graph.py). Its tasks must bound their rows by the plan's (a shape, `rows_bounded`'s
    min(rows, qo_indptr), or the position base's pass rows), never by qo_indptr alone, which counts k + 1."""
    return getattr(w.plan, "rows", 1) < w.pk.max_num_batched_tokens


def _rows(w: _Wiring) -> bool:
    """A plan of R > 1 rows (a chunked prefill or a DSpark block): its per-row elementwise tasks run as one task over
    the R rows, bounded at run time by the step's tokens (qo_indptr; patch 0014), so a decode step of one token
    neither schedules R tasks nor computes R rows."""
    return getattr(w.plan, "rows", 1) > 1


# A norm the packed linears reading it recompute as their prologue (v41_linear_packed_norm_sm90, E1): q_a_norm into
# q_b_proj and, on an index layer, index_q_proj. Each linear then waits for the norm's input, not for a norm task, one
# hop less per layer on the decode chain (and on the index chain); the norm task stays only for another reader. With
# both, index_q_proj also leaves q_b_proj's depth + 1 and takes the task positions before q_b_proj's (the native
# order is depth, then plan order), so q_b_proj's tasks, not the index chain's, wait for a shared worker.
# MPK_PRENORM=0 keeps the tasks (the A/B of the hop it saves); MPK_PRENORM_INDEX_Q=0 keeps index_q_proj off it.
PRENORM = {"q_a_norm": ("q_b_proj", "index_q_proj")}


def _prenorm(w: _Wiring, op: Any) -> tuple[list[Any], bool]:
    """(the packed linears that take `op` as their prologue, whether another op still reads `op`'s output), or
    ([], True) to register `op` as it is."""
    if os.environ.get("MPK_PRENORM", "1") not in ("0", "1"):
        raise WiringError(f"MPK wiring: MPK_PRENORM={os.environ['MPK_PRENORM']!r}; expected 0 or 1")
    if os.environ.get("MPK_PRENORM", "1") == "0":
        return [], True
    (dst,) = op.outputs
    ops = w.plan.ops
    at = op.index if op.index < len(ops) and ops[op.index] is op else next(i for i, o in enumerate(ops) if o is op)
    readers = []
    for later in ops[at + 1:]:
        if dst in later.inputs:
            readers.append(later)
        if dst in later.outputs:
            break
    names = PRENORM.get(op.name, ())
    if os.environ.get("MPK_PRENORM_INDEX_Q", "1") == "0":
        names = tuple(n for n in names if n != "index_q_proj")

    def packed(r: Any) -> bool:  # a BF16 weight runs linear_swapAB, no prologue
        (wkey,) = r.weights
        return SM90_PACKED_FORMATS.get(getattr(w.weights.get((r.index, wkey)), "fmt", None)) is not None
    targets = [r for r in readers if r.name in names and r.repeat == 1 and packed(r)]
    return targets, len(readers) > len(targets)


def _rmsnorm(w: _Wiring, op: Any) -> None:
    if op.index in w.fused:  # the epilogue of the hc_pre_apply before it (norm_epilogues)
        return
    (src,), (dst,), (key,) = op.inputs, op.outputs, op.weights
    x, gamma = w.input(op, src), w.weight(op, key)
    eps = w.plan.derived["rms_norm_eps"][0] if "rms_norm_eps" in w.plan.derived else None  # None: the task's 1e-6f
    targets, keep = _prenorm(w, op)
    for target in targets:
        w.prenorm[target.index] = (x, gamma, eps, len(targets))
    if targets and not keep:
        return
    # one task over the R rows steps them by the width (rms_norm_hopper_impl): an input whose rows are further apart
    # (q_a, a narrow of q_a_kv) keeps one row a task, the split honouring the view
    rows = _rows(w) and x.stride[0] == x.dim(1)
    for target in targets:  # it reads what its prenorm linears read: the same launch event (packed_split)
        w.colaunch[target.index] = w.colaunch.get(target.index, 0) + (
            1 if rows else getattr(w.plan, "rows", w.pk.max_num_batched_tokens))
    # one task a row: the plan's rows (in the step graph the draft pass has k of the kernel's k + 1)
    w.pk.rmsnorm_layer(input=x, weight=gamma, output=w.output(op, dst),
                       grid_dim=(1 if rows else getattr(w.plan, "rows", w.pk.max_num_batched_tokens), 1, 1),
                       block_dim=BLOCK,
                       rows_bounded=rows, eps=eps)


def _linear_packed(w: _Wiring, x: Any, operand: tuple[Any, Any, str], out: Any, repeat: int,
                   residual: Any = None) -> None:
    """A linear op whose weight stayed packed: v41_linear_packed_sm90, one call per o_group slice."""
    codes, scale, fmt = operand
    parts = [(x, codes, scale, out, residual)]
    if repeat > 1 and residual is not None:
        raise WiringError(f"MPK wiring: a packed linear with {repeat} o_group slices and a residual has no split for "
                          "the residual")
    if repeat > 1:  # wv_group: as `_linear` splits the BF16 weight
        parts = list(zip(w.pk.split(x, repeat, 1), w.pk.split(codes, repeat, 0), w.pk.split(scale, repeat, 0),
                         w.pk.split(out, repeat, 1), [None] * repeat, strict=True))
    for xs, cs, ss, ys, rs in parts:
        tasks = ys.dim(1) // _packed_rows(ys.dim(1), PACKED_LINEAR_TASKS)
        w.pk.v41_linear_packed_layer(input=xs, weight=cs, scale=ss, output=ys, residual=rs, grid_dim=(tasks, 1, 1),
                                     block_dim=BLOCK, fmt=fmt, rows_bounded=_rows(w))


def _swiglu_tasks(width: int) -> tuple[int, int]:
    """(tasks, output columns a task) of a fused SwiGLU over `width` = the gate/up rows / 2."""
    cols = _packed_rows(width, PACKED_LINEAR_TASKS)
    return width // cols, cols


def _store_colaunch(w: _Wiring, op: Any) -> int:
    """The tasks of op's layer's swa_kv_store that start with op, both reading q_a_kv: the store's one task, or with
    the store fused into its kv_gather (store_fusions) the gather's, unless the gather's top-k comes from op's own
    layer (an indexer layer's top-k comes later, so its gather starts later)."""
    gathers = {store.index: g for g, store in w.stores.items()}
    out = 0
    for store in w.plan.ops:
        if store.name != "swa_kv_store" or store.layer != op.layer or "q_a_kv" not in store.inputs:
            continue
        g = gathers.get(store.index)
        if g is None:
            out += 1
            continue
        gather = w.plan.ops[g]
        if "out" in gather.inputs:  # the top-k's writer: the last op before the gather that writes it
            writer = next((o for o in reversed(w.plan.ops[:g]) if "out" in o.outputs), None)
            if writer is not None and writer.layer == op.layer:
                continue
        rows, width = gather.outputs["rows"][:2]
        out += w.pk.v41_gather_chunks(width) * rows
    return out


ROUTER_GATE = {"bf16x8": 8, "bf16": 4}  # MPK_ROUTER_GATE: weight rows a v41_linear_bf16 task; "swapab": linear_swapAB


def _router_gate(w: _Wiring, op: Any, x: Any, weight: Any, out: Any) -> bool:
    """The router gate (a BF16 [experts, hidden] weight) on v41_linear_bf16 (patch 0043): 48 tasks of 8 rows at 384
    experts, each one memory round trip, where linear_swapAB's 48 TMA tasks of 8 rows took 14.8 us each on the H200.
    With shared_w13's 72 tasks on the same launch event they fit the 128 workers in one wave (96 tasks of 4 rows would
    queue 40 behind them). Its fp32 sums run in another order than linear_swapAB's, so the logits can differ in their
    last bits. MPK_ROUTER_GATE: bf16x8 (default), bf16 (96 tasks of 4 rows) or swapab (linear_swapAB, the A/B).
    False: not taken."""
    mode = os.environ.get("MPK_ROUTER_GATE") or "bf16x8"
    if mode not in (*ROUTER_GATE, "swapab"):
        raise WiringError(f"MPK wiring: MPK_ROUTER_GATE={mode!r}; expected one of {(*ROUTER_GATE, 'swapab')}")
    if mode == "swapab" or op.repeat > 1 or w.pk.target_cc != 90:
        return False
    rows = ROUTER_GATE[mode]
    n = out.dim(1)
    if n % rows or x.dim(1) % 8 or x.stride[0] % 8:
        return False
    w.pk.v41_linear_bf16_layer(input=x, weight=weight, output=out, grid_dim=(n // rows, 1, 1), block_dim=BLOCK,
                               rows_bounded=_rows(w))
    return True


def _target_head_argmax(w: _Wiring, op: Any) -> None:
    """The target lm_head whose swapAB tasks also write their argmax lanes (target_argmax_fusions, patch 0054)."""
    (src,), (dst,), (key,) = op.inputs, op.outputs, op.weights
    if w.packed(op, key) is not None:
        raise WiringError(f"MPK wiring: {_label(op)}: a packed lm_head has no swapAB epilogue; MPK_TARGET_ARGMAX_FUSED=0")
    out = w.output(op, dst)
    w.pk.linear_argmax_lanes_layer(
        input=w.input(op, src), weight=w.weight(op, key), output=out, grid_dim=(_linear_tasks(out.dim(1)), 1, 1), block_dim=BLOCK
    )


def _linear(w: _Wiring, op: Any) -> None:
    (src,), (dst,), (key,) = op.inputs, op.outputs, op.weights
    if op.index in w.target_heads:  # the lm_head's tasks write their argmax lanes too (0054)
        _target_head_argmax(w, op)
        return
    if op.name == "shared_w2" and _combine_fusion(w, op) is not None:  # experts_w2 registers it with the combine
        return
    if key in _GATE_UP and op.name == "shared_w13" and w.weights.get((op.index, key)) is not None and \
            SM90_PACKED_FORMATS.get(getattr(w.weights[(op.index, key)], "fmt", None)) is not None:
        _shared_w13_swiglu(w, op, src, key)
        return
    operand = w.packed(op, key)
    if operand is not None and op.index in w.prenorm:  # q_b_proj (index_q_proj) with q_a_norm's prologue (PRENORM)
        x, gamma, eps, siblings = w.prenorm.pop(op.index)
        codes, scale, fmt = operand
        out = w.output(op, dst)
        n = out.dim(1)
        tasks = n // _packed_rows(n, PACKED_LINEAR_TASKS)
        # with a sibling prenorm linear (index_q_proj beside q_b_proj) the launch event holds both: no split fits
        parts = None if siblings > 1 else packed_split(n, tasks, w.colaunch.get(op.index, 0) + _store_colaunch(w, op),
                                                       PACKED_LINEAR_TASKS)
        if parts is None:
            parts, views = [(tasks, n // tasks)], [(codes, scale, out)]
        else:  # one registration a width, each a uniform grid over its rows (packed_split)
            sizes = [t * r for t, r in parts]
            views = list(zip(w.pk.split(codes, sizes, 0), w.pk.split(scale, sizes, 0), w.pk.split(out, sizes, 1),
                             strict=True))
        for (t, _), (cs, ss, ys) in zip(parts, views, strict=True):
            w.pk.v41_linear_packed_norm_layer(input=x, gamma=gamma, weight=cs, scale=ss, output=ys, grid_dim=(t, 1, 1),
                                              block_dim=BLOCK, fmt=fmt, rows_bounded=_rows(w), eps=eps)
        return
    if operand is not None:
        _linear_packed(w, w.input(op, src), operand, w.output(op, dst), op.repeat)
        return
    x, weight, out = w.input(op, src), w.weight(op, key), w.output(op, dst)
    if op.name == "router_gate" and _router_gate(w, op, x, weight, out):
        return
    if op.repeat > 1:  # wv_group: one task per o_group slice of the input, the weight rows and the output
        for xs, ws, ys in zip(w.pk.split(x, op.repeat, 1), w.pk.split(weight, op.repeat, 0),
                              w.pk.split(out, op.repeat, 1), strict=True):
            w.pk.linear_layer(input=xs, weight=ws, output=ys, grid_dim=(_linear_tasks(ys.dim(1)), 1, 1),
                              block_dim=BLOCK)
        return
    w.pk.linear_layer(input=x, weight=weight, output=out, grid_dim=(_linear_tasks(out.dim(1)), 1, 1),
                      block_dim=BLOCK)


def _markov_head_argmax(w: _Wiring, op: Any) -> None:
    """A fused Markov step's head with its argmax (markov_head_fusions, patch 0050): 0043's BF16 loop over the
    head's rows with the draft logits added, rounded as linear_swapAB rounds them, then argmax_partial's argmax and
    argmax_pack's lanes straight into the rank's slots for the step's exchange; the logits are not stored."""
    _, pack, ar = w.markov_heads[op.index]
    res = op.attrs["residual"]
    (src,) = [k for k in op.inputs if k != res]
    (key,) = op.weights
    if w.packed(op, key) is not None:
        raise WiringError(f"MPK wiring: {_label(op)}: the fused Markov head is the BF16 loop; "
                          f"{key} is packed, MPK_MARKOV_FUSED=0")
    tasks = _linear_tasks(next(iter(op.outputs.values()))[1])  # the head's grid, as on linear_swapAB
    rows = next(iter(op.outputs.values()))[0]
    slots = w.pk.new_tensor(dims=(rows, tasks * 8), dtype=w.pkm.bfloat16, name=w._name(pack, "argmax_slots"),
                            io_category="cuda_tensor")
    w.head_slots[ar.index] = slots
    w.pk.v41_linear_bf16_argmax_layer(input=w.input(op, src), weight=w.weight(op, key), residual=w.input(op, res),
                                      slots=slots, grid_dim=(tasks, 1, 1), block_dim=BLOCK)


def _linear_residual(w: _Wiring, op: Any) -> None:
    if op.index in w.markov_heads:  # the head runs its step's argmax and pack too (markov_head_fusions, 0050)
        _markov_head_argmax(w, op)
        return
    res = op.attrs.get("residual", "residual")  # the stream, or the input a DSpark Markov head adds to
    (src,) = [k for k in op.inputs if k != res]
    (dst,), (key,) = op.outputs, op.weights
    residual = w.input(op, res)
    operand = w.packed(op, key)
    if operand is not None:
        _linear_packed(w, w.input(op, src), operand, w.output(op, dst), op.repeat, residual)
        return
    # on a rank, the stream's residual is added once (rank 0), a Markov head's logits slice by every rank
    w.pk.linear_with_residual_layer(input=w.input(op, src), weight=w.weight(op, key), residual=residual,
                                    output=w.output(op, dst), grid_dim=(_linear_tasks(residual.dim(1)), 1, 1),
                                    block_dim=BLOCK, add_residual_once=res == "residual")


def _shared_w13_swiglu(w: _Wiring, op: Any, src: str, key: str) -> None:
    """shared_w13 with shared_act fused (E2): v41_linear_packed_sm90's SwiGLU epilogue writes shared_act, clamped by
    swiglu_limit as the release's Expert.forward; shared_gate_up is never stored and shared_act's op registers
    nothing. Each task's weight rows are its [gate | up] halves (the shuffle in `packed`, one group a task)."""
    rows, x = op.outputs["shared_gate_up"], w.input(op, src)
    tasks, _cols = _swiglu_tasks(rows[1] // 2)
    codes, scale, fmt = w.packed(op, key, groups=tasks)
    out = w.output(op, "shared_act", dims=(rows[0], rows[1] // 2))
    w.fused_outputs.add("shared_act")
    w.pk.v41_linear_packed_layer(input=x, weight=codes, scale=scale, output=out, grid_dim=(tasks, 1, 1),
                                 block_dim=BLOCK, fmt=fmt, rows_bounded=_rows(w), act=True, limit=w.swiglu_limit)


def _silu_mul(w: _Wiring, op: Any) -> None:
    (src,), (dst,) = op.inputs, op.outputs
    if dst in w.fused_outputs:  # its w13 wrote it (E2)
        return
    if _narrow(w):
        raise WiringError(f"MPK wiring: {_label(op)}: silu_mul_hopper runs the step's qo_indptr tokens "
                          f"({w.pk.max_num_batched_tokens}), not its plan's {w.plan.rows} rows: row "
                          f"{w.plan.rows} would be read and written past its buffers (a packed w13 fuses it, E2)")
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


def _moe_grid(op: Any, out_dim: int) -> tuple[int, int, int]:
    """(expert stride, column tasks, 1): see SM90_MOE_EXPERT_STRIDE."""
    if out_dim % MOE_TILE_COLS:
        raise WiringError(f"MPK wiring: {_label(op)}: {out_dim} output columns are not whole {MOE_TILE_COLS}-row "
                          f"MoE tiles")
    return SM90_MOE_EXPERT_STRIDE[kernel_of(op)], out_dim // MOE_TILE_COLS, 1


def _act_quant() -> bool:
    """MPK_ACT_QUANT=1 (patch 0045): the routed experts quantize their activations as the release's linear() does
    before an FP8 / FP4 GEMM (act_quant: E4M3 per 32 along K, UE8M0 scale), the x of the W13 + SwiGLU and the act of
    the W2 + combine, exactly as the CPU runtime's SI_CPU_ACT_QUANT=1 (moe_device_check --act-quant). Only those two
    mma paths have it: a routed expert on any other path is refused, not run unquantized. The shared expert and the
    dense linears stay bf16. Default 0 (off)."""
    mode = os.environ.get("MPK_ACT_QUANT") or "0"
    if mode not in ("0", "1"):
        raise WiringError(f"MPK wiring: MPK_ACT_QUANT={mode!r}; expected 0 or 1")
    return mode == "1"


def _refuse_act_quant(op: Any, why: str) -> None:
    if _act_quant():
        raise WiringError(f"MPK wiring: {_label(op)}: MPK_ACT_QUANT=1 needs the routed W13 + SwiGLU (FP4, 16-row "
                          f"tiles, K a multiple of 128) and the W2 + combine mma paths; {why}")


def _moe_packed(w: _Wiring, op: Any, x: Any, operand: tuple[Any, Any, str], out: Any, w13: bool,
                act: bool = False) -> None:
    """Routed experts whose weights stayed packed: v41_moe_packed_sm90. grid.x is the expert stride, one task per
    routed (token, slot) pair up to the expert count, so at decode each active expert has its own task; grid.y
    cuts each expert's rows so the busy tasks stay near PACKED_LINEAR_TASKS (patch 0033): a slot whose expert another
    rank holds exits at once, so the cut counts the slots expected here, stride x held / experts (1.5 of 6 at R 1
    on a world-4 rank: 72 column tasks, not 18). MPK_MOE_SPLIT=all: every slot counted, the cut before 0033 (an A/B
    of the extra early-exit tasks). act: experts_act fused (E2), `out` the (B, top-k, I) activation, grid.y cutting
    its I columns."""
    codes, scale, fmt = operand
    routing = w.input(op, "routing_indices")
    stride = min(routing.dim(0), out.dim(0) * out.dim(1))  # the active experts are global ids, held here or not
    split = os.environ.get("MPK_MOE_SPLIT", "held")
    if split not in ("held", "all"):
        raise WiringError(f"MPK_MOE_SPLIT={split!r}: held (the slots expected on this rank) or all")
    held = codes.dim(0) if split == "held" else routing.dim(0)
    rows = _packed_rows(out.dim(2), max(1, PACKED_LINEAR_TASKS * routing.dim(0) // (stride * held)))
    k = x.dim(x.num_dims - 1)
    if not (act and fmt == "fp4" and rows % 16 == 0 and k % 128 == 0):
        _refuse_act_quant(op, f"this one is {'W13 + SwiGLU' if act else 'W13' if w13 else 'W2'} {fmt} at {rows}-row "
                              f"tasks, K {k}")
    # patch 0049: the tasks cut the step's useful experts instead of one mask entry and a fixed width each. It pays
    # only above stride 6 (measured: R1 at stride 6 gains nothing, the scan adds ~0.3 us warm; R6 at stride 36 is
    # 35.0 -> 25.8 us bf16 at 21 distinct experts, and +2 us at the n = 36 worst case). MPK_MOE_SPLIT_ACTIVE=0: off.
    active = (
        act
        and fmt == "fp4"
        and stride > 6
        and rows % 32 == 0
        and out.dim(2) % rows == 0
        and os.environ.get("MPK_MOE_SPLIT_ACTIVE", "1") != "0"
    )
    # Run6 H200 matched k=5: grid preserves decoded ids/histograms and lowers pass time. Keep other shapes unchanged.
    default_width = "grid" if active and (out.dim(0), out.dim(2), stride, rows) == (6, 576, 36, 192) else "whole"
    width = os.environ.get("MPK_MOE_SPLIT_WIDTH", default_width)
    if width not in ("whole", "grid"):
        raise WiringError(f"MPK_MOE_SPLIT_WIDTH={width!r}: whole or grid (default for active R6/C576/stride36)")
    w.pk.v41_moe_packed_layer(
        input=x,
        weight=codes,
        scale=scale,
        moe_routing_indices=routing,
        moe_mask=w.input(op, "moe_mask"),
        output=out,
        grid_dim=(stride, out.dim(2) // rows, 1),
        block_dim=BLOCK,
        fmt=fmt,
        w13=w13,
        expert_lo=w.expert_lo,
        rows_bounded=_rows(w),
        act=act,
        limit=w.swiglu_limit,
        act_quant=_act_quant(),
        split=active,
        split_rows=rows if active and width == "grid" else 0,
    )


def _combine_fusion(w: _Wiring, op: Any) -> tuple[Any, Any, Any] | None:
    """(shared_w2, experts_w2, moe_combine) of `op`'s layer when the three run as one packed task (E3): the routed
    W2 FP4 and the shared W2 FP8 both packed, the shared W2 without a residual (the hc sub-layer) or o_group repeat.
    shared_w2 and experts_w2 both ask, so both registrars agree."""
    if (op.layer, "combine") in w.side_values:
        return w.side_values[(op.layer, "combine")] or None
    ops = {o.name: o for o in w.plan.ops if o.layer == op.layer and o.stage == op.stage and
           o.name in ("shared_w2", "experts_w2", "moe_combine")}
    shared, experts, combine = (ops.get(n) for n in ("shared_w2", "experts_w2", "moe_combine"))
    ok = None not in (shared, experts, combine) and "residual" not in shared.inputs and shared.repeat == 1 and \
        getattr(w.weights.get((experts.index, "experts.w2")), "fmt", None) == "fp4_row32" and \
        SM90_PACKED_FORMATS.get(getattr(w.weights.get((shared.index, "shared_experts.w2")), "fmt", None)) == "fp8"
    w.side_values[(op.layer, "combine")] = (shared, experts, combine) if ok else ()
    return w.side_values[(op.layer, "combine")] or None


def _moe_w2_combine(w: _Wiring, shared: Any, experts: Any, combine: Any) -> None:
    """experts_w2 + shared_w2 + moe_combine (E3, patch 0031): one task per output slice computes the rank partial
    moe_combine wrote, so it feeds the allreduce directly; x_shared and expert_out are never stored. Registered at
    experts_w2 (shared_act and expert_act exist by then); shared_w2's and moe_combine's registrations add nothing."""
    codes, scale, _fmt = w.packed(experts, "experts.w2")
    s_codes, s_scale, _sfmt = w.packed(shared, "shared_experts.w2")
    (dst,) = combine.outputs
    out = w.output(combine, dst)
    tasks = out.dim(1) // _packed_rows(out.dim(1), PACKED_LINEAR_TASKS)
    w.fused_outputs.add(dst)
    w.pk.v41_moe_w2_combine_layer(input=w.input(experts, "expert_act"), weight=codes, scale=scale,
                                  moe_routing_indices=w.input(experts, "routing_indices"),
                                  topk_weight=w.input(combine, "topk_weight"),
                                  shared_input=w.input(shared, "shared_act"), shared_weight=s_codes,
                                  shared_scale=s_scale, output=out, grid_dim=(tasks, 1, 1), block_dim=BLOCK,
                                  expert_lo=w.expert_lo, rows_bounded=_rows(w), act_quant=_act_quant())


def _refuse_bf16_expert_cut(w: _Wiring, op: Any, key: str) -> None:
    held, routed = op.weights[key][0], op.inputs["routing_indices"][0]
    if held != routed:
        raise WiringError(f"MPK wiring: op {op.name}#{op.index} holds {held} of {routed} routed experts (expert "
                          f"parallelism) as BF16; moe_linear_sm90_task_impl indexes its weight by the global expert "
                          "id, so only the packed task (v41_moe_packed_sm90, expert_lo) runs a cut")


def _moe_w13(w: _Wiring, op: Any) -> None:
    operand = w.packed(op, "experts.w13")
    if operand is not None:
        # experts_act fused (E2): the clamped SwiGLU in the epilogue, expert_gate_up never stored
        b, k, n = op.outputs["expert_gate_up"]
        out = w.output(op, "expert_act", dims=(b, k, n // 2))
        w.fused_outputs.add("expert_act")
        _moe_packed(w, op, w.input(op, "x_norm"), operand, out, True, act=True)
        return
    _refuse_bf16_expert_cut(w, op, "experts.w13")
    _refuse_act_quant(op, "this one is the bf16 W13")
    out = w.output(op, "expert_gate_up")
    w.pk.moe_w13_linear_layer(input=w.input(op, "x_norm"), weight=w.weight(op, "experts.w13"),
                              moe_routing_indices=w.input(op, "routing_indices"), moe_mask=w.input(op, "moe_mask"),
                              output=out, grid_dim=_moe_grid(op, out.dim(2)), block_dim=BLOCK)


def _moe_silu_mul(w: _Wiring, op: Any) -> None:
    if "expert_act" in w.fused_outputs:  # experts_w13 wrote it (E2)
        return
    x = w.input(op, "expert_gate_up")
    rows = _rows(w)  # one task over the contiguous (R, top-k, 2I): its live rows come first
    w.pk.moe_silu_mul_layer(input=x, output=w.output(op, "expert_act"),
                            grid_dim=(1, 1, 1) if rows else (x.dim(0), x.dim(1), 1), block_dim=BLOCK,
                            rows_bounded=rows)


def _moe_w2(w: _Wiring, op: Any) -> None:
    fused = _combine_fusion(w, op)
    if fused is not None:
        _moe_w2_combine(w, *fused)
        return
    operand = w.packed(op, "experts.w2")
    if operand is not None:
        _moe_packed(w, op, w.input(op, "expert_act"), operand, w.output(op, "expert_out"), False)
        return
    _refuse_bf16_expert_cut(w, op, "experts.w2")
    _refuse_act_quant(op, "this one is the bf16 W2")
    out = w.output(op, "expert_out")
    w.pk.moe_w2_linear_layer(input=w.input(op, "expert_act"), weight=w.weight(op, "experts.w2"),
                             moe_routing_indices=w.input(op, "routing_indices"), moe_mask=w.input(op, "moe_mask"),
                             output=out, grid_dim=_moe_grid(op, out.dim(2)), block_dim=BLOCK)


def _moe_combine(w: _Wiring, op: Any) -> None:
    # moe_mul_sum_add_layer maps grid.x to the rows ((0, 1, -1) residual and output) and grid.y to the columns. On a
    # rank the output is the partial stream (x_partial) and x_shared is the rank's own partial (rank 0's carries the
    # residual), so every rank adds it: add_residual_once=False.
    (dst,) = op.outputs
    if dst in w.fused_outputs and _combine_fusion(w, op) is not None:  # experts_w2 wrote it (E3)
        return
    out = w.output(op, dst)
    rows = _rows(w)
    w.pk.moe_mul_sum_add_layer(input=w.input(op, "expert_out"), weight=w.input(op, "topk_weight"),
                               residual=w.input(op, "x_shared"), output=out,
                               grid_dim=(1 if rows else out.dim(0), _linear_tasks(out.dim(1)), 1), block_dim=BLOCK,
                               add_residual_once=w.shard is None, rows_bounded=rows)


def _router_topk(w: _Wiring, op: Any) -> None:
    why = _check_router(w.plan, op)
    if why:
        raise WiringError(f"MPK wiring: {_label(op)}: {why}")
    w.pk.v41_router_topk_layer(input=w.input(op, "router_logits"), bias=w.weight(op, "gate.bias"),
                               output=(w.output(op, "topk_weight", dtype="fp32"),
                                       w.output(op, "routing_indices", dtype="int32"),
                                       w.output(op, "moe_mask", dtype="int32")),
                               grid_dim=(1, 1, 1), block_dim=BLOCK,
                               routed_scaling_factor=w.plan.derived["routed_scaling_factor"][0], cap=_cap_count(w))


def _inverse_rope(w: _Wiring, op: Any) -> None:
    if op.index in w.fused:  # run by the attend_merge before it (rope_fusions)
        return
    (src,), (dst,) = op.inputs, op.outputs
    heads = w.plan.derived["num_attention_heads"][0]
    w.pk.v41_inverse_rope_layer(input=w.input(op, src), cos=w.weight(op, "cos"), sin=w.weight(op, "sin"),
                                output=w.output(op, dst), grid_dim=(heads // 8 if heads % 8 == 0 else 1, 1, 1),
                                block_dim=BLOCK, head_dim=w.plan.derived["head_dim"][0],
                                rotary_dim=w.plan.derived["qk_rope_head_dim"][0], interleaved=V41_ROPE_INTERLEAVED,
                                pos_base=_pos_base(w, op))


def _attend_split(w: _Wiring, op: Any) -> None:
    partial = w.output(op, "partial", dtype="fp32")
    rows, splits, heads = op.outputs["partial"][:3]  # one task per tile and token row
    lse = w.side_buffer(op, "partial_lse", (rows, splits, heads))
    w.pk.v41_sparse_mla_split_layer(input=w.input(op, "q", view=True), rows=w.input(op, "rows"),
                                    valid=w.env["rows_valid"], cos=w.weight(op, "cos"), sin=w.weight(op, "sin"),
                                    output=(partial, lse), grid_dim=(splits, rows, 1), block_dim=BLOCK,
                                    softmax_scale=w.plan.derived["head_dim"][0] ** -0.5,
                                    pos_base=_pos_base(w, op), **_rope_args(w))


def _attend_merge(w: _Wiring, op: Any) -> None:
    why = _check_merge(w.plan, op)
    if why:
        raise WiringError(f"MPK wiring: {_label(op)}: {why}")
    rows, heads = op.inputs["partial"][0], op.inputs["partial"][2]
    rope, out = w.ropes.get(op.index), w.output(op, "attn_out")
    if rope is not None:  # the inverse RoPE as the epilogue: its output, under its name (rope_fusions)
        (dst,) = rope.outputs
        out, rope = w.output(rope, dst), {"cos": w.weight(rope, "cos"), "sin": w.weight(rope, "sin"),
                                          "pos_base": _pos_base(w, rope), **_rope_args(w)}
    w.pk.v41_sparse_mla_merge_layer(
        input=(w.input(op, "partial"), w.env["partial_lse"]),
        sink=w.weight(op, "attn_sink"),
        output=out,
        grid_dim=(heads // ATTN_MERGE_HEADS if heads % ATTN_MERGE_HEADS == 0 else 1, rows, 1),
        block_dim=BLOCK,
        rope=rope,
    )


def _index_logits(w: _Wiring, op: Any) -> None:
    why = _check_index_logits(w.plan, op)
    if why:
        raise WiringError(f"MPK wiring: {_label(op)}: {why}")
    k = w.input(op, "k")
    pages, page_size, rows = op.inputs["k"][0], op.inputs["k"][1], op.inputs["q"][0]
    out = w.output(op, "out", dims=(rows, pages * page_size))  # every slot of every page; the top-k masks the tail
    w.side_values[("index_valid", op.layer)] = op.outputs["out"][1]
    w.pk.v41_index_logits_layer(input=w.input(op, "q"), weights=w.input(op, "weights"), k=k,
                                k_scale=w.input(op, "k_scale"), output=out, grid_dim=(pages, rows, 1),
                                block_dim=BLOCK)


def _index_topk(w: _Wiring, op: Any) -> None:
    logits = w.input(op, "candidates")
    store = None  # the logits read the latest index K, so the latest index_k_store's layer is their source
    for earlier in w.plan.ops:
        if earlier is op:
            break
        if earlier.name == "index_k_store":
            store = earlier
    if store is None:
        raise WiringError(f"MPK wiring: {_label(op)}: no index_k_store earlier in the plan, so no compress ratio")
    w.pk.v41_index_topk_layer(input=logits, output=w.output(op, "out", dtype="int32"),
                              grid_dim=(1, op.inputs["candidates"][0], 1), block_dim=BLOCK,
                              num_valid=w.side_values.get(("index_valid", op.layer), op.inputs["candidates"][1]),
                              ratio=_compress_ratio(w, store))


def _optional(w: _Wiring, op: Any, key: str) -> Any:
    """The op's input `key` if the plan gives it one (the DSpark position base and accepted count), else None."""
    return w.input(op, key) if key in op.inputs else None


def _pos_base(w: _Wiring, op: Any) -> Any:
    """The DSpark draft block's position base, int32 (1,), if the op reads one (attrs["position_from"], the tensor
    builders/dspark_draft.py names): its rows sit at base + t, not at the metadata's positions (patch 0026)."""
    source = op.attrs.get("position_from")
    return w.input(op, source) if source else None


def _rope_args(w: _Wiring) -> dict[str, Any]:
    return {"rotary_dim": w.plan.derived["qk_rope_head_dim"][0], "interleaved": V41_ROPE_INTERLEAVED}


def _eps(w: _Wiring, op: Any) -> float:
    why = _check_eps(w.plan, op)
    if why:
        raise WiringError(f"MPK wiring: {_label(op)}: {why}")
    return w.plan.derived["rms_norm_eps"][0]


def _kv_offset(w: _Wiring, store: Any) -> int:
    """The KV row's first column in the store's q_a_kv: its last head_dim columns (q_lora_rank in the fused q_a_kv, 0 in
    the DSpark front's Wkv-only projection, dspark_draft.window_store_ops)."""
    return store.inputs["q_a_kv"][1] - w.plan.derived["head_dim"][0]


def _swa_kv_store(w: _Wiring, op: Any) -> None:
    if op.index in w.fused:  # run by the kv_gather that reads its buffer (store_fusions)
        return
    w.pk.v41_swa_kv_store_layer(
        input=w.input(op, "q_a_kv"),
        weight=w.weight(op, "kv_norm.weight"),
        cos=w.weight(op, "cos"),
        sin=w.weight(op, "sin"),
        output=w.output(op, next(iter(op.outputs)), dtype="uint8"),
        grid_dim=(1, 1, 1),
        block_dim=BLOCK,
        head_dim=w.plan.derived["head_dim"][0],
        kv_offset=_kv_offset(w, op),
        eps=_eps(w, op),
        pos_base=_pos_base(w, op),
        count=(
            w.env["dspark_cap_count"]
            if _conf_cap(w) and not any(k.startswith(DSPARK_RING) for k in op.outputs)
            else _optional(w, op, "dspark_accepted")
        ),
        **_rope_args(w),
    )


def _kv_gather(w: _Wiring, op: Any) -> None:
    sparse = "kv_cache_c" in op.inputs
    rows = w.output(op, "rows")
    valid = w.side_buffer(op, "rows_valid", op.outputs["rows"][:2], dtype="int32")  # the split's mask
    window_rows = op.outputs["rows"][1] - (op.inputs["out"][1] if sparse else 0)
    # the ring: swa_cache, or with a block buffer (patch 0038) the draft layer's own, dspark_swa_l<layer>: the step
    # graph's first-shift store writes it; the draft plan alone reads it zeroed
    ring = next(key for key in op.inputs if key == "swa_cache" or key.startswith(DSPARK_RING))
    # the model's window: the window rows, unless the plan pads them (the DSpark draft block's split shares)
    sliding, block = op.attrs.get("sliding_window", window_rows), bool(op.attrs.get("block"))
    # the draft block's own records (patch 0038): then the ring holds the window only
    buffer = dspark_draft.BLOCK in op.inputs
    if block and ("sliding_window" not in op.attrs or sliding + op.outputs["rows"][0] > window_rows
                  or (sliding if buffer else sliding + op.outputs["rows"][0]) > op.inputs[ring][1]):
        raise WiringError(f"MPK wiring: {_label(op)}: a block gather needs attrs['sliding_window'] and "
                          f"sliding_window + rows <= its {window_rows} window rows, and its ring the window "
                          f"(and the block, without a block buffer)")
    store, fused = w.stores.get(op.index), None
    if store is not None:  # the store in the same tasks: it writes its buffer here (store_fusions)
        (written,) = store.outputs
        w.output(store, written, dtype="uint8")  # the ring or the block buffer the gather is handed below
        fused = {
            "input": w.input(store, "q_a_kv"),
            "weight": w.weight(store, "kv_norm.weight"),
            "cos": w.weight(store, "cos"),
            "sin": w.weight(store, "sin"),
            "eps": _eps(w, store),
            "kv_offset": _kv_offset(w, store),
            **_rope_args(w),
        }
    if ring.startswith(DSPARK_RING) and ring not in w.env:
        w.output(op, ring, dtype="uint8", dims=tuple(op.inputs[ring]))
    w.pk.v41_kv_gather_layer(swa=w.input(op, ring), topk=w.input(op, "out") if sparse else None,
                             cache_c=w.input(op, "kv_cache_c") if sparse else None, output=rows, valid=valid,
                             grid_dim=(w.pk.v41_gather_chunks(op.outputs["rows"][1]), op.outputs["rows"][0], 1),
                             block_dim=BLOCK, head_dim=w.plan.derived["head_dim"][0], window_rows=window_rows,
                             sliding=sliding, pos_base=_pos_base(w, op), block=block,
                             block_buffer=w.input(op, dspark_draft.BLOCK) if buffer else None, store=fused)


def _index_q_prep(w: _Wiring, op: Any) -> None:
    rope = _rope_args(w)
    w.pk.v41_index_q_prep_layer(input=(w.input(op, "index_q_bf16"), w.input(op, "index_w_bf16")),
                                cos=w.weight(op, "cos"), sin=w.weight(op, "sin"),
                                output=(w.output(op, "q", dtype="uint8"), w.output(op, "weights", dtype="fp32")),
                                grid_dim=(1, 1, 1), block_dim=BLOCK, head_dim=op.outputs["q"][2], **rope)


def _index_k_store(w: _Wiring, op: Any) -> None:
    w.pk.v41_index_k_store_layer(input=w.input(op, "index_k_proj"), weight=w.weight(op, "indexer.k_norm.weight"),
                                 cos=w.weight(op, "cos"), sin=w.weight(op, "sin"),
                                 output=(w.output(op, "k", dtype="uint8"), w.output(op, "k_scale", dtype="fp32")),
                                 grid_dim=(1, 1, 1), block_dim=BLOCK, ratio=_compress_ratio(w, op), eps=_eps(w, op),
                                 cap=_cap_count(w), **_rope_args(w))


def _kv_compress(w: _Wiring, op: Any) -> None:
    ratio, hd = _compress_ratio(w, op), w.plan.derived["head_dim"][0]
    # the plan's ring: ratio slots, ratio + R_MAX at R > 1 rows (patch 0012; docs/reports/dspark-multirow.md)
    slots = op.buffers["kv_state"][1] if ratio > 1 else 0
    state = w.output(op, "kv_state", dtype="fp32", dims=(slots, 2 * hd)) if ratio > 1 else None
    w.pk.v41_kv_compress_layer(input=w.input(op, "kv_proj"), weight=w.weight(op, "compressor.norm.weight"),
                               cos=w.weight(op, "cos"), sin=w.weight(op, "sin"),
                               output=(w.output(op, "kv_cache_c", dtype="uint8"), w.output(op, "kv_c")), state=state,
                               grid_dim=(1, 1, 1), block_dim=BLOCK, ratio=ratio, eps=_eps(w, op), cap=_cap_count(w),
                               **_rope_args(w))


def _compress_ratio(w: _Wiring, op: Any) -> int:
    """The layer's compress ratio, as its compressor projection's width says: [Gate | A] (2 head_dim) is C2, A
    alone (head_dim) is C1 (mla_attn.py:86-94)."""
    compress = next(o for o in w.plan.ops if o.name == "kv_compress" and o.layer == op.layer)
    return compress.inputs["kv_proj"][1] // w.plan.derived["head_dim"][0]


def _argmax_partial(w: _Wiring, op: Any) -> None:
    if op.index in w.fused:  # a fused Markov step's, run by its head's tasks (markov_head_fusions, 0050)
        return
    (src,) = op.inputs  # logits, or a DSpark row's Markov logits
    value = w.output(op, "partial_value")
    index = w.output(op, "partial_index", integer=True)
    w.pk.argmax_partial_layer(input=w.input(op, src), output=(value, index), grid_dim=(value.dim(1), 1, 1),
                              block_dim=BLOCK, vocab_size=op.inputs[src][1])  # a rank's rows, on a rank


def _argmax_reduce(w: _Wiring, op: Any) -> None:
    if op.index in w.fused:  # run by the argmax allreduce's tail (markov_fusions)
        return
    (dst,) = op.outputs  # the runtime's output token, or a DSpark draft token the next row embeds
    out = w.output_tokens(op) if dst == "token" else w.output(op, dst, integer=True)
    w.pk.argmax_reduce_layer(input=(w.input(op, "partial_value"), w.input(op, "partial_index")),
                             output=out, grid_dim=(1, 1, 1), block_dim=BLOCK)


def _allreduce_tile_cols() -> int:
    """Columns per allreduce tile task: ALLREDUCE_TILE_COLS, or MPK_ALLREDUCE_TILE_COLS for an A/B of fewer, wider
    tiles (512: the 5120 stream as 10 tasks, not 40). Every rank must read the same value."""
    raw = os.environ.get("MPK_ALLREDUCE_TILE_COLS") or str(ALLREDUCE_TILE_COLS)  # unset or empty: the default
    if not raw.isdigit() or int(raw) <= 0 or int(raw) % 8:
        raise WiringError(f"MPK_ALLREDUCE_TILE_COLS={raw!r}: a positive multiple of 8 (columns per tile task)")
    return int(raw)


AR_LL_WORDS = 4  # bf16 per LL word: one 64-bit {value, epoch} per value (patch 0056)


def ar_ll() -> bool:
    """MPK_AR_LL=1 (patch 0056, default 0): every oneshot exchange as NCCL's low-latency protocol
    (tasks/hopper/allreduce.cuh, compiled with -DMPK_AR_LL): each value goes to every peer as one 64-bit store of
    {its bits, the pass's epoch}, and a reader spins on its words until their epoch is the pass's; no fence, no signal,
    no reset. The slots the sums read and their rank-order sum are the same, so it is bit-identical. Only with
    MPK_ALLREDUCE=oneshot; every rank must read the same value."""
    raw = os.environ.get("MPK_AR_LL", "0")
    if raw not in ("0", "1"):
        raise WiringError(f"MPK_AR_LL={raw!r}: 0 or 1")
    if raw == "1" and os.environ.get("MPK_ALLREDUCE", "nvls") != "oneshot":
        raise WiringError("MPK_AR_LL=1 is the oneshot exchange's protocol; it needs MPK_ALLREDUCE=oneshot")
    return raw == "1"


def _oneshot_buffer(w: _Wiring, op: Any, tiles: int, slot: int) -> Any:
    """A oneshot exchange's symmetric buffer, a row per tile: the world's slots of `slot` bf16, 32 trailing bf16 (the
    tile's uint64 signal, or with MPK_AR_LL its pass epoch), then with MPK_AR_LL the world * slot LL words. Marks the
    kernel for -DMPK_AR_LL (persistent_kernel.get_compile_command reads pk.ar_ll)."""
    ll = ar_ll()
    if ll:
        w.pk.ar_ll = True
    return w.pk.new_tensor(
        dims=(tiles, w.shard.world * slot * (1 + AR_LL_WORDS * ll) + 32),
        dtype=w.pkm.bfloat16,
        name=w._name(op, "oneshot_buffer"),
        io_category="nvshmem_tensor",
    )


def _allreduce(w: _Wiring, op: Any) -> None:
    """The sum over ranks of `op`'s one input (x_partial, or the argmax's slots), one tile per ALLREDUCE_TILE_COLS
    columns (MPK_ALLREDUCE_TILE_COLS: _allreduce_tile_cols), params [world, rank], by MPK_ALLREDUCE
    (ALLREDUCE_STRATEGIES):
    - nvls: the NVLS one-shot tile allreduce, one task per tile. Registered directly rather than through
      auto_select_allreduce_implementation, which queries the local device: an H200 node has NVLink multicast.
    - allgather: AllReduceStrategy_AllgatherReduce, world - 1 nvshmem_allgather_strided_put subtasks per tile into
      a symmetric [world, rows, cols] buffer on each peer, then a reduction task per tile (fp32 in rank order,
      tasks/ampere/allreduce.cuh). Plain NVSHMEM puts and signals, no multicast. UNTESTED on SM90.
    - oneshot (patch 0030): nvshmem_oneshot_allreduce, one task per tile: the rank's tile partial put into a
      symmetric [tiles, world * rows * tile + 32] buffer's slot on every peer with a signal, a wait for world - 1
      signals, then the sum of the world slots in rank order (tasks/hopper/allreduce.cuh). One task and one hop per
      tile like nvls, P2P stores instead of a multicast pull: the A/B for the NVLS one-shot's latency."""
    if w.shard is None:
        raise WiringError(f"MPK wiring: {_label(op)} is a collective; it needs the rank's shard (world, rank)")
    from superinfer.mpk.adapters.mirage.runtime.multigpu import (AllReduceStrategy_AllgatherReduce,
                                                                 AllReduceStrategy_NvshmemOneshot,
                                                                 AllReduceStrategy_NvshmemTile)

    strategy = os.environ.get("MPK_ALLREDUCE", "nvls")
    if strategy not in ALLREDUCE_STRATEGIES:
        raise WiringError(f"MPK wiring: MPK_ALLREDUCE={strategy!r}; expected one of {ALLREDUCE_STRATEGIES}")
    ar_ll()  # refuses MPK_AR_LL=1 under another strategy
    ((src, _),), ((dst, _),) = op.inputs.items(), op.outputs.items()
    if (slots := w.head_slots.get(op.index)) is not None:  # a fused Markov head's slots (0050), no pack output
        _allreduce_argmax_step(w, op, slots, slots.dim(0), slots.dim(1), [w.shard.world, w.shard.rank])
        return
    if op.index in w.target_ar:  # the target argmax's lanes, exchanged and reduced in one step (0054)
        _allreduce_target_argmax(w, op)
        return
    x = w.input(op, src)
    out = w.output(op, dst)
    if diagnostic.local_allreduce():  # non-faithful: the rank's own partial, no NVSHMEM and no wait on another rank
        w.pk.copy_layer(x, out, grid_dim=(1, 1, 1), block_dim=BLOCK)
        w.allreduce_tasks += 1
        return
    rows, cols = out.dim(0), out.dim(1)
    tile = _allreduce_tile_cols()
    tasks = cols // tile if cols % tile == 0 else 1
    params = [w.shard.world, w.shard.rank]
    if op.index in w.markov_steps:
        _allreduce_argmax_step(w, op, x, rows, cols, params)
        return
    if op.index in w.ar_posts:
        _allreduce_hc_post(w, op, x, rows, cols, tasks, params)
        _next_prefetch(w, op, x)
        return
    if strategy == "nvls":
        AllReduceStrategy_NvshmemTile().register_tasks(
            w.pk, tensors={"input": x, "output": out}, grid_dim=(tasks, 1, 1), block_dim=BLOCK, params=params)
        w.allreduce_task_count += tasks
        w.allreduce_tiles = max(w.allreduce_tiles, tasks)  # only the tile allreduce indexes NVSHMEM teams
    elif strategy == "oneshot":
        buffer = _oneshot_buffer(w, op, tasks, rows * (cols // tasks))
        cap = _cap_count(w)
        AllReduceStrategy_NvshmemOneshot().register_tasks(
            w.pk, tensors={"input": x, "output": out, "buffer": buffer, **({"cap": cap} if cap is not None else {})},
            grid_dim=(tasks, 1, 1), block_dim=BLOCK, params=params)
        w.allreduce_task_count += tasks
    else:
        buffer = w.pk.new_tensor(dims=(w.shard.world, rows, cols), dtype=w.pkm.bfloat16,
                                 name=w._name(op, "allgather_buffer"), io_category="nvshmem_tensor")
        AllReduceStrategy_AllgatherReduce().register_tasks(
            w.pk, tensors={"input": x, "output": out, "buffer": buffer}, grid_dim=(tasks, 1, 1), block_dim=BLOCK,
            params=params)
        w.allreduce_task_count += tasks * (w.shard.world - 1) + tasks  # put subtasks, then the reductions
    w.allreduce_strategy = strategy
    w.allreduce_tasks += 1
    _next_prefetch(w, op, x)


# The next layer's weights 0046 prefetches, (op, weight key), in the order the layer reads them
NEXT_PREFETCH_WEIGHTS = (("q_a_kv_proj", "Wq.A|Wkv.A"), ("q_b_proj", "Wq.B"), ("wv_group", "Wv.group"),
                         ("o_proj", "out_proj"), ("router_gate", "gate.weight"))
NEXT_PREFETCH_TASKS = 16  # ~2.7 MB a task on a world-4 rank


def _next_prefetch(w: _Wiring, op: Any, x: Any) -> None:
    """MPK_NEXT_PREFETCH=1 (patch 0046, default 0): after a layer's MoE allreduce, NEXT_PREFETCH_TASKS
    v41_prefetch tasks bring the next layer's attention and router weights (NEXT_PREFETCH_WEIGHTS, 42.5 MB on a
    world-4 rank) into L2. Task t waits on its column share of the allreduce's input, the combine tasks the tiles of
    those columns wait on (a whole-input reader would join every tile's event into one), so they start with the
    tiles, after the MoE has streamed its experts (anything issued earlier would be evicted), and before the next
    layer reads them, while the workers wait on the other ranks. Registered after the tiles, they take workers the tiles do not. 0041's own
    prefetch covers a task's weights only once its worker reaches it, too late for the links whose workers are busy
    until just before. Each task issues its rows of every weight and ends; nothing reads its output (the step's end
    event counts it, finished long before). The last layer has none."""
    mode = os.environ.get("MPK_NEXT_PREFETCH") or "0"
    if mode not in ("0", "1"):
        raise WiringError(f"MPK wiring: MPK_NEXT_PREFETCH={mode!r}; expected 0 or 1")
    if mode == "0" or op.stage != "moe" or op.layer is None:
        return
    later = [o for o in w.plan.ops if o.layer is not None and o.layer > op.layer]
    if not later:
        return
    layer = min(o.layer for o in later)
    ops = {o.name: o for o in later if o.layer == layer}
    tensors = []
    for name, key in NEXT_PREFETCH_WEIGHTS:
        other = ops.get(name)
        weight = None if other is None else w.weights.get((other.index, key))
        if weight is None:
            continue
        weight = getattr(weight, "codes", weight)  # a PackedWeight's codes (its scales are 1/32 of them)
        if weight.shape[0] % NEXT_PREFETCH_TASKS:
            raise WiringError(f"MPK wiring: {_label(other)} {key}: {weight.shape[0]} rows are not "
                              f"{NEXT_PREFETCH_TASKS} prefetch tasks; MPK_NEXT_PREFETCH=0")
        tensors.append(w.pk.attach_input(torch_tensor=weight, name=w._name(other, key + "_prefetch")))
    if not tensors:
        return
    done = w.pk.new_tensor(dims=(NEXT_PREFETCH_TASKS, 1), dtype=w.pkm.int32, name=w._name(op, "prefetch_done"),
                           io_category="cuda_tensor")
    w.pk.v41_prefetch_layer(x, tensors, done, grid_dim=(NEXT_PREFETCH_TASKS, 1, 1), block_dim=BLOCK)
    w.prefetch_tasks += NEXT_PREFETCH_TASKS


def _allreduce_hc_post(w: _Wiring, op: Any, x: Any, rows: int, cols: int, tasks: int, params: list[int]) -> None:
    """The oneshot allreduce with the hc_post after it and that post's pre_apply in its tiles (ar_post_fusions,
    patch 0044): it writes the post's trunk and the pre_apply's x, or with a fused rmsnorm an x the post's
    registration norms (v41_hc_norm)."""
    from superinfer.mpk.adapters.mirage.runtime.multigpu import AllReduceStrategy_NvshmemOneshotHcPost

    post = w.ar_posts[op.index]
    nxt = w.posts[post.index]
    # no x is stored: the post must be its only reader, up to the next op that writes x (the pre_apply)
    later = w.plan.ops[w.plan.ops.index(op) + 1:]
    for other in later[:next((i for i, o in enumerate(later) if "x" in o.outputs), len(later))]:
        if other is not post and any(_DERIVED_INPUTS.get(k, k) == "x" for k in other.inputs):
            raise WiringError(f"MPK wiring: {_label(op)}'s x is read by {_label(other)} too; MPK_HC_AR_POST=0")
    b, hc, h = post.outputs["hc_trunk"]
    assert (b, h) == (rows, cols), (post.outputs["hc_trunk"], rows, cols)
    trunk, mix, comb = (w.input(post, k) for k in ("hc_trunk", "hc_post_mix", "hc_comb"))
    pre = w.input(nxt, "hc_pre_mix")
    trunk_out = w.output(post, "hc_trunk", dims=(b, hc * h))
    if w.epilogues.get(nxt.index) is None:
        y = w.output(nxt, "x")
    else:
        y = w.pk.new_tensor(dims=(b, h), dtype=w.pkm.bfloat16, name=w._name(post, "ar_x"), io_category="cuda_tensor")
    w.ar_x[post.index] = y
    buffer = _oneshot_buffer(w, op, tasks, rows * (cols // tasks))
    cap = _cap_count(w)
    AllReduceStrategy_NvshmemOneshotHcPost().register_tasks(
        w.pk, tensors={"input": x, "buffer": buffer, "trunk": w.pk.view(trunk, [b * hc, h]), "post": mix,
                       "comb": comb, "pre": pre, "trunk_out": w.pk.view(trunk_out, [b * hc, h]), "y": y,
                       **({"cap": cap} if cap is not None else {})},
        grid_dim=(tasks, 1, 1), block_dim=BLOCK, params=params)
    w.allreduce_task_count += tasks
    w.allreduce_strategy = "oneshot"
    w.allreduce_tasks += 1


def _allreduce_argmax_step(w: _Wiring, op: Any, slots: Any, rows: int, cols: int, params: list[int]) -> None:
    """The oneshot exchange of a Markov step's argmax slots with the unpack, the token's argmax_reduce and the next
    row's embed in its tail (markov_fusions, patch 0048): it writes the token, which the collect and that embed read,
    and the embed's row. The chain's last step writes the token only (a scratch row for the unused output)."""
    from superinfer.mpk.adapters.mirage.runtime.multigpu import AllReduceStrategy_NvshmemOneshotArgmaxStep

    unpack, token, embed = w.markov_steps[op.index]
    (dst,) = token.outputs
    # no summed slots are stored: the unpack must be their only reader, up to their next writer
    (summed,) = op.outputs
    later = w.plan.ops[w.plan.ops.index(op) + 1:]
    for other in later[:next((i for i, o in enumerate(later) if summed in o.outputs), len(later))]:
        if other is not unpack and summed in other.inputs:
            raise WiringError(f"MPK wiring: {_label(op)}'s {summed} is read by {_label(other)} too; MPK_MARKOV_FUSED=0")
    candidates = unpack.outputs["partial_value"][1]
    tasks = candidates // w.shard.world
    if candidates % w.shard.world or (op.index not in w.markov_head_ar and cols not in (candidates * 8, tasks * 8)):
        raise WiringError(f"MPK wiring: {_label(op)}: {cols} slot lanes for {candidates} candidates over "
                          f"{w.shard.world} ranks; MPK_MARKOV_FUSED=0")
    # CHUNK: the argmax tasks' rows: a fused head's (0050: its partial never registered), else as
    # argmax_reduce_layer reads it (this step's argmax_partial registered last)
    partial = w.markov_head_ar.get(op.index)
    if partial is not None:  # the fused head's candidates, its grid's many (0050)
        tasks, chunk = cols // 8, next(iter(partial.inputs.values()))[1] // (cols // 8)
    else:
        chunk = w.pk.argmax_partial_output_size
    # the table attached under this op's name: the chain's last step borrows row 0's embed weight, which that embed's
    # own task also attaches (w.weight would reuse its name)
    owner = embed if embed is not None else next(o for o in w.plan.ops if o.name == "dspark_markov_embed")
    (key,) = owner.weights
    table = w.weights.get((owner.attrs.get("weight_from", owner.index), key))
    if table is None:
        raise WiringError(f"MPK wiring: {_label(op)}: the markov embed table {key} was not loaded")
    table = w.pk.attach_input(torch_tensor=table, name=w._name(op, "markov_table"))
    dim = table.dim(1)
    e = (w.output(embed, next(iter(embed.outputs))) if embed is not None else
         w.pk.new_tensor(dims=(rows, dim), dtype=w.pkm.bfloat16, name=w._name(op, "markov_e_unused"),
                         io_category="cuda_tensor"))
    buffer = _oneshot_buffer(w, op, 1, rows * cols)
    AllReduceStrategy_NvshmemOneshotArgmaxStep().register_tasks(
        w.pk, tensors={"input": slots, "buffer": buffer, "table": table,
                       "token": w.output(token, dst, integer=True), "e": e},
        grid_dim=(1, 1, 1), block_dim=BLOCK,
        params=params + [tasks, chunk, int(embed is not None)])
    w.allreduce_task_count += 1
    w.allreduce_strategy = "oneshot"
    w.allreduce_tasks += 1


def _allreduce_target_argmax(w: _Wiring, op: Any) -> None:
    """The target argmax as one oneshot step (target_argmax_fusions, patch 0054): the lm_head tasks' lanes gathered
    from the logits rows into a scratch slot row, exchanged and reduced by 0048's tail into the reduce's token
    tensor (the runtime's output_tokens for a "token", exactly as _argmax_reduce), so its readers see the same
    buffer and layout."""
    from superinfer.mpk.adapters.mirage.runtime.multigpu import AllReduceStrategy_NvshmemOneshotArgmaxLanesStep

    head, _partial, _pack, _unpack, reduce = w.target_ar[op.index]
    (logits,), (dst,) = head.outputs, reduce.outputs
    rows, width = head.outputs[logits]
    tasks = _linear_tasks(width)
    slots = w.pk.new_tensor(dims=(rows, tasks * 8), dtype=w.pkm.bfloat16, name=w._name(op, "argmax_slots"), io_category="cuda_tensor")
    buffer = _oneshot_buffer(w, op, 1, rows * tasks * 8)  # its exchange is 0048's, so MPK_AR_LL's layout too
    AllReduceStrategy_NvshmemOneshotArgmaxLanesStep().register_tasks(
        w.pk,
        tensors={
            "logits": w.env[logits],
            "slots": slots,
            "buffer": buffer,
            "token": w.output_tokens(reduce) if dst == "token" else w.output(reduce, dst, integer=True),
        },
        grid_dim=(1, 1, 1),
        block_dim=BLOCK,
        params=[w.shard.world, w.shard.rank, tasks, width // tasks],
    )
    w.allreduce_task_count += 1
    w.allreduce_strategy = "oneshot"
    w.allreduce_tasks += 1


def _argmax_slots(w: _Wiring, op: Any) -> None:
    if op.index in w.fused:  # run by the argmax allreduce's tail (markov_fusions)
        return
    shard = w.shard
    if shard is None:
        raise WiringError(f"MPK wiring: {_label(op)} belongs to a rank plan; it needs the rank's shard")
    common = dict(world=shard.world, rank=shard.rank, vocab_lo=shard.vocab[0], grid_dim=(1, 1, 1), block_dim=BLOCK)
    if op.name == "argmax_pack":
        w.pk.v41_argmax_slots_layer(w.input(op, "partial_value"), w.input(op, "partial_index"),
                                    w.output(op, "argmax_slots"), pack=True, **common)
    else:
        w.pk.v41_argmax_slots_layer(w.output(op, "partial_value"), w.output(op, "partial_index", integer=True),
                                    w.input(op, "argmax_slots"), pack=False, **common)


def _engram_hash(w: _Wiring, op: Any) -> None:
    """The layer's multipliers, primes and row offsets (op.attrs, from NgramHashMapping) as one int64 constant."""
    torch = w.torch
    constants = torch.tensor([*op.attrs["multipliers"], *op.attrs["primes"], *op.attrs["offsets"]],
                             dtype=torch.int64, device=w.meta["tokens"].device)
    w.meta.setdefault("engram_constants", {})[op.layer] = constants
    w.pk.v41_engram_hash_layer(w.input(op, "ngram_token_ids"),
                               w.pk.attach_input(torch_tensor=constants, name=w._name(op, "constants")),
                               w.output(op, "engram_hash_ids", dtype="int32"), grid_dim=(1, 1, 1), block_dim=BLOCK)


def _engram_ngram(w: _Wiring, op: Any) -> None:
    """The step's windows from the runtime's own token buffer (meta `tokens`), through the compression lut: meta
    `engram_token_table` (the tokenizer's CompressedTokenizer.lookup_table, int32 [vocab]), the identity when the
    config compresses nothing."""
    torch = w.torch
    lut = w.meta.get("engram_token_table")
    if lut is None:
        if op.attrs["compressed_vocab"]:
            raise WiringError(f"MPK wiring: {_label(op)} needs the tokenizer's compression table "
                              f"(engram_compressed_vocab_size {op.attrs['compressed_vocab']}) as meta "
                              "engram_token_table, int32 [vocab_size]")
        lut = torch.arange(w.plan.derived["vocab_size"][0], dtype=torch.int32, device=w.meta["tokens"].device)
        w.meta["engram_token_table"] = lut
    w.pk.v41_engram_ngram_layer(w.runtime_meta("tokens"), w.pk.attach_input(torch_tensor=lut, name=w._name(op, "lut")),
                                w.output(op, "ngram_token_ids", integer=True), order=op.attrs["order"],
                                pad_token_id=op.attrs["pad_token_id"], grid_dim=(1, 1, 1), block_dim=BLOCK)


def _engram_gather(w: _Wiring, op: Any) -> None:
    """Rows read zero-copy from the layer's pinned host table (engram_host.map_host_tables), never uploaded."""
    table = (w.host_tables or {}).get(op.layer)
    if table is None:
        raise WiringError(f"MPK wiring: {_label(op)} has no host table for layer {op.layer}: map it with "
                          "superinfer.mpk.adapters.mirage.engram_host.map_host_tables and pass host_tables")
    rows, dim = op.weights["engram.embed.weight"]
    if tuple(table.codes.shape) != (rows, dim):
        raise WiringError(f"MPK wiring: {_label(op)} host table is {tuple(table.codes.shape)}, the plan's "
                          f"{(rows, dim)}")
    codes = w.pk.attach_input(torch_tensor=table.codes, name=w._name(op, "table"))
    scale = (None if table.scales is None
             else w.pk.attach_input(torch_tensor=table.scales, name=w._name(op, "table_scale")))
    w.pk.v41_engram_gather_host_layer(w.input(op, "engram_hash_ids"), codes, scale, w.output(op, "engram_rows"),
                                      row_start=op.attrs["row_start"], grid_dim=(1, 1, 1), block_dim=BLOCK)


def _engram_projection(w: _Wiring, op: Any) -> None:
    """The KV projection on the linear tasks: rows [B, IDS, DIM] viewed [B, IDS * DIM] -> kv [B, (HC + 1) * H]."""
    batch, ids, dim = op.inputs["engram_rows"]
    x = w.pk.view(w.input(op, "engram_rows"), [batch, ids * dim])
    out = w.output(op, "engram_kv", dims=(batch, math.prod(op.outputs["engram_kv"][1:])))
    operand = w.packed(op, "engram.wkv")
    if operand is not None:
        _linear_packed(w, x, operand, out, 1)
        return
    w.pk.linear_layer(input=x, weight=w.weight(op, "engram.wkv"), output=out,
                      grid_dim=(_linear_tasks(out.dim(1)), 1, 1), block_dim=BLOCK)


def _engram_gate(w: _Wiring, op: Any) -> None:
    from superinfer.mpk.builders.engram import gate_trunk

    trunk_in, trunk_out = gate_trunk(op)  # the module's engram_hidden -> engram_output, the decoder's hc_trunk
    batch, hc, hidden = op.outputs[trunk_out]
    w.pk.v41_engram_gate_layer(w.input(op, trunk_in), w.input(op, "engram_kv"),
                               w.weight(op, "engram.q_weight"), w.weight(op, "engram.k_weight"),
                               w.output(op, trunk_out, dims=(batch, hc * hidden)),
                               eps=op.attrs["eps"], clamp_value=op.attrs["clamp_value"], grid_dim=(1, 1, 1),
                               block_dim=BLOCK)


def _hc(w: _Wiring, op: Any) -> None:
    """The hc ops: the trunk is bf16 (B, HC * H), the mixes fp32, comb (B, HC * HC)."""
    a, common = op.attrs, {"grid_dim": (1, 1, 1), "block_dim": BLOCK}
    hc = a["hc_mult"]
    # pre_apply, split, sinkhorn and post: one task per row (hc_row_grid); every output's dim 0 is the rows
    rows = {"grid_dim": hc_row_grid(next(iter(op.outputs.values()))[0]), "block_dim": BLOCK}
    if op.name == "hc_expand":
        b, _, h = op.outputs["hc_trunk"]
        w.pk.v41_hc_expand_layer(w.input(op, "x"), w.output(op, "hc_trunk", dims=(b, hc * h)),
                                 w.output(op, "hc_pre_mix", dtype="fp32"), **common)
    elif op.name == "hc_pre_apply":
        if op.index in w.fused:  # run by the hc_post before it (post_fusions)
            return
        norm = w.epilogues.get(op.index)
        if norm is None:
            w.pk.v41_hc_pre_apply_layer(w.input(op, "hc_trunk"), w.input(op, "hc_pre_mix"), w.output(op, "x"),
                                        **rows)
        else:  # its rmsnorm's output, written under the rmsnorm's name
            (dst,), (key,) = norm.outputs, norm.weights
            w.pk.v41_hc_pre_apply_layer(w.input(op, "hc_trunk"), w.input(op, "hc_pre_mix"), w.output(norm, dst),
                                        norm_weight=w.weight(norm, key), eps=_eps(w, norm), **rows)
    elif op.name == "hc_prenorm":  # over G tasks (prenorm_split): hc_mixes holds their partials
        b, _, h = op.inputs["hc_trunk"]
        g = prenorm_split(hc, h)
        mixes = w.output(op, "hc_mixes", dtype="fp32", dims=None if g == 1 else (b, g * ((2 + hc) * hc + 1)))
        w.pk.v41_hc_prenorm_layer(w.input(op, "hc_trunk"), w.weight(op, f"hc_{a['site']}_fn"), mixes, hc=hc,
                                  eps=a["norm_eps"], grid_dim=(g, 1, 1), block_dim=BLOCK)
    elif op.name == "hc_split_mixes":
        b = op.outputs["hc_comb"][0]
        mixes, scale, base = (w.input(op, "hc_mixes"), w.weight(op, f"hc_{a['site']}_scale"),
                              w.weight(op, f"hc_{a['site']}_base"))
        h = w.plan.derived["hidden_size"][0]
        g = prenorm_split(hc, h)
        sink = w.sinkhorns.get(op.index)  # its comb is then Sinkhorn's, under the hc_sinkhorn's name
        w.pk.v41_hc_split_mixes_layer(mixes, scale, base, (w.output(op, "hc_pre_mix", dtype="fp32"),
                                                           w.output(op, "hc_post_mix", dtype="fp32"),
                                                           w.output(sink or op, "hc_comb", dtype="fp32",
                                                                    dims=(b, hc * hc))),
                                      hc=hc, pre_eps=a["pre_eps"], post_mult=a["post_mult"],
                                      partials=0 if g == 1 else g, norm_eps=a["norm_eps"], hidden=h,
                                      sinkhorn=None if sink is None else (a["iters"], a["sinkhorn_eps"]), **rows)
    elif op.name == "hc_sinkhorn":
        if op.index in w.fused:  # run by the hc_split_mixes before it (sinkhorn_fusions)
            return
        b = op.outputs["hc_comb"][0]
        comb = w.input(op, "hc_comb")
        w.pk.v41_hc_sinkhorn_layer(comb, w.output(op, "hc_comb", dtype="fp32", dims=(b, hc * hc)), hc=hc,
                                   iters=a["iters"], eps=a["sinkhorn_eps"], **rows)
    elif op.index in w.ar_x:  # run by the allreduce's tiles (ar_post_fusions): the pre_apply's norm, if any
        norm = w.epilogues.get(w.posts[op.index].index)
        if norm is not None:
            (dst,), (key,) = norm.outputs, norm.weights
            w.pk.v41_hc_norm_layer(w.ar_x[op.index], w.weight(norm, key), w.output(norm, dst), eps=_eps(w, norm),
                                   **rows)
    else:  # hc_post: a new trunk buffer, never the one it reads
        b, _, h = op.outputs["hc_trunk"]
        x, trunk, post, comb = (w.input(op, k) for k in ("x", "hc_trunk", "hc_post_mix", "hc_comb"))
        nxt = w.posts.get(op.index)
        if nxt is None:
            w.pk.v41_hc_post_layer(x, trunk, post, comb, w.output(op, "hc_trunk", dims=(b, hc * h)), **rows)
            return
        # and the next site's pre_apply on the trunk it writes: its x, or its rmsnorm's output (norm_epilogues)
        pre, out = w.input(nxt, "hc_pre_mix"), w.output(op, "hc_trunk", dims=(b, hc * h))
        norm = w.epilogues.get(nxt.index)
        if norm is None:
            w.pk.v41_hc_post_pre_apply_layer(x, trunk, post, comb, pre, out, w.output(nxt, "x"), **rows)
        else:
            (dst,), (key,) = norm.outputs, norm.weights
            w.pk.v41_hc_post_pre_apply_layer(x, trunk, post, comb, pre, out, w.output(norm, dst),
                                             norm_weight=w.weight(norm, key), eps=_eps(w, norm), **rows)


def _dspark_features(w: _Wiring, op: Any) -> None:
    (dst,) = op.outputs
    w.pk.v41_dspark_features_layer(tuple(w.input(op, k) for k in op.inputs), w.output(op, dst), grid_dim=(1, 1, 1),
                                   block_dim=BLOCK)


def _conf_cap_task(w: _Wiring) -> None:
    """The cap task at the end of the draft pass (patch 0051): the confidence scores -> rank 0's kept count, written
    into the count tensor for the next launch's verify. Only the part that holds the
    confidence head gets it."""
    if not _conf_cap_on() or "dspark_confidences" not in w.env:
        return
    # no shard: a world of 1, whose count is its own (no exchange, so an ordinary buffer)
    world, rank = (w.shard.world, w.shard.rank) if w.shard is not None else (1, 0)
    buffer = w.pk.new_tensor(dims=(1, world + 2), dtype=w.pkm.int32, name=w.prefix + "dspark_cap_oneshot_buffer",
                             io_category="nvshmem_tensor" if world > 1 else "cuda_tensor")
    w.pk.v41_dspark_conf_cap_layer(w.env["dspark_confidences"], buffer, w.env["dspark_cap_count"],
                                   grid_dim=(1, 1, 1), block_dim=BLOCK, world=world, rank=rank,
                                   threshold=_conf_threshold())


def _dspark_confidence(w: _Wiring, op: Any) -> None:
    (hidden, e), (dst,), (key,) = op.inputs, op.outputs, op.weights
    w.pk.v41_dspark_confidence_layer(w.input(op, hidden), w.input(op, e), w.weight(op, key),
                                     w.output(op, dst, dtype="fp32"), grid_dim=(1, 1, 1), block_dim=BLOCK)


def _dspark_golden(w: _Wiring, op: Any) -> None:
    (accepted, verified), (dst,) = op.inputs, op.outputs
    w.pk.v41_dspark_golden_layer(w.input(op, accepted), w.input(op, verified), w.output(op, dst, integer=True),
                                 grid_dim=(1, 1, 1), block_dim=BLOCK)


def _dspark_accept(w: _Wiring, op: Any) -> None:
    (drafts, ids), (accepted, golden, position) = op.inputs, op.outputs
    w.pk.v41_dspark_accept_layer(w.input(op, drafts), w.input(op, ids), w.output(op, accepted, dtype="int32"),
                                 w.output(op, golden, integer=True), w.output(op, position, dtype="int32"),
                                 grid_dim=(1, 1, 1), block_dim=BLOCK)


def _dspark_collect(w: _Wiring, op: Any) -> None:
    golden, *tokens = op.inputs
    chain, drafts = op.outputs
    w.pk.v41_dspark_collect_layer(w.input(op, golden), [w.input(op, t) for t in tokens],
                                  w.output(op, chain, integer=True), w.output(op, drafts, integer=True),
                                  grid_dim=(1, 1, 1), block_dim=BLOCK)


def _spec_verify(w: _Wiring, op: Any) -> None:
    (drafts, targets), (accepted, verified) = op.inputs, op.outputs
    w.pk.mtp_verify_strict_layer(draft_token_ids=w.input(op, drafts), target_token_ids=w.input(op, targets),
                                 accepted_count=w.output(op, accepted, dtype="int32"),
                                 output_tokens=w.output(op, verified, integer=True), grid_dim=(1, 1, 1),
                                 block_dim=BLOCK, num_draft_tokens=op.attrs["k"])


def _spec_commit(w: _Wiring, op: Any) -> None:
    (accepted, verified), (position, committed, count) = op.inputs, op.outputs
    w.pk.mtp_accept_commit_layer(accepted_count=w.input(op, accepted), output_tokens=w.input(op, verified),
                                 current_position=w.runtime_meta("step"),
                                 new_position=w.output(op, position, dtype="int32"),
                                 final_output=w.output(op, committed, integer=True),
                                 num_new_tokens=w.output(op, count, dtype="int32"), grid_dim=(1, 1, 1),
                                 block_dim=BLOCK, num_draft_tokens=op.attrs["k"])


def _spec_scatter(w: _Wiring, op: Any) -> None:
    """Slot `slot` of the step's [1, k] buffer; slot 0's op makes the buffer, the later slots write into it. A module
    input buffer (the draft block's token rows) is the caller's: every slot writes into it."""
    (src,), (dst,) = op.inputs, op.outputs
    tokens = op.name == "dspark_draft_scatter"
    slot, k = op.attrs["slot"], op.attrs["k"]
    out = (w.input(op, dst) if dst in _MODULE_INPUTS else w.env[dst] if slot
           else w.output(op, dst, integer=True) if tokens else w.output(op, dst, dtype="fp32"))
    layer = w.pk.mtp_token_scatter_layer if tokens else w.pk.mtp_float_scatter_layer
    layer(src=w.input(op, src), dst=out, grid_dim=(1, 1, 1), block_dim=BLOCK, batch_size=1, num_slots=k,
          slot_idx=slot)


def _spec_handoff(w: _Wiring, op: Any) -> None:
    """eagle3_commit: the step's hand-off to MPK_SPEC_DECODE (dspark_step module docstring). The token row, step,
    prompt length and new_token_nums are the runtime's; the drafts snapshot `PREV_DRAFTS` is the next verify's
    input buffer, written in place; the histogram a zeroed buffer the host reads."""
    (targets, drafts, accepted, hist), (prev,) = op.inputs, op.outputs
    w.pk.eagle3_commit_layer(target_argmax=w.input(op, targets), draft_tokens_new=w.input(op, drafts),
                             accepted_count=w.input(op, accepted), tokens_buffer=w.runtime_meta("tokens"),
                             num_new_tokens=w.runtime_meta("num_new_tokens"), drafts_prev=w.input(op, prev),
                             accept_hist=w.input(op, hist), grid_dim=(1, 1, 1), block_dim=BLOCK,
                             num_draft_tokens=op.attrs["k"], batch_size=w.pk.max_num_batched_tokens,
                             max_seq_len=w.pk.max_seq_length)


def _spec_prepare(w: _Wiring, op: Any) -> None:
    golden, drafts = op.inputs
    w.pk.mtp_prepare_verify_layer(main_token=w.input(op, golden), draft_tokens=w.input(op, drafts),
                                  tokens_buffer=w.runtime_meta("tokens"), step=w.runtime_meta("step"),
                                  num_new_tokens=w.runtime_meta("num_new_tokens"), grid_dim=(1, 1, 1),
                                  block_dim=BLOCK, num_draft_tokens=op.attrs["k"], max_seq_len=w.pk.max_seq_length)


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
    "v41_router_topk_sm90": _router_topk,
    "v41_inverse_rope_sm90": _inverse_rope,
    "v41_sparse_mla_split_sm90": _attend_split,
    "v41_sparse_mla_merge_sm90": _attend_merge,
    "v41_index_logits_sm90": _index_logits,
    "v41_index_topk_sm90": _index_topk,
    "v41_swa_kv_store_sm90": _swa_kv_store,
    "v41_kv_gather_sm90": _kv_gather,
    "v41_index_q_prep_sm90": _index_q_prep,
    "v41_index_k_store_sm90": _index_k_store,
    "v41_kv_compress_sm90": _kv_compress,
    "argmax_partial_sm100": _argmax_partial,
    "argmax_reduce": _argmax_reduce,
    "nvshmem_tile_allreduce": _allreduce,
    "v41_argmax_slots_sm90": _argmax_slots,
    "v41_engram_hash_sm90": _engram_hash,
    "v41_engram_gather_host_sm90": _engram_gather,
    "v41_engram_projection": _engram_projection,
    "v41_engram_gate_sm90": _engram_gate,
    "v41_engram_ngram_sm90": _engram_ngram,
    "v41_dspark_features_sm90": _dspark_features,
    "v41_dspark_confidence_sm90": _dspark_confidence,
    "v41_dspark_golden_sm90": _dspark_golden,
    "v41_dspark_accept_sm90": _dspark_accept,
    "v41_dspark_collect_sm90": _dspark_collect,
    "v41_hc_expand_sm90": _hc,
    "v41_hc_pre_apply_sm90": _hc,
    "v41_hc_prenorm_sm90": _hc,
    "v41_hc_mixes_sm90": _hc,
    "v41_hc_post_sm90": _hc,
    "mtp_verify_strict": _spec_verify,
    "mtp_accept_commit": _spec_commit,
    "mtp_token_scatter": _spec_scatter,
    "mtp_float_scatter": _spec_scatter,
    "mtp_prepare_verify": _spec_prepare,
    "eagle3_commit": _spec_handoff,
}


# -- GPU-ONLY below: written without a device ------------------------------------------------------------------------

class _Wiring:
    """What a registration function sees: the PersistentKernel and the plan's buffers by name."""

    def __init__(self, pk: Any, pkm: Any, torch: Any, plan: Any, weights: Mapping[tuple[int, str], Any],
                 meta: dict[str, Any], shard: Any = None, host_tables: Mapping[int, Any] | None = None) -> None:
        self.pk, self.pkm, self.torch, self.plan, self.weights, self.meta = pk, pkm, torch, plan, weights, meta
        self.host_tables = host_tables  # Engram layer -> engram_host.HostTable (pinned, mapped, never uploaded)
        self.shard = shard  # a tp_shard.TPShard: this kernel is rank shard.rank of shard.world
        self.local = diagnostic.local_allreduce()  # W4A8_DIAG_LOCAL_ALLREDUCE: no symmetric (NVSHMEM) tensors
        self.expert_lo = shard.experts[0] if shard is not None else 0  # the first routed expert this rank holds
        self.allreduce_tasks = 0  # allreduce registrations, for --register-only's count
        self.allreduce_tiles = 0  # the widest allreduce's tile tasks: task_offset 0..tiles-1 index the NVSHMEM teams
        self.allreduce_task_count = 0  # the tasks those registrations add (allgather: puts + reductions)
        self.allreduce_strategy = None  # MPK_ALLREDUCE as the registrations read it
        self.prefetch_tasks = 0  # MPK_NEXT_PREFETCH's v41_prefetch tasks
        self.env: dict[str, Any] = {}
        self.created: set[str] = set()  # the names of the tensors output() made: the DSpark output check reads them
        self.fed: set[str] = set()  # the module inputs read from their caller-written buffers, no producer bound
        self.prefix = ""  # of every tensor name: a kernel of several plans (`_register`'s `more`) numbers ops per plan
        self.side_values: dict[tuple[str, Any], int] = {}  # scalars one registrar leaves for a later one
        self.rope: dict[str, dict[str, Any]] = {}  # "window" | "compressed" -> its cos and sin tables
        self.q_lora_rank = plan.derived["q_lora_rank"][0]
        self.epilogues = norm_epilogues(plan)  # hc_pre_apply index -> its fused rmsnorm (patch 0021)
        self.posts = post_fusions(plan)  # hc_post index -> the hc_pre_apply it runs (patch 0022)
        self.sinkhorns = sinkhorn_fusions(plan)  # hc_split_mixes index -> the hc_sinkhorn it runs (patch 0034)
        self.ropes = rope_fusions(plan)  # attend_merge index -> the attn_inverse_rope it runs (patch 0036)
        self.stores = store_fusions(plan)  # kv_gather index -> the swa_kv_store it runs (patch 0039)
        self.ar_posts = ar_post_fusions(plan)  # allreduce index -> the hc_post its tiles run (patch 0044)
        self.ar_x: dict[int, Any] = {}  # such an hc_post's index -> the x the tiles wrote
        self.markov_steps = markov_fusions(plan)  # argmax_allreduce index -> its unpack, token, next embed (0048)
        self.markov_heads = markov_head_fusions(plan, self.markov_steps)  # head index -> partial, pack, AR (0050)
        self.markov_head_ar = {ar.index: partial for partial, _, ar in self.markov_heads.values()}
        self.head_slots: dict[int, Any] = {}  # such an AR's index -> the slots its head wrote (0050)
        self.target_heads = {} if meta.get("capture_target_top2") else target_argmax_fusions(plan)
        # Diagnostic capture needs the unmodified bf16 logits, not the fused head's argmax lanes (0054).
        heads = {op.index: op for op in plan.ops if op.index in self.target_heads}
        self.target_ar = {ar.index: (heads[h], p, pk, u, r) for h, (p, pk, ar, u, r) in self.target_heads.items()}
        # registrations that add no task: the fused rmsnorms, the hc_pre_applys run by an hc_post, the hc_sinkhorns
        # run by an hc_split_mixes, the attn_inverse_ropes run by an attend_merge and the swa_kv_stores run by a
        # kv_gather
        self.fused = (
            {norm.index for norm in self.epilogues.values()}
            | {op.index for op in self.posts.values()}
            | {op.index for op in self.sinkhorns.values()}
            | {op.index for op in self.ropes.values()}
            | {op.index for op in self.stores.values()}
            | {o.index for step in self.markov_steps.values() for o in step if o is not None}
            | {o.index for partial, pack, _ in self.markov_heads.values() for o in (partial, pack)}
            | {o.index for p, pk, _, u, r in self.target_heads.values() for o in (p, pk, u, r)}
        )
        self.fused_outputs: set[str] = set()  # outputs a w13 epilogue wrote: their act op registers nothing (E2)
        self.swiglu_limit = float(plan.derived.get("swiglu_limit", (0.0,))[0])  # Expert.forward's clamp
        self.prenorm: dict[int, tuple[Any, Any, Any, int]] = {}  # a packed linear's op index -> its norm's x, weight,
        # eps and how many linears take that norm as their prologue
        self.colaunch: dict[int, int] = {}  # a prenorm linear's op index -> other tasks its launch event starts

    def _name(self, op: Any, key: str) -> str:
        safe = "".join(c if c.isalnum() else "_" for c in key)
        return f"{self.prefix}op{op.index}_{op.name}_{safe}"

    def input(self, op: Any, key: str, *, view: bool = False) -> Any:
        """The latest tensor named `key`; with `view`, reshaped to the op's input shape (same element count)."""
        if (row := _DRAFT_ROW.fullmatch(key)) and _DRAFT_ROWS[row[1]] in self.env:
            # the step graph: the heads' row r of the draft pass's hidden or logits, a view of row r
            return self.pk.narrow(self.env[_DRAFT_ROWS[row[1]]], 0, int(row[2]), 1)
        try:
            source = _source(key, set(self.env))
        except KeyError:
            raise WiringError(f"MPK wiring: {_label(op)} input {key} has no producer earlier in the plan") from None
        if source == "tokens":
            return self.pk.attach_input(torch_tensor=self.meta["input_tokens"], name="input_token")
        if source in _MODULE_INPUTS and source not in self.env:  # the buffer _register made; the caller writes it
            self.env[source] = self.pk.attach_input(torch_tensor=self.meta[source], name=source)
            self.fed.add(source)
        if key == "q_a":
            return self.pk.narrow(self.env["q_a_kv"], 1, 0, self.q_lora_rank)
        if view:
            return self.pk.view(self.env[source], list(op.inputs[key]))
        return self.env[source]

    def output(self, op: Any, key: str, *, integer: bool = False, dtype: str = "bf16",
               dims: tuple[int, ...] | None = None) -> Any:
        dtype = "int64" if integer else dtype
        shape = dims or tuple(op.outputs[key])
        name = self._name(op, key)
        self.created.add(name)
        if self.meta.get("capture_target_top2") and not self.prefix and op.name == "lm_head" and key == "logits":
            tensor = self.torch.empty(shape, dtype=self.torch.bfloat16, device=self.meta["tokens"].device)
            self.meta["target_logits_source"] = tensor
            self.meta["target_vocab"] = op.outputs[key][1]
            t = self.pk.attach_input(torch_tensor=tensor, name="__v41_target_logits_source")
            self.env[key] = t
            return self._dspark_alias(op, key, t)
        if key in {"swa_cache", "kv_cache_c", "kv_state", "kv_c", "k", "k_scale"} or key.startswith(DSPARK_RING):
            # init_request_resources resets the page allocator, not these model-owned
            # buffers. In particular, the indexer scores a fixed context range during
            # prefill, including cache rows the current request has not written yet.
            # Keep an owner so every request starts with the same zero state, including
            # the first (native new_tensor uses uninitialized cudaMalloc storage).
            tensor = self.torch.zeros(shape, dtype=getattr(self.torch, _PK_DTYPES[dtype]),
                                      device=self.meta["tokens"].device)
            self.meta.setdefault("request_buffers", {})[name] = tensor
            t = self.pk.attach_input(torch_tensor=tensor, name=name)
            self.env[key] = t
            return self._dspark_alias(op, key, t)
        symmetric = self.shard is not None and self.shard.world > 1 and not self.local and key in _SYMMETRIC and (
            op.name in ("o_proj", "moe_combine", "argmax_pack") or kernel_of(op) == "nvshmem_tile_allreduce")
        t = self.pk.new_tensor(dims=shape, dtype=getattr(self.pkm, _PK_DTYPES[dtype]),
                               name=name, io_category="nvshmem_tensor" if symmetric else "cuda_tensor")
        self.env[key] = t
        return self._dspark_alias(op, key, t)

    def _dspark_alias(self, op: Any, key: str, t: Any) -> Any:
        """A DSpark output (attrs["dspark_output"], its op's first output) is also named by that attr: in the step
        graph the heads read the verify pass's features and the draft pass's hidden and logits by it, after later
        ops have overwritten the plain name (`x`)."""
        if "dspark_output" in op.attrs and key == next(iter(op.outputs)):
            self.env[op.attrs["dspark_output"]] = t
        return t

    def side_buffer(self, op: Any, key: str, dims: tuple[int, ...], dtype: str = "fp32") -> Any:
        """A buffer a task writes beside its plan output, for a later task (the split pass's LSE, the gather's mask)."""
        t = self.pk.new_tensor(dims=dims, dtype=getattr(self.pkm, _PK_DTYPES[dtype]), name=self._name(op, key),
                               io_category="cuda_tensor")
        self.env[key] = t
        return t

    def runtime_meta(self, key: str) -> Any:
        """The runtime's own meta tensor `key` (tokens, step, num_new_tokens), attached once."""
        name = f"meta_{key}"
        if name not in self.env:
            self.env[name] = self.pk.attach_input(torch_tensor=self.meta[key], name=name)
        return self.env[name]

    def output_tokens(self, op: Any) -> Any:
        t = self.pk.attach_input(torch_tensor=self.meta["output_tokens"], name="output_token")
        self.env["token"] = t
        return t

    def weight(self, op: Any, key: str) -> Any:
        tensor = self.weights.get((op.attrs.get("weight_from", op.index), key))  # a DSpark head row reads row 0's
        if tensor is None and key in ("cos", "sin") and op.name in V41_ROPE_OPS:
            return self.pk.attach_input(torch_tensor=self.rope_table(op, key), name=self._name(op, key))
        if tensor is None:
            raise WiringError(f"MPK wiring: {_label(op)} kernel {kernel_of(op)} weight {key} was not loaded")
        if key in _GATE_UP:  # [w1 | w3] -> per silu task [w1_c | w3_c]
            half = tensor.shape[0] // 2
            gate = self.pk.attach_input(torch_tensor=tensor[:half], name=self._name(op, key + "_gate"))
            up = self.pk.attach_input(torch_tensor=tensor[half:], name=self._name(op, key + "_up"))
            return self.pk.shuffle_tensors([gate, up], 0, _linear_tasks(tensor.shape[0]) // 2, self._name(op, key))
        return self.pk.attach_input(torch_tensor=tensor, name=self._name(op, key))

    def packed(self, op: Any, key: str, groups: int | None = None) -> tuple[Any, Any, str] | None:
        """(codes, row scales, "fp8" | "fp4") of a plan weight `fuse_weights` kept packed, or None for a BF16 one.
        Codes stay as stored; the scales are one UE8M0 byte per row and 32 values (`PackedWeight.row_scales`).
        A gate/up weight is interleaved per silu task exactly as `weight` interleaves the BF16 rows, or in `groups`
        groups (the fused SwiGLU tasks, `_swiglu_tasks`)."""
        tensor = self.weights.get((op.index, key))
        fmt = SM90_PACKED_FORMATS.get(getattr(tensor, "fmt", None))
        if fmt is None:
            return None
        parts = (tensor.codes, tensor.row_scales())
        names = (self._name(op, key + "_codes"), self._name(op, key + "_scale"))
        if key not in _GATE_UP:
            codes, scale = (self.pk.attach_input(torch_tensor=t, name=n) for t, n in zip(parts, names, strict=True))
            return codes, scale, fmt
        groups = groups or _linear_tasks(tensor.shape[0]) // 2
        shuffled = []
        for t, name in zip(parts, names, strict=True):
            half = t.shape[0] // 2
            gate = self.pk.attach_input(torch_tensor=t[:half], name=name + "_gate")
            up = self.pk.attach_input(torch_tensor=t[half:], name=name + "_up")
            shuffled.append(self.pk.shuffle_tensors([gate, up], 0, groups, name))
        return shuffled[0], shuffled[1], fmt

    def rope_table(self, op: Any, key: str) -> Any:
        """The fp32 [max_seq_length, qk_rope_head_dim / 2] cos or sin table of `op`'s layer, built once per kind."""
        why, kind = v41_rope_kind(self.plan, op)
        if why:
            raise WiringError(f"MPK wiring: {_label(op)} kernel {kernel_of(op)} weight {key}: {why}")
        if kind not in self.rope:
            cos, sin = v41_rope_tables(self.torch, self.plan, kind, self.pk.max_seq_length)
            device = self.meta["tokens"].device
            self.rope[kind] = {"cos": cos.to(device), "sin": sin.to(device)}
        return self.rope[kind][key]

    def kv_cache(self, op: Any, key: str) -> Any:
        _, kv_heads, head_dim = op.buffers[key]
        cache = self.torch.zeros((self.pk.max_num_pages, PAGE_SIZE, kv_heads, head_dim), dtype=self.torch.bfloat16,
                                 device=self.meta["tokens"].device)
        self.meta.setdefault("request_buffers", {})[self._name(op, key)] = cache
        return self.pk.attach_input(torch_tensor=cache, name=self._name(op, key))


def fuse_weights(plan: Any, pmap: Any, tensors: dict[str, Any]) -> dict[tuple[int, str], Any]:
    """GPU-ONLY here. `weights.fuse_weights` (shared with every adapter), refusing as `WiringError`."""
    from superinfer.mpk.builders import weights

    try:
        return weights.fuse_weights(plan, pmap, tensors)
    except weights.FusionError as exc:
        raise WiringError(str(exc)) from exc


def fuse_loaded(plan: Any, pmap: Any, buffers: Mapping[Any, Any], written: set[str]) -> dict[tuple[int, str], Any]:
    """GPU-ONLY here. `weights.fuse_loaded` (the buffers MirageRuntime loaded into), refusing as `WiringError`."""
    from superinfer.mpk.builders import packed, weights

    try:
        return weights.fuse_loaded(plan, pmap, buffers, written)
    except (weights.FusionError, packed.PackedLayoutError) as exc:
        raise WiringError(str(exc)) from exc


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _profiler_tensor(torch: Any, device: str) -> Any:
    """MPK_PROFILE=1: the device profiler's buffer, MPK_PROFILE_MB [2048] of uint64 entries, which makes the build a
    profiling one (-DMPK_ENABLE_PROFILING, persistent_kernel.get_compile_command); None otherwise."""
    if os.environ.get("MPK_PROFILE") != "1":
        return None
    entries = int(float(os.environ.get("MPK_PROFILE_MB", "2048")) * 2**20) // 8
    return torch.zeros(entries, dtype=torch.int64, device=device)


class _StepPoller:
    """GPU-ONLY. Records (perf_counter, step[0]) whenever the device's step changes, until `stop`."""

    def __init__(self, torch: Any, step: Any, timeline: list[tuple[float, int]]) -> None:
        import threading

        self.torch, self.step, self.timeline = torch, step, timeline
        self.stream = torch.cuda.Stream(device=step.device)  # a pool stream: non-blocking against the launch's
        self.host = torch.zeros(1, dtype=step.dtype, pin_memory=True)
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        import time

        self.timeline.append((time.perf_counter(), -1))
        self.thread.start()

    def _run(self) -> None:
        import time

        last = -1
        while True:
            finishing = self.done.is_set()  # one read after the launch has synchronized: the final step
            try:
                with self.torch.cuda.stream(self.stream):
                    self.host.copy_(self.step[:1], non_blocking=True)
                self.stream.synchronize()
            except Exception as exc:  # a device fault: where the request was is the first clue (prefill or decode)
                print(f"MPK-STEP: device error after step {last} (the last step observed, -1 none; "
                      f"{len(self.timeline) - 1} changes seen): {type(exc).__name__}", flush=True)
                raise
            value = int(self.host[0])
            if value != last:
                self.timeline.append((time.perf_counter(), value))
                last = value
            if finishing:
                return

    def stop(self) -> None:
        self.done.set()
        self.thread.join()


class _Watchdog:
    """GPU-ONLY, UNTESTED on a device. Once a launch has run `after` seconds (MPK_WATCHDOG_S, default 120; 0 off),
    and every `after` seconds from then until it returns, reads the event counters through a side stream
    (event_counters_func, a copy engine read) and prints what this rank's workers are at, from the task graph the
    compile wrote (event_audit.diagnose: what the blocked workers wait for, a hung task as the producer many wait on).
    Every reading of the launch is kept in `output_dir`/watchdog_rank<N>.json ({rank: [{"t": s, "counters": [...]}]}),
    which `event_audit <graphs> --counters FILE` reads offline into a profile of where the workers wait."""

    def __init__(self, pk: Any, torch: Any, output_dir: str, after: float) -> None:
        import threading

        self.pk, self.torch, self.output_dir, self.after = pk, torch, Path(output_dir), after
        # A new thread starts on device 0: on rank r > 0 the side stream was device 0's and the copy of device r's
        # counters failed "invalid argument" (run 2, ranks 1-3). The launching thread's device is the kernel's.
        self.device = torch.cuda.current_device()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        import time

        from superinfer.mpk.adapters.mirage import event_audit

        self.torch.cuda.set_device(self.device)
        t0, rank, graph, readings = time.perf_counter(), self.pk.mpi_rank, None, []
        while not self.done.wait(self.after):
            try:
                if graph is None:
                    graph = event_audit.Rank(self.output_dir / f"task_graph_rank{rank}.json")
                    stream = self.torch.cuda.Stream(device=self.device)  # non-blocking against the launch's
                    host = self.torch.zeros(len(graph.events), dtype=self.torch.int64, pin_memory=True)
                n = self.pk.event_counters_func(stream.cuda_stream, host.data_ptr())
                counters = [int(c) for c in host[:n].tolist()]
                readings.append({"t": round(time.perf_counter() - t0, 3), "counters": counters})
                (self.output_dir / f"watchdog_rank{rank}.json").write_text(json.dumps({rank: readings}))
                print(f"WATCHDOG rank {rank}: the launch has run {time.perf_counter() - t0:.0f} s", flush=True)
                for line in event_audit.diagnose(graph, counters, self.pk.num_workers):
                    print(line, flush=True)
            except Exception as exc:  # the watchdog never takes the run down
                print(f"WATCHDOG rank {rank}: no reading: {type(exc).__name__}: {exc}", flush=True)
                return

    def stop(self) -> None:
        self.done.set()
        self.thread.join()


class WiredKernel:
    """GPU-ONLY. A compiled offline PersistentKernel for one request row.

    One launch prefills the prompt and decodes greedily to `max_seq_length`. `next_token(history)` serves a greedy
    continuation from the last launch when `history` is a prefix of it, so a request costs one launch; any other
    history resets the request state and launches again, on the same device allocations as the first launch.
    """

    def __init__(self, pk: Any, torch: Any, meta: dict[str, Any], output_dir: str, max_seq_length: int) -> None:
        self.pk, self.torch, self.meta, self.output_dir = pk, torch, meta, output_dir
        self.max_seq_length = max_seq_length
        self.launches = 0
        self._sequence: list[int] = []

    def begin_request(self) -> None:
        """A new request must launch even when its prompt matches the last continuation."""
        self._sequence = []

    def generate(self, prompt: list[int], timeline: list[tuple[float, int]] | None = None) -> list[int]:
        """Prompt plus its greedy continuation, as the device wrote it into the tokens row.

        `timeline`: appended with (perf_counter seconds, step) from the launch to the end, step being the last
        position the device has written (offline prepare_next_batch advances it by one per iteration). A host
        thread reads step[0] through a side stream while the launch runs: a copy engine read, no SM taken from
        the kernel. The first entry is (launch time, -1)."""
        if not 0 < len(prompt) < self.max_seq_length:
            raise RuntimeError(f"MPK wiring: prompt of {len(prompt)} tokens outside [1, {self.max_seq_length})")
        m = self.meta
        self.begin_request()
        for buffer in m.get("request_buffers", {}).values():
            buffer.zero_()
        if "logits_trace" in m:
            m["logits_trace"].fill_(float("nan"))
        if "target_logits_trace" in m:
            m["target_logits_trace"].fill_(float("nan"))
        if "accept_window" in m:
            m["accept_window"].zero_()
        m["tokens"].zero_()
        m["tokens"][0, :len(prompt)] = self.torch.tensor(prompt, dtype=self.torch.int64)
        m["prompt_lengths"].fill_(len(prompt))
        m["step"].zero_()
        m["num_new_tokens"].fill_(1)
        if self.launches:
            # Request state only: init_kernel (persistent_kernel.cuh init_request_resources) resets step, request ids,
            # qo/kv indptr and the page queue; the launch's prepare_kernel resets the queues and event counters.
            # Calling init_func again here leaked a launch's workspace each time: the generated
            # _init_persistent_kernel cudaMallocs every activation and concatenated weight again (213,870,122 B on
            # the G3 fixture at prompt 2048 + 256) and nothing frees them, plus the task, event, queue and TMA tables
            # finalize would free; the 6th launch's re-init hit OOM at its first large cudaMalloc (test.cu:223).
            # The buffers keep the last launch's contents, as they keep the last step's within one launch.
            self.pk.init_request_func()
        poller = None if timeline is None else _StepPoller(self.torch, m["step"], timeline)
        if poller is not None:
            self.torch.cuda.synchronize()
            poller.start()
        after = float(os.environ.get("MPK_WATCHDOG_S", "120"))
        watchdog = (_Watchdog(self.pk, self.torch, self.output_dir, after)
                    if after > 0 and getattr(self.pk, "event_counters_func", None) else None)
        # MPK_PROFILE=1: launches alternate recording off (even) and on (odd), one load and build for the A/B
        profile = getattr(self.pk, "profiler_tensor", None)
        record = profile is not None and self.launches % 2 == 1
        if profile is not None:
            if record:
                profile.zero_()
            self.pk.profile_func(profile.data_ptr() if record else 0)
        import time

        t0 = time.perf_counter()
        try:
            if watchdog is not None:
                watchdog.start()
            self.pk()
            self.torch.cuda.synchronize()
        finally:
            if watchdog is not None:
                watchdog.stop()
            if poller is not None:
                poller.stop()
        seconds = time.perf_counter() - t0
        end = int(m["step"][0]) + 1
        if profile is not None:
            self._profiled(profile, record, seconds, end)
        self.launches += 1
        return [int(t) for t in m["tokens"][0, :end].tolist()]

    def _profiled(self, profile: Any, record: bool, seconds: float, positions: int) -> None:
        """One line per launch of a profiling build (node-profile.sh reads them); a recorded launch's buffer goes to
        `output_dir`/profile_rank<N>.bin with the worker count beside it, for `mpk_profile` to decode."""
        rank = self.pk.mpi_rank
        print(f"MPK-PROFILE launch {self.launches} rank {rank} recording {'on' if record else 'off'}: "
              f"{positions} positions in {seconds:.3f} s, {1e3 * seconds / max(1, positions - 1):.3f} ms per position",
              flush=True)
        if record:
            out = Path(self.output_dir) / f"profile_rank{rank}.bin"
            profile.cpu().numpy().tofile(out)
            out.with_suffix(".json").write_text(json.dumps({"workers": self.pk.num_workers, "launch": self.launches,
                                                            "entries": profile.numel()}))

    def next_token(self, history: list[int]) -> int:
        n = len(history)
        if not (n < len(self._sequence) and self._sequence[:n] == history):
            self._sequence = self.generate(history)
            if n >= len(self._sequence):
                raise RuntimeError(f"MPK wiring: the device stopped at {len(self._sequence)} tokens, before "
                                   f"position {n}")
        return self._sequence[n]


def _eagle3(k: int | None) -> Any:
    """MPK_SPEC_DECODE with k drafts (persistent_kernel._spec_decode_enabled reads the method), or None."""
    if k is None:
        return None
    from superinfer.mpk.adapters.mirage.runtime.speculative import Eagle3Config

    return Eagle3Config(spec_length=k)


def _meta_tensors(torch: Any, max_seq_length: int, max_num_pages: int, device: str, rows: int = 1) -> dict[str, Any]:
    """One request row, `rows` batched tokens (the plan's R: a prefill chunk or a DSpark block): mpk.py
    compensate_meta_tensors' defaults at those sizes, input/output tokens one per batched token. The indices
    snapshot is passed too, so PersistentKernel does not allocate it itself (persistent_kernel.py:519)."""
    def i32(*shape: int, fill: int = 0) -> Any:
        return torch.full(shape, fill, dtype=torch.int32, device=device)

    def i64(*shape: int) -> Any:
        return torch.zeros(shape, dtype=torch.int64, device=device)

    return {"step": i32(1), "tokens": i64(1, max_seq_length), "input_tokens": i64(rows, 1),
            "output_tokens": i64(rows, 1),
            "num_new_tokens": i32(1, fill=1), "prompt_lengths": i32(1), "qo_indptr_buffer": i32(2),
            "paged_kv_indptr_buffer": i32(2), "paged_kv_indices_buffer": i32(max_num_pages),
            "paged_kv_last_page_len_buffer": i32(1), "paged_kv_indices_snapshot": i32(max_num_pages)}


def wire_plan(plan: Any, weights: Mapping[tuple[int, str], Any], *, device: str,
              max_seq_length: int | None = None, shard: Any = None, capture_logits: bool = False,
              host_tables: Mapping[int, Any] | None = None,
              extra_meta: Mapping[str, Any] | None = None) -> WiredKernel:
    """GPU-ONLY. Register every plan op through REGISTRARS on one offline PersistentKernel and compile it.

    `weights`: (op index, weight key) -> bf16 device tensor of the plan's shape (`fuse_weights`), plus
    (op index, "cos"/"sin") for a paged attention op. `max_seq_length` defaults to seq_len + max_new.
    `shard` identifies one tensor-parallel rank in an MPI launch (one NVSHMEM PE per process).
    `host_tables`: Engram layer -> `engram_host.HostTable`, for an Engram module plan's gathers.
    `extra_meta`: meta tensors the caller makes, copied to `device`: the Engram compression lut `engram_token_table`
    (`engram_host.token_table`) for a plan with engram_ngram.
    Refuses, before touching the device, any plan `resolve` refuses.
    """
    require_engram_support(plan)
    if shard is not None and shard.plan is not plan:
        raise WiringError("MPK wiring: the tensor-parallel shard does not own this plan")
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
                         configuration=get_configurations_from_gpu(index), shard=shard, host_tables=host_tables,
                         extra_meta={k: torch.as_tensor(v).to(device) for k, v in (extra_meta or {}).items()})
    output_dir = tempfile.mkdtemp(prefix="mpk-v41-", dir=os.environ.get("W4A8_EIGHT_LOGS"))
    capture = {}
    if capture_logits:
        if shard is not None:
            raise WiringError("MPK wiring: diagnostic logits capture supports one rank")
        trace = torch.empty((plan.max_new, plan.derived["vocab_size"][0]), dtype=torch.bfloat16, device=device)
        meta["logits_trace"] = trace
        capture = {"logits_trace": trace, "logits_trace_start": plan.seq_len}
    pk.compile(output_dir=output_dir, **capture)
    return WiredKernel(pk, torch, meta, output_dir, length)


# the DSpark step graph's inputs the host writes: the draft block's noise rows, the previous drafts, the histogram
STEP_GRAPH_HOST_INPUTS = frozenset({dspark_draft.BLOCK_TOKENS, dspark_step.PREV_DRAFTS, dspark_step.ACCEPT_HIST})


def draft_row_tasks(graph: Mapping[str, Any]) -> list[int]:
    """Draft tasks always process k proposals, not the target's live prompt/verify rows."""
    prefix = f"p{dspark_graph.PARTS.index('draft')}_"
    positions = []
    for i, task in enumerate(graph["all_tasks"]):
        outputs = [view["base_ptr"] for view in task.get("outputs") or []]
        if any(name.startswith(prefix) for name in outputs):
            if not all(name.startswith(prefix) for name in outputs):
                raise WiringError(f"MPK wiring: draft row scope: task {i} mixes draft and non-draft outputs")
            positions.append(i)
    if not positions:
        raise WiringError("MPK wiring: draft row scope: no draft tasks")
    return positions


# the step graph's parts a prefill pass before the prompt's last skips (MPK_PREFILL_SKIP, prefill_skip)
PREFILL_SKIP_PARTS = ("draft", "back")


def _view_intervals(view: Mapping[str, Any]) -> list[tuple[int, int]]:
    """The element intervals a task graph view touches: one per index of its leading dims (the last dim's run, or each
    element when it is strided), or the whole range past 4096 of them; a view without dims (a stand-in) is all of it."""
    if "dims" not in view:
        return [(-(2**62), 2**62)]
    dims, strides, offset = view["dims"], view["strides"], view["offset"]
    lead = math.prod(dims[:-1])
    if not dims or lead * (1 if strides[-1] == 1 else dims[-1]) > 4096:
        return [(offset, offset + sum((d - 1) * s for d, s in zip(dims, strides, strict=True)))]
    out = []
    for index in itertools.product(*(range(d) for d in dims[:-1])):
        base = offset + sum(i * s for i, s in zip(index, strides, strict=False))
        if strides[-1] == 1:
            out.append((base, base + dims[-1] - 1))
        else:
            out.extend((base + j * strides[-1],) * 2 for j in range(dims[-1]))
    return out


def prefill_skip(graph: Mapping[str, Any], *, say: Callable[[str], None] = print) -> list[int]:
    """The task positions of a DSpark step graph's task graph (task_graph_rank<r>.json) that a prefill pass whose
    rows are all prompt tokens with more prompt to come skips, its event still fired (persistent_kernel.cuh
    prefill_skipped, MPK_PREFILL_SKIP): every task whose outputs are all the draft or back part's (`_register` names a
    part's tensors p<n>_..., n its place in dspark_graph.PARTS) or the draft block's token row (dspark_draft.
    BLOCK_TOKENS, from the accept's golden token). DeepInfer's prefill_only draft: such a pass runs the target and the
    front (the accept, main_proj and main_norm, and the store of every row into the draft window), not the draft
    block, the Markov chain or the confidence head. eagle3_commit runs: it advances step. Refuses a task that runs
    and reads a skipped task's output, but the commit's drafts, which it writes only past the prompt (eagle3_commit
    guards pos >= prompt_len) and the last prefill pass rewrites, and a skipped task that reads what a later skipped
    task writes (state carried from the pass before, which the skip would leave older)."""
    prefixes = tuple(f"p{dspark_graph.PARTS.index(name)}_" for name in PREFILL_SKIP_PARTS)
    tasks = graph["all_tasks"]

    def names(task: Mapping[str, Any], key: str) -> list[str]:
        return [t["base_ptr"] for t in task.get(key) or []]

    skip = [i for i, t in enumerate(tasks)
            if (out := names(t, "outputs")) and all(n.startswith(prefixes) or n == dspark_draft.BLOCK_TOKENS for n in out)]
    dead = {n for i in skip for n in names(tasks[i], "outputs")}
    skipped = set(skip)
    for i, t in enumerate(tasks):
        if i in skipped or dspark_step.PREV_DRAFTS in names(t, "outputs"):
            continue
        if read := sorted(set(names(t, "inputs")) & dead):
            raise WiringError(f"MPK wiring: prefill skip: task {i} (type {t['task_type']}, writes "
                              f"{', '.join(names(t, 'outputs')) or '-'}) runs and reads {', '.join(read)}, which a "
                              "skipped task writes")
    # state carried from the pass before: a skipped task reading elements a skipped task writes later in the pass
    # (registration order is topological) reads the previous pass's write, which the skip would leave older
    writes: dict[str, list[tuple[int, list[tuple[int, int]]]]] = {}
    for i in skip:
        for view in tasks[i].get("outputs") or []:
            writes.setdefault(view["base_ptr"], []).append((i, _view_intervals(view)))
    for i in skip:
        for view in tasks[i].get("inputs") or []:
            mine = _view_intervals(view)
            for w, theirs in writes.get(view["base_ptr"], []):
                if w > i and any(a <= d and c <= b for a, b in mine for c, d in theirs):
                    raise WiringError(
                        f"MPK wiring: prefill skip: task {i} (type {tasks[i]['task_type']}) reads "
                        f"{view['base_ptr']} before task {w}, skipped too, writes it in the pass: the "
                        "skip would leave it an older pass's value"
                    )
    by = {name: sum(1 for i in skip if names(tasks[i], "outputs")[0].startswith(prefix))
          for name, prefix in zip(PREFILL_SKIP_PARTS, prefixes, strict=True)}
    say(f"PREFILL-SKIP: {len(skip)} of {len(tasks)} tasks skip in a prefill pass before the prompt's last ("
        + ", ".join(f"{name} {n}" for name, n in by.items())
        + f", block tokens {len(skip) - sum(by.values())}); the target, the front and eagle3_commit run")
    return skip


def wire_step_graph(
    parts: list[tuple[Any, Mapping[tuple[int, str], Any], Any]],
    *,
    k: int | None,
    device: str,
    max_seq_length: int,
    capture_target_top2: bool = False,
    capture_accept_window: bool = False,
) -> WiredKernel:
    """GPU-ONLY, UNTESTED on a device. The DSpark step graph (builders/dspark_graph.py) as one compiled kernel: its
    parts, each (plan, weights, shard or None), registered in order (`_register`'s `more`) under MPK_SPEC_DECODE with
    k drafts, as `step_graph_register` registers them offline. The first part's shard sets the kernel's world and
    rank. Refuses a cross-part input left on its host buffer outside STEP_GRAPH_HOST_INPUTS. The caller writes those
    before each launch: the block's noise rows, zeroed previous drafts and histogram (meta, by name)."""
    import tempfile

    import torch

    from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu

    if capture_accept_window and (not capture_target_top2 or k != 5):
        raise WiringError("acceptance-window capture requires diagnostic target-top2 with k5")
    for plan, _, shard in parts:
        require_engram_support(plan)
        if shard is not None and shard.plan is not plan:
            raise WiringError("MPK wiring: a step-graph part's shard does not own its plan")
    index = torch.device(device).index or 0
    torch.cuda.set_device(index)
    capture = {}
    entries = [(plan, resolve(plan), weights, shard) for plan, weights, shard in parts]
    pk, meta = _register(
        *entries[0][:3],
        length=max_seq_length,
        device="cuda",
        configuration=get_configurations_from_gpu(index),
        shard=entries[0][3],
        more=tuple(entries[1:]),
        spec_k=k,
        extra_meta={"capture_target_top2": True} if capture_target_top2 else None,
    )
    if unbound := sorted(pk.module_inputs_fed - STEP_GRAPH_HOST_INPUTS):
        raise WiringError(f"MPK wiring: no producer bound for {', '.join(unbound)}")
    if os.environ.get("MPK_PREFILL_SKIP") == "1":  # off by default until a node A/B holds ids and accept counts
        pk.prefill_skip = prefill_skip
    if capture_target_top2:
        trace = torch.empty((max_seq_length, meta["target_vocab"]), dtype=torch.bfloat16, device=device)
        meta["target_logits_trace"] = trace
        capture["target_logits_trace"] = trace
    if capture_accept_window:
        trace = torch.empty(256, dtype=torch.int32, device=device)
        meta["accept_window"] = trace
        capture["accept_window"] = trace
    output_dir = tempfile.mkdtemp(prefix="mpk-dspark-", dir=os.environ.get("W4A8_EIGHT_LOGS"))
    pk.compile(output_dir=output_dir, **capture)
    return WiredKernel(pk, torch, meta, output_dir, max_seq_length)


def _register(plan: Any, steps: list[tuple[Any, str, Callable[..., None]]], weights: Mapping[tuple[int, str], Any],
              *, length: int, device: str, configuration: tuple[int, int],
              shard: Any = None, host_tables: Mapping[int, Any] | None = None,
              extra_meta: Mapping[str, Any] | None = None,
              more: tuple[tuple[Any, list[tuple[Any, str, Callable[..., None]]], Mapping[tuple[int, str], Any]], ...]
              = (), spec_k: int | None = None) -> tuple[Any, dict[str, Any]]:
    """One offline PersistentKernel with every step registered; meta tensors on `device`. `shard` (a
    tp_shard.TPShard, whose plan `plan` is) makes it rank shard.rank of shard.world: world_size and mpi_rank come
    from it, and its allreduce ops register as collectives. `extra_meta`: caller-made meta tensors (the Engram
    compression lut, `engram_token_table`). `more`: further (plan, steps, weights) registered after `plan`'s into
    the same kernel, each with its own wiring (its plan's dims and weights) over one tensor namespace, so a part's
    input binds to an earlier part's output of that name (the DSpark step graph, builders/dspark_graph.py); a fourth
    element is the part's own shard (None: replicated), else it shares `shard`. The allreduce counts are the parts'.
    `spec_k`: the kernel runs MPK_SPEC_DECODE with k drafts (Eagle3Config), batched tokens the widest part's rows."""
    parts = [(plan, steps, weights, shard), *(entry if len(entry) == 4 else (*entry, shard) for entry in more)]
    for part, *_ in parts:
        require_engram_support(part)
    import torch

    from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm

    if (extra_meta or {}).get("capture_target_top2"):
        vocab = next(op.outputs["logits"][1] for op in plan.ops if op.name == "lm_head")
        trace_bytes = length * vocab * 2
        if trace_bytes > 512 * 1024**2:
            raise WiringError(f"target top2 trace requires {trace_bytes} bytes/rank; cap is 512 MiB/rank")
    pages = -(-length // PAGE_SIZE)
    rows = max(getattr(part, "rows", 1) for part, *_ in parts)
    meta = _meta_tensors(torch, length, pages, device, rows=rows) | dict(extra_meta or {})
    for op in (op for part, *_ in parts for op in part.ops):  # an Engram module's host-fed inputs: zeroed buffers
        # the caller writes before each launch
        # an op's position base (attrs["position_from"], patch 0026) is a module input too, int32 (1,)
        base = {op.attrs["position_from"]: (1,)} if op.attrs.get("position_from") else {}
        for key, shape in (op.inputs | base).items():
            if key in _MODULE_INPUTS and key not in meta:
                flat = (shape[0], math.prod(shape[1:]))  # the gate reads the trunk as [B, HC * H]
                meta[key] = torch.zeros(flat, dtype=getattr(torch, _PK_DTYPES[_MODULE_INPUTS[key]]), device=device)
    workers, schedulers = configuration
    # W4A8_DIAG_LOCAL_ALLREDUCE: the rank's kernel alone (world_size 1), so NVSHMEM is not compiled in (use_nvshmem).
    # mpi_rank stays the shard's: the runtime selects its card with cudaSetDevice(my_rank) (persistent_kernel.cuh
    # init), and rank 0 there put ranks 1-3 on GPU 0 with pointers into their own cards (init_kernel out of bounds).
    alone = shard is None or diagnostic.local_allreduce()
    pk = pkm.PersistentKernel(
        mode="offline", world_size=1 if alone else shard.world,
        mpi_rank=shard.rank if shard is not None else 0, num_workers=workers, num_local_schedulers=schedulers,
        num_remote_schedulers=0, max_seq_length=length, max_num_batched_requests=1,
        # R tokens per iteration: offline prepare_next_batch feeds a prefill min(R, prompt left) tokens a pass
        max_num_batched_tokens=rows,
        max_num_pages=pages, page_size=PAGE_SIZE, meta_tensors=meta, profiler_tensor=_profiler_tensor(torch, device),
        trace_name="",
        spec_decode_config=_eagle3(spec_k), use_cutlass_kernel=True)
    if spec_k is not None:
        pk.draft_rows = spec_k
        pk.draft_row_tasks = draft_row_tasks
    env: dict[str, Any] = {}
    created: set[str] = set()
    pk.module_inputs_fed = fed = set()
    if _conf_cap_on():
        # the verify rows, so the first launch, before any draft, verifies and stores everything; the cap task
        # overwrites it with the kept count at the end of each draft pass
        env["dspark_cap_count"] = pk.attach_input(
            torch_tensor=torch.full((1,), rows, dtype=torch.int32, device=device), name="dspark_cap_count")
    wirings = []
    for n, (part, part_steps, part_weights, part_shard) in enumerate(parts):
        w = _Wiring(pk, pkm, torch, part, part_weights, meta, shard=part_shard, host_tables=host_tables)
        w.env, w.created, w.fed = env, created, fed  # one namespace: a later part reads an earlier part's outputs
        w.prefix = f"p{n}_" if n else ""
        wirings.append(w)
        for op, _kernel, register in hc_defer(part_steps):
            register(w, op)
        _conf_cap_task(w)
        if spec_k is not None and "token" in env:  # the verify pass's argmax ids are the step's target ids
            env.setdefault(dspark_step.TARGET_IDS, env["token"])
        # A DSpark output (the verify pass's features, the draft pass's hidden and logits) is read after the launch
        # or by the heads, never by a task of its own plan, so no dataflow check sees it go missing; a fusion that
        # drops it (patch 0021's norm epilogue on its pre_apply) leaves the heads reading a buffer nothing writes.
        lost = [f"{_label(op)} ({op.attrs['dspark_output']})" for op in part.ops if "dspark_output" in op.attrs
                and w._name(op, next(iter(op.outputs))) not in created]
        if lost:
            raise WiringError(f"MPK wiring: no task writes the DSpark output of {', '.join(lost)}")
    pk.registered_allreduces = sum(w.allreduce_tasks for w in wirings)
    pk.registered_allreduce_tiles = tiles = max(w.allreduce_tiles for w in wirings)
    pk.registered_allreduce_tasks = sum(w.allreduce_task_count for w in wirings)
    pk.registered_prefetch_tasks = sum(w.prefetch_tasks for w in wirings)
    pk.allreduce_strategy = next((w.allreduce_strategy for w in wirings if w.allreduce_strategy), None)
    # allreduce.cuh indexes teams[task_offset]; init_persistent_kernel creates allocate_nvshmem_teams of them
    if pk.allocate_nvshmem_teams < tiles:
        raise WiringError(f"MPK wiring: {pk.allocate_nvshmem_teams} NVSHMEM teams for allreduce task offsets "
                          f"0..{tiles - 1}: a tile task would read a team past the allocated array")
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


def _glue_probe(pk: Any, pkm: Any, torch: Any, cfg: Mapping[str, Any]) -> list[str]:
    """Register one task of each V4.1 glue kind at the config's shapes on CPU tensors, chained the way a layer chains
    them: index query prep + index-K store -> index logits -> top-k; window store + C2 compressor + top-k -> row
    gather -> split -> merge -> inverse RoPE, and the gather -> split -> merge chain again at R_MAX token rows; a C1
    compressor, a window-only layer's store and gather, the router,
    and the packed operand tasks at the release shapes (q_a_kv and wo_b + residual on E4M3, the routed w13 -> w2
    on E2M1, reading the router's routing and mask, and w2 again on rank 3 of an 8-way expert cut), and rank 3's
    argmax slot pack and unpack. This is how `--compile-only --glue` puts every glue kind
    through codegen and nvcc without the full plan's weights. The rings are the R > 1 plan's, R_MAX slots over."""
    from superinfer.mpk.builders.deepseek_v4_1 import R_MAX

    t = cfg.get("text_config", cfg)
    heads, hd, rope = t["num_attention_heads"], t["head_dim"], t["qk_rope_head_dim"]
    experts, topk = t["n_routed_experts"], t["num_experts_per_tok"]
    ih, idim, itopk = t["index_n_heads"], t["index_head_dim"], t["index_topk"]
    ql, window, eps = t["q_lora_rank"], t["sliding_window"], t["rms_norm_eps"]
    record = hd + hd // 32
    pages, length = 18, pk.max_seq_length
    splits = (window + itopk) // 64

    def new(name: str, dims: tuple[int, ...], dtype: str = "bf16") -> Any:
        return pk.new_tensor(dims=dims, dtype=getattr(pkm, _PK_DTYPES[dtype]), name=f"glue_{name}",
                             io_category="cuda_tensor")

    def attach(name: str, shape: tuple[int, ...], dtype: Any) -> Any:
        return pk.attach_input(torch_tensor=torch.zeros(shape, dtype=dtype), name=f"glue_{name}")

    grid = (1, 1, 1)
    routing, mask = new("routing", (experts, 1), "int32"), new("mask", (experts + 1,), "int32")
    pk.v41_router_topk_layer(input=new("router_logits", (1, experts)), bias=attach("bias", (experts,), torch.float32),
                             output=(new("topk_weight", (1, topk), "fp32"), routing, mask),
                             grid_dim=grid, block_dim=BLOCK, routed_scaling_factor=t["routed_scaling_factor"])
    logits = new("index_logits", (1, pages * PAGE_SIZE))
    cos, sin = attach("cos", (length, rope // 2), torch.float32), attach("sin", (length, rope // 2), torch.float32)
    index_q, index_w = new("index_q", (1, ih, idim), "uint8"), new("index_w", (1, ih), "fp32")
    pk.v41_index_q_prep_layer(input=(new("index_q_bf16", (1, ih * idim)), new("index_w_bf16", (1, ih))), cos=cos,
                              sin=sin, output=(index_q, index_w), grid_dim=grid, block_dim=BLOCK, head_dim=idim,
                              rotary_dim=rope, interleaved=V41_ROPE_INTERLEAVED)
    index_k, index_k_scale = new("index_k", (pages, PAGE_SIZE, idim), "uint8"), new("index_k_scale", (pages, PAGE_SIZE),
                                                                                     "fp32")
    pk.v41_index_k_store_layer(input=new("index_k_proj", (1, idim)),
                               weight=attach("index_k_norm", (idim,), torch.bfloat16), cos=cos, sin=sin,
                               output=(index_k, index_k_scale), grid_dim=grid, block_dim=BLOCK, rotary_dim=rope,
                               ratio=2, eps=eps, interleaved=V41_ROPE_INTERLEAVED)
    pk.v41_index_logits_layer(input=index_q, weights=index_w, k=index_k, k_scale=index_k_scale, output=logits,
                              grid_dim=(pages, 1, 1), block_dim=BLOCK)
    topk_out = new("index_topk", (1, itopk), "int32")
    pk.v41_index_topk_layer(input=logits, output=topk_out, grid_dim=grid, block_dim=BLOCK,
                            num_valid=pages * PAGE_SIZE, ratio=2)
    swa = new("swa_cache", (1, window + R_MAX, record), "uint8")
    pk.v41_swa_kv_store_layer(input=new("q_a_kv", (1, ql + hd)), weight=attach("kv_norm", (hd,), torch.bfloat16),
                              cos=cos, sin=sin, output=swa, grid_dim=grid, block_dim=BLOCK, head_dim=hd,
                              rotary_dim=rope, kv_offset=ql, eps=eps, interleaved=V41_ROPE_INTERLEAVED)
    rows = new("rows", (1, window + itopk, hd))
    cache_c = new("kv_cache_c", (pages, PAGE_SIZE, record), "uint8")
    pk.v41_kv_compress_layer(input=new("kv_proj", (1, 2 * hd)), weight=attach("compressor_norm", (hd,), torch.bfloat16),
                             cos=cos, sin=sin, output=(cache_c, new("kv_c", (1, hd))),
                             state=new("kv_state", (2 + R_MAX, 2 * hd), "fp32"), grid_dim=grid, block_dim=BLOCK,
                             rotary_dim=rope, ratio=2, eps=eps, interleaved=V41_ROPE_INTERLEAVED)
    pk.v41_kv_compress_layer(input=new("kv_proj_c1", (1, hd)),
                             weight=attach("compressor_norm_c1", (hd,), torch.bfloat16), cos=cos, sin=sin,
                             output=(new("kv_cache_c1", (pages, PAGE_SIZE, record), "uint8"), new("kv_c1", (1, hd))),
                             state=None, grid_dim=grid, block_dim=BLOCK, rotary_dim=rope, ratio=1, eps=eps,
                             interleaved=V41_ROPE_INTERLEAVED)
    valid = new("rows_valid", (1, window + itopk), "int32")
    pk.v41_kv_gather_layer(swa=swa, topk=topk_out, cache_c=cache_c, output=rows, valid=valid,
                           grid_dim=(pk.v41_gather_chunks(window + itopk), 1, 1),
                           block_dim=BLOCK,
                           head_dim=hd, window_rows=window, sliding=window)
    # a window-only layer: its own ring (a ring feeding two gathers would fork a join producer, which the task
    # graph refuses; the plan's ring has one reader, its layer's gather)
    swa_w = new("swa_cache_w", (1, window + R_MAX, record), "uint8")
    pk.v41_swa_kv_store_layer(input=new("q_a_kv_w", (1, ql + hd)), weight=attach("kv_norm_w", (hd,), torch.bfloat16),
                              cos=cos, sin=sin, output=swa_w, grid_dim=grid, block_dim=BLOCK, head_dim=hd,
                              rotary_dim=rope, kv_offset=ql, eps=eps, interleaved=V41_ROPE_INTERLEAVED)
    pk.v41_kv_gather_layer(swa=swa_w, topk=None, cache_c=None, output=new("window_rows", (1, window, hd)),
                           valid=new("window_rows_valid", (1, window), "int32"),
                           grid_dim=(pk.v41_gather_chunks(window), 1, 1), block_dim=BLOCK, head_dim=hd,
                           window_rows=window, sliding=window)
    partial, lse = new("partial", (1, splits, heads, hd), "fp32"), new("lse", (1, splits, heads), "fp32")
    pk.v41_sparse_mla_split_layer(input=new("q", (1, heads, hd)), rows=rows, valid=valid, cos=cos, sin=sin,
                                  output=(partial, lse), grid_dim=(splits, 1, 1), block_dim=BLOCK,
                                  softmax_scale=hd ** -0.5, rotary_dim=rope, interleaved=V41_ROPE_INTERLEAVED)
    attn = new("attn_out", (1, heads * hd))
    pk.v41_sparse_mla_merge_layer(input=(partial, lse), sink=attach("sink", (heads,), torch.float32), output=attn,
                                  grid_dim=(heads // 8, 1, 1), block_dim=BLOCK)
    pk.v41_inverse_rope_layer(input=attn, cos=cos, sin=sin,
                              output=new("attn_out_rope", (1, heads * hd)), grid_dim=(heads // 8, 1, 1),
                              block_dim=BLOCK, head_dim=hd, rotary_dim=rope, interleaved=V41_ROPE_INTERLEAVED)
    # the R-row chain at R_MAX token rows (patch 0014): one gather, split and merge task per row, grid.y
    rows_r, valid_r = new("rows_r", (R_MAX, window + itopk, hd)), new("rows_valid_r", (R_MAX, window + itopk), "int32")
    pk.v41_kv_gather_layer(swa=new("swa_cache_r", (1, window + R_MAX, record), "uint8"),
                           topk=new("index_topk_r", (R_MAX, itopk), "int32"),
                           cache_c=new("kv_cache_c_r", (pages, PAGE_SIZE, record), "uint8"), output=rows_r,
                           valid=valid_r,
                           grid_dim=(pk.v41_gather_chunks(window + itopk), R_MAX, 1), block_dim=BLOCK, head_dim=hd,
                           window_rows=window, sliding=window)
    partial_r = new("partial_r", (R_MAX, splits, heads, hd), "fp32")
    lse_r = new("lse_r", (R_MAX, splits, heads), "fp32")
    pk.v41_sparse_mla_split_layer(input=new("q_r", (R_MAX, heads, hd)), rows=rows_r, valid=valid_r, cos=cos,
                                  sin=sin, output=(partial_r, lse_r), grid_dim=(splits, R_MAX, 1), block_dim=BLOCK,
                                  softmax_scale=hd ** -0.5, rotary_dim=rope, interleaved=V41_ROPE_INTERLEAVED)
    pk.v41_sparse_mla_merge_layer(input=(partial_r, lse_r), sink=attach("sink_r", (heads,), torch.float32),
                                  output=new("attn_out_r", (R_MAX, heads * hd)), grid_dim=(heads // 8, R_MAX, 1),
                                  block_dim=BLOCK)
    # the DSpark draft block (patch 0026): R_MAX rows at a position base, one window ring, the block gather (the
    # window and the whole block, padded to equal split shares), the split and inverse RoPE at the base; and the
    # draft-window store of a verify pass's accepted rows (the count)
    base = new("position_base", (1,), "int32")
    swa_d, block_d = new("swa_cache_d", (1, window + R_MAX, record), "uint8"), new("swa_block_d", (1, R_MAX, record),
                                                                                   "uint8")
    pk.v41_swa_kv_store_layer(input=new("q_a_kv_d", (R_MAX, ql + hd)),
                              weight=attach("kv_norm_d", (hd,), torch.bfloat16), cos=cos, sin=sin, output=block_d,
                              grid_dim=grid, block_dim=BLOCK, head_dim=hd, rotary_dim=rope, kv_offset=ql, eps=eps,
                              interleaved=V41_ROPE_INTERLEAVED, pos_base=base,
                              count=new("dspark_accepted", (1,), "int32"))
    width = 192  # window + R_MAX rounded up to the split's 64-row tiles
    rows_d, valid_d = new("rows_d", (R_MAX, width, hd)), new("rows_valid_d", (R_MAX, width), "int32")
    pk.v41_kv_gather_layer(swa=swa_d, topk=None, cache_c=None, output=rows_d, valid=valid_d,
                           grid_dim=(pk.v41_gather_chunks(width), R_MAX, 1), block_dim=BLOCK, head_dim=hd,
                           window_rows=width, sliding=window,
                           pos_base=base, block=True, block_buffer=block_d)
    partial_d = new("partial_d", (R_MAX, width // 64, heads, hd), "fp32")
    lse_d = new("lse_d", (R_MAX, width // 64, heads), "fp32")
    pk.v41_sparse_mla_split_layer(input=new("q_d", (R_MAX, heads, hd)), rows=rows_d, valid=valid_d, cos=cos,
                                  sin=sin, output=(partial_d, lse_d), grid_dim=(width // 64, R_MAX, 1),
                                  block_dim=BLOCK, softmax_scale=hd ** -0.5, rotary_dim=rope,
                                  interleaved=V41_ROPE_INTERLEAVED, pos_base=base)
    attn_d = new("attn_out_d", (R_MAX, heads * hd))
    pk.v41_sparse_mla_merge_layer(input=(partial_d, lse_d), sink=attach("sink_d", (heads,), torch.float32),
                                  output=attn_d, grid_dim=(heads // 8, R_MAX, 1), block_dim=BLOCK)
    pk.v41_inverse_rope_layer(input=attn_d, cos=cos, sin=sin, output=new("attn_out_rope_d", (R_MAX, heads * hd)),
                              grid_dim=(heads // 8, 1, 1), block_dim=BLOCK, head_dim=hd, rotary_dim=rope,
                              interleaved=V41_ROPE_INTERLEAVED, pos_base=base)

    def packed_weight(name: str, shape: tuple[int, ...], fp4: bool) -> tuple[Any, Any]:
        """uint8 codes and row scales, uninitialized: registration and codegen read only dims, dtype and address,
        and the routed experts are 4.5 GB at the release width."""
        k = shape[-1]
        return (pk.attach_input(torch_tensor=torch.empty((*shape[:-1], k // 2 if fp4 else k), dtype=torch.uint8),
                                name=f"glue_{name}_codes"),
                pk.attach_input(torch_tensor=torch.empty((*shape[:-1], k // 32), dtype=torch.uint8),
                                name=f"glue_{name}_scale"))

    hidden, inter = t["hidden_size"], t["moe_intermediate_size"]
    o_width = t["o_groups"] * t["o_lora_rank"]
    q_a_kv = new("packed_q_a_kv", (1, ql + hd))
    codes, scale = packed_weight("wq_a_wkv", (ql + hd, hidden), False)
    pk.v41_linear_packed_layer(input=new("packed_x", (1, hidden)), weight=codes, scale=scale, output=q_a_kv,
                               grid_dim=((ql + hd) // _packed_rows(ql + hd, PACKED_LINEAR_TASKS), 1, 1),
                               block_dim=BLOCK, fmt="fp8")
    codes, scale = packed_weight("wo_b", (hidden, o_width), False)
    pk.v41_linear_packed_layer(input=new("packed_wo_a_out", (1, o_width)), weight=codes, scale=scale,
                               residual=new("packed_residual", (1, hidden)), output=new("packed_x_attn", (1, hidden)),
                               grid_dim=(hidden // _packed_rows(hidden, PACKED_LINEAR_TASKS), 1, 1), block_dim=BLOCK,
                               fmt="fp8")
    stride = min(experts, topk)
    codes, scale = packed_weight("experts_w13", (experts, 2 * inter, hidden), True)
    rows = _packed_rows(2 * inter, PACKED_LINEAR_TASKS // stride)
    pk.v41_moe_packed_layer(input=new("packed_x_norm", (1, hidden)), weight=codes, scale=scale,
                            moe_routing_indices=routing, moe_mask=mask, output=new("packed_gate_up", (1, topk, 2 * inter)),
                            grid_dim=(stride, 2 * inter // rows, 1), block_dim=BLOCK, fmt="fp4", w13=True)
    codes, scale = packed_weight("experts_w2", (experts, hidden, inter), True)
    rows = _packed_rows(hidden, PACKED_LINEAR_TASKS // stride)
    pk.v41_moe_packed_layer(input=new("packed_act", (1, topk, inter)), weight=codes, scale=scale,
                            moe_routing_indices=routing, moe_mask=mask, output=new("packed_expert_out", (1, topk, hidden)),
                            grid_dim=(stride, hidden // rows, 1), block_dim=BLOCK, fmt="fp4", w13=False)
    # rank 3 of an 8-way expert cut: weights for experts [3E/8, 4E/8), routing over all E (patch 0005)
    held = experts // 8
    codes, scale = packed_weight("experts_w2_rank3", (held, hidden, inter), True)
    pk.v41_moe_packed_layer(input=new("packed_act_rank3", (1, topk, inter)), weight=codes, scale=scale,
                            moe_routing_indices=routing, moe_mask=mask,
                            output=new("packed_expert_out_rank3", (1, topk, hidden)),
                            grid_dim=(stride, hidden // rows, 1), block_dim=BLOCK, fmt="fp4", w13=False,
                            expert_lo=3 * held)
    # the slotted argmax of rank 3 of 8 (patch 0006): pack 1 candidate, then unpack the 8 the allreduce delivers.
    # The allreduce itself is NVSHMEM's and compiles only with USE_NVSHMEM (an 8-card build), so it is not probed.
    value, index = new("argmax_value", (1, 1)), new("argmax_index", (1, 1), "int64")
    slots = new("argmax_slots", (1, 8 * 8))
    common = dict(world=8, rank=3, vocab_lo=3 * (t["vocab_size"] // 8), grid_dim=(1, 1, 1), block_dim=BLOCK)
    pk.v41_argmax_slots_layer(value, index, slots, pack=True, **common)
    pk.v41_argmax_slots_layer(new("argmax_values", (1, 8)), new("argmax_indices", (1, 8), "int64"), slots,
                              pack=False, **common)
    probed = set(GLUE_KERNELS.values()) - {"moe_mul_sum_add_sm100", "nvshmem_tile_allreduce"}
    return sorted(probed) + ["v41_linear_packed_sm90", "v41_moe_packed_sm90"]


SPEC_KERNELS = ("mtp_token_scatter_kernel", "mtp_float_scatter_kernel", "mtp_prepare_verify_input_kernel",
                "target_verify_strict_kernel", "mtp_accept_commit_kernel")


def _spec_probe(pk: Any, pkm: Any, k: int, seq: int) -> list[str]:
    """Register one DSpark/MTP verify step with k drafts on CPU tensors: a draft id and its confidence scattered into
    the step's buffers, the golden token and the drafts into the verify batch, strict verify against the target's
    k + 1 argmax ids, and the commit. These bodies are SIMT in tasks/speculative_decoding/, which the hopper header
    includes since 3dfeb06; this is how `--compile-only --spec K` puts them through codegen and nvcc."""

    def new(name: str, dims: tuple[int, ...], dtype: str) -> Any:
        return pk.new_tensor(dims=dims, dtype=getattr(pkm, _PK_DTYPES[dtype]), name=f"spec_{name}",
                             io_category="cuda_tensor")

    one = (1, 1, 1)
    drafts = new("draft_ids", (1, k), "int64")
    pk.mtp_token_scatter_layer(src=new("draft_argmax", (1, 1), "int64"), dst=drafts, grid_dim=one, block_dim=BLOCK,
                               batch_size=1, num_slots=k, slot_idx=0)
    pk.mtp_float_scatter_layer(src=new("confidence", (1, 1), "fp32"), dst=new("confidences", (1, k), "fp32"),
                               grid_dim=one, block_dim=BLOCK, batch_size=1, num_slots=k, slot_idx=0)
    pk.mtp_prepare_verify_layer(main_token=new("golden", (1,), "int64"), draft_tokens=drafts,
                                tokens_buffer=new("tokens", (1, seq), "int64"), step=new("step", (1,), "int32"),
                                num_new_tokens=new("verify_rows", (1,), "int32"), grid_dim=one, block_dim=BLOCK,
                                num_draft_tokens=k, max_seq_len=seq)
    accepted, verified = new("accepted", (1,), "int32"), new("verified", (k + 1,), "int64")
    pk.mtp_verify_strict_layer(draft_token_ids=new("verify_drafts", (k,), "int64"),
                               target_token_ids=new("target_ids", (k + 1,), "int64"), accepted_count=accepted,
                               output_tokens=verified, grid_dim=one, block_dim=BLOCK, num_draft_tokens=k)
    pk.mtp_accept_commit_layer(accepted_count=accepted, output_tokens=verified,
                               current_position=new("position", (1,), "int32"),
                               new_position=new("new_position", (1,), "int32"),
                               final_output=new("committed", (1, seq), "int64"),
                               num_new_tokens=new("committed_count", (1,), "int32"), grid_dim=one, block_dim=BLOCK,
                               num_draft_tokens=k)
    return [name.removesuffix("_kernel") for name in SPEC_KERNELS]


def _worker_calls(nvcc: str, so: Path) -> int | None:
    """CALL instructions in worker_kernel's SASS (cuobjdump beside nvcc, else on PATH), None when it cannot be read. Any call there,
    an extern or a CUDA helper (__fdiv_rn's slowpath, 64-bit div/rem), makes ptxas serialise every wgmma of the
    kernel (C7509: 127ee45, a1bebc6, and a6db5c2 bringing __fdiv_rn back)."""
    import shutil
    import subprocess

    tool = Path(nvcc).parent / "cuobjdump"
    tool = str(tool) if tool.exists() else shutil.which("cuobjdump")
    if tool is None:
        return None
    done = subprocess.run([tool, "-sass", str(so)], capture_output=True, text=True)
    calls, inside = None, False
    for line in done.stdout.splitlines() if done.returncode == 0 else []:
        if "Function : " in line:
            inside = "worker_kernel" in line
            if inside and calls is None:
                calls = 0
        elif inside and re.search(r"\bCALL\.", line):
            calls += 1
    return calls


def _compile_through_nvcc(pk: Any, output_dir: Path, **capture: Any) -> bool:
    """pk.compile up to and including nvcc, into `output_dir`, then stop: codegen of test_rank0.cu, the task graph
    json, the nvcc build (its .so copied into `output_dir`). Nothing is loaded or launched. Prints what it made. An
    sm_90 build fails when worker_kernel has a CALL (`_worker_calls`)."""
    import shutil

    from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm

    real_call = pkm.subprocess.check_call

    nvcc: list[str] = []

    def nvcc_then_stop(cmd: list[str], *args: Any, **kw: Any) -> int:
        print(f"COMPILE-ONLY nvcc: {' '.join(cmd[:2])} ... ({len(cmd)} args)")
        nvcc.append(cmd[0])
        real_call(cmd, *args, **kw)  # pkm.subprocess is the subprocess module itself
        so = cmd[cmd.index("-o") + 1]
        shutil.copy(so, output_dir / Path(so).name)
        raise _Compiled

    pkm.subprocess.check_call = nvcc_then_stop
    try:
        pk.compile(output_dir=str(output_dir), **capture)
    except _Compiled:
        pass
    else:
        print("COMPILE-ONLY: compile returned without reaching nvcc")
        return False
    finally:
        pkm.subprocess.check_call = real_call
        pk.__finalized__ = True  # nothing was loaded, so there is nothing to finalize
    cu, graph = output_dir / "test_rank0.cu", output_dir / "task_graph_rank0.json"
    print(f"COMPILE-ONLY {cu}: {len(cu.read_text().splitlines())} lines")
    print(f"COMPILE-ONLY {graph}: {graph.stat().st_size} bytes")
    sos = sorted(output_dir.glob("*.so"))
    for so in sos:
        print(f"COMPILE-ONLY {so}: {so.stat().st_size} bytes")
    if pk.target_cc != 90 or not sos:
        return True
    calls = _worker_calls(nvcc[0], sos[0])
    print(
        f"COMPILE-ONLY worker_kernel: {'unreadable (no cuobjdump?)' if calls is None else f'{calls} CALLs'}"
        f"{' (C7509: ptxas serialises its wgmma)' if calls else ''}"
    )
    return calls == 0


def compile_only(root: Path, tokens: int, prompt: list[int], *, target_cc: int, num_sms: int,
                 glue: bool = False, spec: int | None = None) -> int:
    """No GPU. Wire the head-only subplan exactly as `smoke` does, on CPU tensors, and run PersistentKernel.compile
    up to and including nvcc: codegen of test_rank0.cu, the task graph json, the sm_90a build. Never launches.
    `glue` adds one task of each V4.1 glue kind (`_glue_probe`) to the same kernel, `spec` one MTP verify step with
    that many drafts (`_spec_probe`).

    Stubbed inside this function only, restored on return: torch.cuda.get_device_properties, the one device read
    in the runtime (persistent_kernel.py:536, and _native/utils.py get_configurations_from_gpu for the SM count),
    and persistent_kernel.subprocess.check_call, wrapped to stop after nvcc succeeds.
    """
    import tempfile
    import types

    import torch

    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.weights import map_parameters, open_checkpoint
    from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu

    print("COMPILE-ONLY: offline, not a launch")
    props = types.SimpleNamespace(major=target_cc // 10, minor=target_cc % 10, multi_processor_count=num_sms,
                                  name=f"stub sm_{target_cc} ({num_sms} SMs)", total_memory=0)
    output_dir = Path(tempfile.mkdtemp(prefix="mpk-v41-compile-only-"))
    real_props = torch.cuda.get_device_properties
    torch.cuda.get_device_properties = lambda *a, **k: props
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
        if glue:
            from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm

            print(f"COMPILE-ONLY glue tasks: {', '.join(_glue_probe(pk, pkm, torch, cfg))}")
        if spec:
            from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm

            print(f"COMPILE-ONLY spec tasks (k={spec}): "
                  f"{', '.join(_spec_probe(pk, pkm, spec, len(prompt) + tokens + spec + 1))}")
        if not _compile_through_nvcc(pk, output_dir):
            return 1
    finally:
        torch.cuda.get_device_properties = real_props
    cu = output_dir / "test_rank0.cu"
    sos = sorted(output_dir.glob("*.so"))
    if glue:
        code = cu.read_text()
        for stem in ("router_topk", "index_logits", "index_topk", "sparse_mla_split", "sparse_mla_merge",
                     "inverse_rope", "swa_kv_store", "kv_gather", "index_q_prep", "index_k_store", "kv_compress",
                     "linear_packed", "moe_packed", "argmax_slot_pack", "argmax_slot_unpack"):
            print(f"COMPILE-ONLY {cu.name}: kernel::v41_{stem}_hopper_impl at line "
                  f"{code[:code.index(f'kernel::v41_{stem}_hopper_impl')].count(chr(10)) + 1}")
    missing = []
    if spec:
        code = cu.read_text()
        for name in SPEC_KERNELS:
            if f"kernel::{name}<" in code:
                print(f"COMPILE-ONLY {cu.name}: kernel::{name} at line "
                      f"{code[:code.index(f'kernel::{name}<')].count(chr(10)) + 1}")
            else:
                missing.append(name)
    if not sos or missing:
        print("COMPILE-ONLY FAIL: " + ("no .so" if not sos else f"not emitted: {', '.join(missing)}"))
        return 1
    print("COMPILE-ONLY PASS")
    return 0


def _reserved(torch: Any, shape: tuple[int, ...], dtype: Any) -> Any:
    """An uninitialized CPU tensor backed by a MAP_NORESERVE anonymous mapping: address space only, so a placeholder
    larger than RAM + swap (a 384M-row Engram table) passes the kernel's heuristic overcommit check."""
    import mmap

    size = max(1, math.prod(shape) * torch.empty((), dtype=dtype).element_size())
    noreserve = getattr(mmap, "MAP_NORESERVE", 0x4000)  # Linux's value; the constant is Python 3.13+
    region = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | noreserve)
    return torch.frombuffer(region, dtype=dtype, count=math.prod(shape)).view(shape)


def _placeholder_weights(torch: Any, plan: Any, pmap: Any) -> dict[tuple[int, str], Any]:
    """Uninitialized plan weights at the dtypes a parameter map gives them: a `PackedWeight` of uint8 codes and
    scale grids for each packed group, else BF16 (F32 for `_FP32_WEIGHTS`) at the plan shape. Nothing is touched but
    the FP8 row-scale expansion (1/32 of the dense codes)."""
    from superinfer.mpk.builders import packed
    from superinfer.mpk.builders import weights as plan_weights
    from superinfer.mpk.builders.packed_weight import PackedWeight

    groups: dict[tuple[int, str], list[str]] = {}
    for name, where in pmap.entries.items():
        groups.setdefault(where, []).append(name)
    out: dict[tuple[int, str], Any] = {}
    for op in plan.ops:
        for key, shape in op.weights.items():
            if op.name == "engram_gather" or "weight_from" in op.attrs:
                continue  # a host-resident table (HostTable), or another op's weight
            shape = (op.repeat * shape[0], *shape[1:]) if op.repeat > 1 else tuple(shape)
            names = groups.get((op.index, key), [])
            record = next((pmap.packed[n] for n in names if n in pmap.packed), None)
            if record is None:
                dtype = torch.float32 if key in plan_weights._FP32_WEIGHTS else torch.bfloat16
                out[(op.index, key)] = torch.empty(shape, dtype=dtype)
                continue
            k, rows = shape[-1], shape[-2]
            lead = shape[:-2]
            fp8 = record.fmt == packed.FP8
            codes = torch.empty((*lead, rows, k if fp8 else k // 2), dtype=torch.uint8)
            scale = torch.empty((*lead, -(-rows // packed.BLOCK) if fp8 else rows, k // packed.BLOCK),
                                dtype=torch.uint8)
            out[(op.index, key)] = PackedWeight(record.fmt, codes, scale, shape)
    return out


def register_only(source: Path, tokens: int, prompt: list[int], *, target_cc: int, num_sms: int,
                  packed_release: bool = False, world: int = 1, rank: int = 0,
                  compile_to: Path | None = None, engram_host: bool = False, drop_engram: bool = False,
                  dspark_heads_rows: int | None = None, dspark_step_k: int | None = None,
                  dspark_draft_k: int | None = None, dspark_committed: int = 1, dspark_window: bool = False, dspark_features: bool = False, engram_windows: bool = False, engram_tokenizer: Path | None = None, rows: int = 1) -> int:
    """No GPU. Register every op of the full plan on one offline native PersistentKernel, as `wire_plan` does,
    and stop before compile. `source` is a checkpoint directory (its tensors loaded and fused, as on the device) or
    a bare config.json: then every plan weight is an uninitialized CPU tensor of the plan's shape and dtype
    (torch.empty: address space reserved, no page ever touched), since registration records only dims, strides,
    dtype and the address (the released plan's 1.1 TB fits in no host's memory, but in its address space). RoPE
    tables, KV caches and the meta tensors are real, written CPU tensors either way. With `packed_release` and a
    config.json, the plan is mapped against the release checkpoint's header table (`weights.release_index`) and every
    FP8 / FP4 weight is a packed placeholder, so the packed operand tasks register as on the real checkpoint (a G3
    fixture config.json maps against the fixture's headers, `fixture.fixture_index`).
    `world` > 1 (a config.json only): rank `rank` of the (world, world, world) cut (`builders.tp_shard`) -- its plan,
    its slices of the weights, world_size and mpi_rank from the shard, and its allreduce ops registered as NVLS tile
    allreduces, counted. Stubs torch.cuda.get_device_properties only. `compile_to` then compiles the registered plan
    through nvcc into that directory (`_compile_through_nvcc`): the whole plan's megakernel built for sm_`target_cc`,
    never launched.
    `engram_host` (a config.json, world 1): the host-resident Engram module plan (`build_engram_host_plan`) instead
    of the decoder, each layer's table an uninitialized CPU placeholder standing in for the pinned host mapping.
    `engram_windows` (with `engram_host`): the module's windows from engram_ngram over the runtime's token buffer
    (TaskType 190), as the decoder makes them, instead of host-fed; a compressed config's lut is an int32
    placeholder (registration records its shape and address only), or with `engram_tokenizer` (a tokenizer.json)
    the real one, `engram_host.token_table`. The decoder's own engram_ngram gets the same placeholder.
    `drop_engram`: the decoder without its Engram lookups (`drop_engram_layers=True`), the scope the benches run
    under W4A8_DROP_ENGRAM=1 (single_card.release_cut); the plan records the dropped layers.
    `dspark_heads_rows` (a config.json, world 1): the DSpark heads module plan (`build_dspark_heads_plan`) for that
    many draft rows (its first shift over `dspark_committed` rows) instead of the decoder; `dspark_step_k` the DSpark step module plan (`build_dspark_step_plan`)
    for k drafts; `dspark_draft_k` the DSpark draft block pass (`build_dspark_draft_plan`) over k rows, at any world,
    its weights the release's mtp.* tensors."""
    from superinfer.mpk.builders import weights as plan_weights
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.engram import build_engram_host_plan

    shape_only = source.is_file()
    cfg = json.loads(source.read_text()) if shape_only else plan_weights.open_checkpoint(source).config
    if diag := diagnostic.describe(cfg):
        print(f"REGISTER-ONLY DIAG {diag}")
    cfg = diagnostic.config(cfg)
    if engram_host and drop_engram:
        print("REGISTER-ONLY refused: --engram-host and --drop-engram are exclusive")
        return 1
    dspark = [x for x in (dspark_heads_rows, dspark_step_k, dspark_draft_k) if x is not None]
    if dspark and (len(dspark) > 1 or not shape_only or (world != 1 and dspark_draft_k is None) or engram_host
                   or drop_engram):
        print("REGISTER-ONLY refused: --dspark-heads / --dspark-step / --dspark-draft (one of them) register from a "
              "config.json, without the Engram flags, the first two at world 1")
        return 1
    if engram_windows and not engram_host:
        print("REGISTER-ONLY refused: --engram-windows needs --engram-host")
        return 1
    if engram_tokenizer is not None and not engram_windows:
        print("REGISTER-ONLY refused: --engram-tokenizer needs --engram-windows")
        return 1
    if engram_host and (not shape_only or world != 1):
        print("REGISTER-ONLY refused: --engram-host registers from a config.json, world 1 (every rank runs the same "
              "module over the one host copy)")
        return 1
    plan = (build_engram_host_plan(cfg) if engram_host
            else dspark_heads.build_dspark_heads_plan(cfg, rows=dspark_heads_rows, committed=dspark_committed,
                                                      window=(len(prompt), tokens) if dspark_window else None)
            if dspark_heads_rows is not None
            else dspark_step.build_dspark_step_plan(cfg, k=dspark_step_k) if dspark_step_k is not None
            else dspark_draft.build_dspark_draft_plan(cfg, k=dspark_draft_k, seq_len=len(prompt), max_new=tokens)
            if dspark_draft_k is not None
            else build_v41_graph(cfg, seq_len=len(prompt), max_new=tokens, argmax_tasks=1,
                                 drop_engram_layers=drop_engram, rows=rows, **diagnostic.plan_options()))
    if dspark_features:
        plan = dspark_heads.mark_features(plan, cfg)
    if engram_windows:
        from superinfer.mpk.builders.engram import build_ngram_op

        plan = replace(plan, ops=[replace(op, index=i) for i, op in enumerate([build_ngram_op(cfg), *plan.ops])])
        print(f"REGISTER-ONLY Engram windows: engram_ngram over the token buffer, order {plan.ops[0].attrs['order']}")
    if plan.dropped_engram_layers:
        print(f"REGISTER-ONLY Engram dropped: layers {list(plan.dropped_engram_layers)} (W4A8_DROP_ENGRAM scope)")
    try:
        require_engram_support(plan)
    except WiringError as exc:
        print(f"REGISTER-ONLY refused: {exc}")
        return 1

    import types

    import torch

    from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu

    print("REGISTER-ONLY: offline, no compile, no launch")
    props = types.SimpleNamespace(major=target_cc // 10, minor=target_cc % 10, multi_processor_count=num_sms,
                                  name=f"stub sm_{target_cc} ({num_sms} SMs)", total_memory=0)
    real_props = torch.cuda.get_device_properties
    torch.cuda.get_device_properties = lambda *a, **k: props
    try:
        configuration = get_configurations_from_gpu(0)
        whole, shard = plan, None
        if world > 1:
            from superinfer.mpk.builders.tp_shard import rank_parameters, tp_shard

            if not shape_only:
                raise WiringError("MPK wiring: --world > 1 registers from a config.json (shapes only)")
            shard = tp_shard(plan, rank, world,
                             config=dspark_draft.draft_config(cfg) if dspark_draft_k is not None else cfg)
            plan = shard.plan
            print(f"REGISTER-ONLY rank {rank} of {world}: {len(plan.ops)} rank ops ({len(whole.ops)} plan ops + "
                  f"{len(shard.allreduces)} allreduce + 2 argmax slot ops), experts {shard.experts}, "
                  f"vocab {shard.vocab}")
        steps = resolve(plan)
        if shape_only and packed_release:
            from superinfer.mpk.builders import fixture

            # a fixture config (G3) maps against the fixture's headers, the release config against the release's
            index = fixture.fixture_index(cfg) if "fixture" in cfg else plan_weights.release_index(cfg)
            if dspark_draft_k is not None:
                index = dspark_draft.offset_index(index)
            pmap = plan_weights.map_parameters(index, whole)
            if shard is not None:
                pmap = rank_parameters(pmap, whole, shard)
            weights = _placeholder_weights(torch, plan, pmap)
            print(f"REGISTER-ONLY release dtypes: {len(pmap.packed)} packed checkpoint tensors, "
                  f"{sum(1 for v in weights.values() if hasattr(v, 'row_scales'))} packed plan weights")
        elif shape_only:
            weights = {}
            for op in plan.ops:
                for key, shape in op.weights.items():
                    if op.name == "engram_gather" or "weight_from" in op.attrs:
                        continue  # a host-resident table (HostTable), or another op's weight
                    shape = (op.repeat * shape[0], *shape[1:]) if op.repeat > 1 else tuple(shape)
                    dtype = torch.float32 if key in plan_weights._FP32_WEIGHTS else torch.bfloat16
                    weights[(op.index, key)] = torch.empty(shape, dtype=dtype)
        else:
            from superinfer.engine._safetensors import load_checkpoint

            pmap = plan_weights.map_parameters(plan_weights.open_checkpoint(source), plan)
            tensors: dict[str, Any] = {}
            dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}

            def keep(name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> None:
                if name in pmap.entries:
                    tensors[name] = torch.frombuffer(bytearray(data), dtype=dtypes[dtype]).reshape(shape)

            load_checkpoint(source, keep)
            weights = fuse_weights(plan, pmap, tensors)
        host_tables = None
        if engram_host or any(op.name == "engram_gather" for op in plan.ops):  # the decoder's spliced Engram too
            from superinfer.mpk.adapters.mirage.engram_host import HostTable

            host_tables = {}
            for op in plan.ops:
                if op.name == "engram_gather":
                    weights.pop((op.index, "engram.embed.weight"), None)  # never a device weight
                    rows, dim = op.weights["engram.embed.weight"]
                    packed_table = plan.weights == "w4a8"
                    host_tables[op.layer] = HostTable(
                        op.layer, _reserved(torch, (rows, dim), torch.uint8 if packed_table else torch.bfloat16),
                        _reserved(torch, (rows, dim // 32), torch.uint8) if packed_table else None,
                        Path("<placeholder>"))
            print(f"REGISTER-ONLY Engram host tables (placeholders): "
                  + ", ".join(f"layer {k} {tuple(t.codes.shape)}" for k, t in host_tables.items()))
        print(f"REGISTER-ONLY plan: {len(plan.ops)} ops resolve, {'uninitialized' if shape_only else 'loaded'} "
              f"weights, workers/schedulers {configuration}")
        epilogues = norm_epilogues(plan)
        kept = [op.attrs["dspark_output"] for op in plan.ops
                if op.name == "hc_pre_apply" and "dspark_output" in op.attrs and op.index not in epilogues]
        print(f"REGISTER-ONLY hc norm epilogues (patch 0021): {len(epilogues)} fused"
              + (f"; unfused, their x read by the DSpark heads: {', '.join(kept)}" if kept else ""))
        done = 0

        def counted(register: Callable[..., None]) -> Callable[..., None]:
            def run(wiring: _Wiring, op: Any) -> None:
                nonlocal done
                register(wiring, op)
                done += 1
            return run

        try:
            lut = None
            if engram_tokenizer is not None:
                import hashlib

                from superinfer.mpk.adapters.mirage.engram_host import token_table

                table = token_table(engram_tokenizer)
                lut = {"engram_token_table": torch.from_numpy(table)}
                print(f"REGISTER-ONLY Engram lut: {engram_tokenizer.name}, {len(table):,} entries, compressed to "
                      f"{int(table.max()) + 1:,} ids, sha256 {hashlib.sha256(table.astype('<i4').tobytes()).hexdigest()}")
            elif engram_windows or any(op.name == "engram_ngram" for op in plan.ops):
                # registration records the lut's shape and address only: an int32 placeholder, as for the tables
                lut = {"engram_token_table": torch.zeros(plan.derived["vocab_size"][0], dtype=torch.int32)}
            pk, _ = _register(plan, [(op, kernel, counted(fn)) for op, kernel, fn in steps], weights,
                              length=len(prompt) + tokens, device="cpu", configuration=configuration, shard=shard,
                              host_tables=host_tables, extra_meta=lut)
            if shard is not None:
                kind = "local copies (W4A8_DIAG_LOCAL_ALLREDUCE)" if diagnostic.local_allreduce() else \
                    "nvshmem_tile_allreduce tasks"
                print(f"REGISTER-ONLY world_size {pk.world_size} mpi_rank {pk.mpi_rank}: "
                      f"{pk.registered_allreduces} {kind} registered")
                if not diagnostic.local_allreduce():
                    print(f"REGISTER-ONLY NVSHMEM teams {pk.allocate_nvshmem_teams} >= max task_offset+1 "
                          f"{pk.registered_allreduce_tiles}")
                    print(f"REGISTER-ONLY allreduce strategy {pk.allreduce_strategy}: {pk.registered_allreduces} "
                          f"allreduces, {pk.registered_allreduce_tasks} tasks")
        except WiringError as exc:
            print(f"REGISTER-ONLY refused after {done} of {len(plan.ops)} ops: {exc}")
            return 1
        if rows > 1:
            print(f"REGISTER-ONLY rows {rows}: max_num_batched_tokens {pk.max_num_batched_tokens}, input/output tokens "
                  f"{tuple(pk.meta_tensors['input_tokens'].shape)}/{tuple(pk.meta_tensors['output_tokens'].shape)}")
        print(f"REGISTER-ONLY context: seq_len {plan.seq_len} + max_new {plan.max_new}")
        if pk.registered_prefetch_tasks:
            print(f"REGISTER-ONLY next-layer prefetch (MPK_NEXT_PREFETCH=1): {pk.registered_prefetch_tasks} tasks")
        print(f"REGISTER-ONLY PASS: {done} of {len(plan.ops)} ops registered")
        if compile_to is None:
            pk.__finalized__ = True
            return 0
        Path(compile_to).mkdir(parents=True, exist_ok=True)
        built = _compile_through_nvcc(pk, Path(compile_to))
    finally:
        torch.cuda.get_device_properties = real_props
    built = built and any(Path(compile_to).glob("*.so"))
    print(f"COMPILE-ONLY {'PASS' if built else 'FAIL'}: the {len(plan.ops)}-op plan, sm_{target_cc}")
    return 0 if built else 1


def step_graph_register(
    source: Path,
    k: int,
    tokens: int,
    prompt: list[int],
    *,
    target_cc: int = 90,
    num_sms: int = 132,
    compile_to: Path | None = None,
    drop_engram: bool = False,
    packed_release: bool = False,
    world: int = 1,
    rank: int = 0,
    capture_target_top2: bool = False,
    capture_accept_window: bool = False,
) -> int:
    """`--register-only CONFIG --packed --dspark-graph K`: the DSpark step graph (builders/dspark_graph.py) registered
    into one offline kernel of K + 1 batched tokens under MPK_SPEC_DECODE (Eagle3Config), from a config.json
    against the release headers (packed placeholders, as register_only), the draft part's weights the release's
    mtp.* tensors (dspark_draft.offset_index). Each part resolves on its own plan; the parts share one namespace.
    `world` > 1: rank `rank` of the (world, world, world) cut. The target, the draft and the back part are cut
    (tp_shard: the draft at its own experts, the back's Markov chain vocab-parallel over the draft's logits slice),
    the front is replicated (its inputs are whole after the target's allreduces), each part's weights its slices.
    `compile_to` then compiles the kernel through nvcc (`_compile_through_nvcc`), never launched."""
    import types

    import torch

    from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu
    from superinfer.mpk.builders import weights as plan_weights

    if not (source.is_file() and packed_release):
        print("REGISTER-ONLY refused: --dspark-graph registers from a config.json with --packed (release headers)")
        return 1
    cfg = json.loads(source.read_text())
    graph = dspark_graph.build_dspark_graph(
        cfg, k=k, seq_len=len(prompt), max_new=tokens, drop_engram_layers=drop_engram, prefill_rows=dspark_graph.prefill_rows()
    )
    shards: dict[str, Any] = {}
    if world > 1:
        from superinfer.mpk.builders.tp_shard import tp_shard

        for name, plan in graph.parts:
            if name != "front":
                shards[name] = tp_shard(plan, rank, world, config=dspark_draft.draft_config(cfg) if name == "draft" else cfg)
        print(
            f"REGISTER-ONLY rank {rank} of {world}: "
            + ", ".join(
                f"{name} experts {shard.experts} vocab {shard.vocab} {len(shard.allreduces)} allreduces" for name, shard in shards.items()
            )
            + ", front replicated"
        )
    print(
        f"REGISTER-ONLY: offline, no compile, no launch; DSpark step graph k={k}: "
        + ", ".join(f"{name} {len(plan.ops)} ops" for name, plan in graph.parts)
    )
    props = types.SimpleNamespace(
        major=target_cc // 10,
        minor=target_cc % 10,
        multi_processor_count=num_sms,
        name=f"stub sm_{target_cc} ({num_sms} SMs)",
        total_memory=0,
    )
    real_props = torch.cuda.get_device_properties
    torch.cuda.get_device_properties = lambda *a, **kw: props
    done = 0

    def counted(register: Callable[..., None]) -> Callable[..., None]:
        def run(wiring: _Wiring, op: Any) -> None:
            nonlocal done
            register(wiring, op)
            done += 1

        return run

    try:
        configuration = get_configurations_from_gpu(0)
        index = plan_weights.release_index(cfg)
        parts = []
        for name, whole in graph.parts:
            part_index = dspark_draft.offset_index(index) if name == "draft" else index
            pmap = plan_weights.map_parameters(part_index, whole)
            shard = shards.get(name)
            plan = whole if shard is None else shard.plan
            if shard is not None:
                from superinfer.mpk.builders.tp_shard import rank_parameters

                pmap = rank_parameters(pmap, whole, shard)
            weights = _placeholder_weights(torch, plan, pmap)
            parts.append((plan, [(op, kernel, counted(fn)) for op, kernel, fn in resolve(plan)], weights, shard))
        total = sum(len(plan.ops) for plan, *_ in parts)
        try:
            pk, meta = _register(
                *parts[0][:3],
                length=len(prompt) + tokens,
                device="cpu",
                configuration=configuration,
                shard=parts[0][3],
                more=tuple(parts[1:]),
                spec_k=k,
                extra_meta={"capture_target_top2": True} if capture_target_top2 else None,
            )
        except WiringError as exc:
            print(f"REGISTER-ONLY refused after {done} of {total} ops: {exc}")
            return 1
        print(
            f"REGISTER-ONLY step graph: max_num_batched_tokens {pk.max_num_batched_tokens}, spec decode "
            f"{pk.spec_decode_config.method} k={pk.spec_decode_config.spec_length}"
        )
        if shards:
            print(
                f"REGISTER-ONLY world_size {pk.world_size} mpi_rank {pk.mpi_rank}: {pk.registered_allreduces} "
                f"allreduces, {pk.registered_allreduce_tasks} tasks ({pk.allreduce_strategy}), NVSHMEM teams "
                f"{pk.allocate_nvshmem_teams} >= {pk.registered_allreduce_tiles}"
            )
        # every other cross-part name binds to its producer: a heads input left on its zeroed buffer reads nothing
        host = STEP_GRAPH_HOST_INPUTS
        print(f"REGISTER-ONLY step graph host-fed inputs: {', '.join(sorted(pk.module_inputs_fed))}")
        if pk.module_inputs_fed - host:
            print(f"REGISTER-ONLY refused: no producer bound for {', '.join(sorted(pk.module_inputs_fed - host))}")
            return 1
        print(f"REGISTER-ONLY PASS: {done} of {total} ops registered")
        if compile_to is None:
            pk.__finalized__ = True
            return 0
        if os.environ.get("MPK_PREFILL_SKIP") == "1":  # as wire_step_graph
            pk.prefill_skip = prefill_skip
        Path(compile_to).mkdir(parents=True, exist_ok=True)
        capture = {}
        if capture_target_top2:
            size = (len(prompt) + tokens, meta["target_vocab"])
            capture["target_logits_trace"] = torch.empty(size, dtype=torch.bfloat16)
        if capture_accept_window:
            if not capture_target_top2 or k != 5:
                raise WiringError("acceptance-window capture requires diagnostic target-top2 with k5")
            capture["accept_window"] = torch.empty(256, dtype=torch.int32)
        built = _compile_through_nvcc(pk, Path(compile_to), **capture) and any(Path(compile_to).glob("*.so"))
    finally:
        torch.cuda.get_device_properties = real_props
    print(f"COMPILE-ONLY {'PASS' if built else 'FAIL'}: the {total}-op step graph, sm_{target_cc}")
    return 0 if built else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m superinfer.mpk.adapters.mirage.wire", description=__doc__.splitlines()[0])
    p.add_argument("--smoke", type=Path, metavar="DIR", help="GPU-ONLY: first smoke on a synthetic checkpoint")
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--prompt", default="0", help="comma-separated prompt ids")
    p.add_argument("--coverage", type=Path, metavar="CONFIG", help="CPU: wired/total ops of a config.json plan")
    p.add_argument("--compile-only", type=Path, metavar="DIR",
                   help="no GPU: wire the head-only smoke subplan and stop after nvcc; never launches")
    p.add_argument("--glue", action="store_true", help="with --compile-only: add one task of each V4.1 glue kind")
    p.add_argument("--spec", type=int, metavar="K",
                   help="with --compile-only: add one MTP verify step with K drafts (scatter, prepare, verify, commit)")
    p.add_argument("--register-only", type=Path, metavar="DIR|CONFIG",
                   help="no GPU: register every op of the full plan natively and stop before compile")
    p.add_argument("--packed", action="store_true",
                   help="with --register-only CONFIG: weights at the release checkpoint's dtypes, FP8/FP4 packed")
    p.add_argument("--world", type=int, default=1, help="with --register-only CONFIG: the (N, N, N) cut's N")
    p.add_argument("--rank", type=int, default=0, help="with --world: the rank to register")
    p.add_argument("--compile-to", type=Path, metavar="DIR",
                   help="with --register-only: then compile the registered plan through nvcc into DIR (no launch)")
    p.add_argument("--engram-host", action="store_true",
                   help="with --register-only CONFIG: the host-resident Engram module plan instead of the decoder")
    p.add_argument("--engram-windows", action="store_true",
                   help="with --engram-host: the windows from engram_ngram over the token buffer (TaskType 190)")
    p.add_argument("--engram-tokenizer", type=Path, metavar="TOKENIZER_JSON",
                   help="with --engram-windows: the real compression lut (engram_host.token_table), not a placeholder")
    p.add_argument("--seq-len", type=int, metavar="N",
                   help="with --register-only: an N-token prompt instead of --prompt, so the plan's KV widths and "
                        "attention splits are a decode step's at that context (the default, --prompt 0 --tokens 8, is "
                        "a 1 + 8 token context: one split per layer); CRITICAL-PATH numbers use --seq-len 4096 "
                        "--tokens 256")
    p.add_argument("--rows", type=int, default=1,
                   help="with --register-only: R tokens per pass (build_v41_graph rows=R, max_num_batched_tokens=R)")
    p.add_argument("--drop-engram", action="store_true",
                   help="with --register-only: the decoder without its Engram lookups (the W4A8_DROP_ENGRAM scope)")
    p.add_argument("--dspark-heads", type=int, metavar="ROWS",
                   help="with --register-only CONFIG: the DSpark heads module plan for ROWS draft rows")
    p.add_argument("--dspark-step", type=int, metavar="K",
                   help="with --register-only CONFIG: one DSpark speculative step's module plan for K drafts")
    p.add_argument("--dspark-committed", type=int, default=1, metavar="R",
                   help="with --dspark-heads: the first shift over R rows (the verify pass's k + 1)")
    p.add_argument("--dspark-window", action="store_true",
                   help="with --dspark-heads: the draft-window KV store after the first shift (dspark_draft)")
    p.add_argument("--dspark-features", action="store_true",
                   help="with --register-only CONFIG: the decoder with its DSpark feature producers marked "
                        "(dspark_heads.mark_features), the verify pass at --rows k + 1")
    p.add_argument("--dspark-graph", type=int, metavar="K",
                   help="with --register-only CONFIG --packed: the DSpark step graph for K drafts (builders/"
                        "dspark_graph.py), one kernel of K + 1 batched tokens under MPK_SPEC_DECODE (any --world)")
    p.add_argument("--dspark-draft", type=int, metavar="K",
                   help="with --register-only CONFIG: the DSpark draft block pass over K rows (any --world)")
    p.add_argument("--target-top2", action="store_true", help="with --dspark-graph: compile target-logit diagnostic capture")
    p.add_argument("--accept-window", action="store_true", help="with --target-top2 --dspark-graph 5: capture exact first-256 pass counts")
    p.add_argument("--target-cc", type=int, default=90)
    p.add_argument("--num-sms", type=int, default=132)
    a = p.parse_args(argv)
    if a.accept_window and (not a.target_top2 or a.dspark_graph != 5):
        p.error("--accept-window requires --target-top2 --dspark-graph 5")
    if a.target_top2 and (not a.register_only or a.dspark_graph is None):
        p.error("--target-top2 requires --register-only CONFIG --dspark-graph K")
    if a.coverage:
        from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

        plan = build_v41_graph(json.loads(a.coverage.read_text()), seq_len=2048, max_new=256)
        wired = sum(1 for op in plan.ops if REGISTRARS.get(kernel_of(op) or "") is not None)
        counts: dict[str, int] = {}
        for op in plan.ops:
            if REGISTRARS.get(kernel_of(op) or "") is None:
                counts[op.name] = counts.get(op.name, 0) + 1
        gaps: dict[str, int] = {}
        for op, _why in plan_gaps(plan):
            gaps[op.name] = gaps.get(op.name, 0) + 1
        try:
            require_engram_support(plan)
            resolve(plan)
            refused = None
        except WiringError as exc:  # the dataflow or a plan gap: the first one, as bind_runtime would raise it
            refused = str(exc)
        print(json.dumps({"ops": len(plan.ops), "wired": wired, "unwired": counts, "plan_gaps": gaps,
                          "refused": refused}))
        return 0
    if a.compile_only:
        return compile_only(a.compile_only, a.tokens, [int(t) for t in a.prompt.split(",")], target_cc=a.target_cc,
                            num_sms=a.num_sms, glue=a.glue, spec=a.spec)
    if a.register_only and a.dspark_graph is not None:
        prompt = [0] * a.seq_len if a.seq_len else [int(t) for t in a.prompt.split(",")]
        return step_graph_register(
            a.register_only,
            a.dspark_graph,
            a.tokens,
            prompt,
            target_cc=a.target_cc,
            num_sms=a.num_sms,
            compile_to=a.compile_to,
            drop_engram=a.drop_engram,
            packed_release=a.packed,
            world=a.world,
            rank=a.rank,
            capture_target_top2=a.target_top2,
            capture_accept_window=a.accept_window,
        )
    if a.register_only:
        prompt = [0] * a.seq_len if a.seq_len else [int(t) for t in a.prompt.split(",")]
        return register_only(a.register_only, a.tokens, prompt,
                             target_cc=a.target_cc, num_sms=a.num_sms, packed_release=a.packed, world=a.world,
                             rank=a.rank, compile_to=a.compile_to, engram_host=a.engram_host,
                             drop_engram=a.drop_engram, dspark_heads_rows=a.dspark_heads,
                             dspark_step_k=a.dspark_step, dspark_draft_k=a.dspark_draft,
                             dspark_committed=a.dspark_committed, dspark_window=a.dspark_window,
                             dspark_features=a.dspark_features,
                             engram_windows=a.engram_windows,
                             engram_tokenizer=a.engram_tokenizer, rows=a.rows)
    if a.smoke:
        return smoke(a.smoke, a.tokens, [int(t) for t in a.prompt.split(",")])
    p.error("one of --smoke, --compile-only, --register-only or --coverage")
    return 2


if __name__ == "__main__":
    sys.exit(main())
