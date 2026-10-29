# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental DSpark sampling, commit and drafter CUDA graph.

The target forward, scheduler and next-target metadata remain outside this graph.
The first eligible step warms kernels; the second captures and replays. A private
pool holds one shape's temporaries, outside the startup memory profile.
"""

import os
import time
from collections import Counter
from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tensor_model_parallel_rank, get_tp_group
from vllm.distributed.parallel_state import graph_capture
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
from vllm.v1.worker.workspace import use_workspace_lane

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)
SampleOutput = tuple[SamplerOutput, torch.Tensor, torch.Tensor]


class DSparkPostForwardGraph:
    @classmethod
    def create(cls, runner: "GPUModelRunner") -> "DSparkPostForwardGraph | None":
        if not envs.VLLM_DSPARK_POST_FORWARD_GRAPH:
            return None

        from vllm.platforms import current_platform
        from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder
        from vllm.v1.attention.backends.triton_attn import (
            TritonAttentionMetadataBuilder,
        )
        from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR
        from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

        config = runner.vllm_config
        parallel = config.parallel_config
        spec = runner.speculator
        capability = current_platform.get_device_capability()
        qwen = (
            capability == (8, 9)
            and config.model_config.hf_config.model_type == "qwen3"
            and runner.model.__class__.__name__ == "Qwen3ForCausalLM"
            and config.model_config.enforce_eager
            and config.model_config.quantization is None
            and runner.max_num_reqs == 1
        )
        v41 = (
            capability == (9, 0)
            and config.model_config.hf_config.model_type == "deepseek_v41"
            and runner.model.__class__.__name__ == "DeepseekV41ForCausalLM"
            and not config.model_config.enforce_eager
            and config.model_config.quantization == "deepseek_v4_fp8"
            and runner.max_num_reqs <= 16
            and config.model_config.multimodal_config is not None
            and config.model_config.multimodal_config.language_model_only
        )
        supported = (
            current_platform.is_cuda()
            and (qwen or v41)
            and runner.num_speculative_steps == 5
            and config.model_config.dtype == torch.bfloat16
            and not config.model_config.enable_sleep_mode
            # TP collectives are captured under graph_capture() (DSv4.1 only).
            and parallel.world_size == (parallel.tensor_parallel_size if v41 else 1)
            and parallel.pipeline_parallel_size == 1
            and parallel.data_parallel_size == 1
            and not parallel.enable_expert_parallel
            and runner.dcp_size == 1
            and runner.pcp_manager is None
            and not parallel.enable_eplb
            and type(spec) is DSparkSpeculator
            and type(runner.rejection_sampler) is RejectionSampler
            and runner.lora_config is None
            and runner.adaptive_verification is None
            and runner.batch_sharder is None
            and runner.fast_prefill is None
            and runner.kv_connector is NO_OP_KV_CONNECTOR
            and runner.aux_output_connector is None
            and config.watermark_config is None
            and config.offload_config.uva.cpu_offload_gb == 0
            and config.offload_config.prefetch.offload_group_size == 0
        )
        if supported:
            assert spec is not None
            builders = [
                builder
                for groups in spec.attn_groups
                for group in groups
                for builder in group.metadata_builders
            ]
            persistent = v41
            if qwen:
                # Triton draft attention exercises the persistent-metadata path.
                persistent = bool(builders) and all(
                    type(builder) is TritonAttentionMetadataBuilder
                    for builder in builders
                )
                backend_supported = (
                    spec.model.__class__.__name__ == "Qwen3DSparkForCausalLM"
                    and spec.draft_model_config.quantization is None
                    and bool(builders)
                    and (
                        (persistent and spec.supports_decode_metadata_update)
                        or all(
                            type(builder) is FlashAttentionMetadataBuilder
                            and not builder.aot_schedule
                            and not builder.fa4_hd256
                            for builder in builders
                        )
                    )
                )
            else:
                from vllm.models.deepseek_v41.nvidia.flashmla import (
                    DeepseekSparseSWAFlashMLAMetadataBuilder,
                )

                backend_supported = (
                    spec.model.__class__.__name__ == "DSparkDeepseekV4ForCausalLM"
                    and spec.draft_model_config.quantization == "deepseek_v4_fp8"
                    and spec.supports_decode_metadata_update
                    and not spec.model.model.use_sequence_parallel
                    and all(
                        layer.attn.compress_ratio == 0
                        for layer in spec.model.model.layers
                    )
                    and bool(builders)
                    and all(
                        type(builder) is DeepseekSparseSWAFlashMLAMetadataBuilder
                        for builder in builders
                    )
                )
            supported = (
                backend_supported
                and not spec.enable_adaptive_verification
                and runner.sampler is not None
                and runner.prompt_logprobs_worker is not None
                and not runner.sampler.compute_nans
                and not runner.sampler.return_sampling_mask
            )
        if not supported:
            logger.warning(
                "DSpark post-forward graph disabled: requires the supported "
                "SM89/Qwen3/FA2-or-Triton (TP1) or SM90/DSv4.1/SWA (TP only) "
                "configuration, DP/PP/CP/EP=1, "
                "and no offload, sleep, LoRA, connectors "
                "or adaptive verification."
            )
            return None
        logger.info("Enabled experimental DSpark post-forward graph")
        return cls(runner, persistent_draft_metadata=persistent)

    def __init__(
        self, runner: "GPUModelRunner", *, persistent_draft_metadata: bool
    ) -> None:
        self.runner = runner
        self.persistent_draft_metadata = persistent_draft_metadata
        self.draft_attn_metadata: dict[str, Any] | None = None
        self.inline_draft_warmed = False
        self.batch: InputBatch | None = None
        self.graph: torch.cuda.CUDAGraph | None = None
        self.replay_count = 0
        self.fallbacks: Counter[str] = Counter()
        self.last_log = time.monotonic()
        self.log_counts = get_tensor_model_parallel_rank() == 0
        self.sample_output: SampleOutput | None = None
        self.draft_tokens: torch.Tensor | None = None
        self.hidden: torch.Tensor | None = None
        self.drafter_hidden: torch.Tensor | None = None
        self.aux: list[torch.Tensor] = []
        assert runner.sampler is not None
        self.host_backed = (
            runner.sampler.sampling_states.temperature,
            runner.sampler.sampling_states.seeds,
            runner.req_states.prefill_len,
        )
        self.device_copies = [torch.empty_like(t.gpu) for t in self.host_backed]
        # Test instrumentation, set over trusted RPC or by the env var: compare
        # this many replays against the stock path on identical inputs and state.
        # The env var (server runs) leaves KV caches out of the snapshot: a run
        # overwrites this step's slots before reading them, so outputs still
        # compare, but KV writes themselves are not checked.
        self.ab_steps = int(os.environ.get("SUPERINFER_DSPARK_AB_STEPS", "0"))
        self.ab_skip_kv = self.ab_steps > 0
        self.ab_names: list[str] = []
        self.ab_excluded: list[tuple[str, int]] = []
        self.ab_flags: list[torch.Tensor] = []
        # Alternating (stock repeat, graph replay) timings per A/B step.
        self.ab_timing: list[tuple[torch.cuda.Event, torch.cuda.Event, float]] = []

    def _state(self) -> dict[str, torch.Tensor]:
        """Byte views of every CUDA storage the post-forward region can write.

        Covers request, sampler and speculator state, metadata builders, KV
        caches, and non-parameter module tensors up to 256 MiB; larger module
        tensors are listed in ``ab_excluded`` and assumed read-only.
        """
        runner = self.runner
        spec = runner.speculator
        assert spec is not None and runner.sampler is not None
        roots: dict[str, object] = {
            "req_states": runner.req_states,
            "sampling_states": runner.sampler.sampling_states,
            "penalties_state": runner.sampler.penalties_state,
            "rejection_sampler": runner.rejection_sampler,
            "speculator": spec,
            "draft_input_buffers": spec.input_buffers,
            "draft_block_tables": spec.block_tables,
        }
        for i, groups in enumerate(spec.attn_groups):
            for j, group in enumerate(groups):
                for k, builder in enumerate(group.metadata_builders):
                    roots[f"builder{i}.{j}.{k}"] = builder
        params: set[int] = set()
        for model in (runner.model, spec.model):
            params.update(
                p.untyped_storage().data_ptr() for p in model.parameters() if p.is_cuda
            )
            for name, module in model.named_modules():
                roots[f"{type(model).__name__}.{name}"] = module
        found: dict[int, tuple[str, torch.UntypedStorage]] = {}
        excluded: dict[int, tuple[str, int]] = {}

        def add(name: str, value: object, limit: bool) -> None:
            if not isinstance(value, torch.Tensor) or not value.is_cuda:
                return
            storage = value.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in params or ptr in found or ptr in excluded:
                return
            if limit and storage.nbytes() > 256 * 1024**2:
                excluded[ptr] = (name, storage.nbytes())
            else:
                found[ptr] = (name, storage)

        # KV caches first: module attributes alias them and would be size-limited.
        for i, kv_cache in enumerate(runner.kv_caches):
            if self.ab_skip_kv:
                storage = kv_cache.untyped_storage()
                excluded[storage.data_ptr()] = (f"kv_cache{i}", storage.nbytes())
            else:
                add(f"kv_cache{i}", kv_cache, False)
        for root_name, root in roots.items():
            limit = isinstance(root, torch.nn.Module)
            values = dict(vars(root))
            if isinstance(root, torch.nn.Module):
                values.update(root._buffers)
            for attr, value in values.items():
                items = value if isinstance(value, (list, tuple)) else (value,)
                for item in items:
                    add(f"{root_name}.{attr}", item, limit)
                    add(f"{root_name}.{attr}.gpu", getattr(item, "gpu", None), limit)
        self.ab_excluded = sorted(excluded.values())
        empty = torch.empty(0, dtype=torch.uint8, device=runner.device)
        return {name: empty.clone().set_(s) for name, s in found.values()}

    def _stock_reference(
        self,
        batch: InputBatch,
        hidden: torch.Tensor,
        drafter_hidden: torch.Tensor,
        aux: list[torch.Tensor],
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        """Run the stock path twice from one snapshot, then restore it."""
        runner = self.runner
        spec = runner.speculator
        assert spec is not None and runner.sampler is not None
        state = self._state()
        names = sorted(state)
        if self.ab_names and names != self.ab_names:
            raise RuntimeError("DSpark A/B state set changed between steps")
        self.ab_names = names
        before = [state[name].clone() for name in names]
        sampling = runner.sampler.sampling_states

        def stock() -> list[torch.Tensor]:
            output, sampled, rejected = runner.sample(hidden, batch, None)
            runner.postprocess_sampled(
                batch.idx_mapping,
                output.sampled_token_ids,
                sampled,
                rejected,
                batch.query_start_loc,
            )
            with use_workspace_lane(runner._draft_workspace_lane):
                drafts = spec.propose(
                    batch,
                    attn_metadata,
                    slot_mappings,
                    drafter_hidden,
                    aux,
                    sampled,
                    rejected,
                    runner.req_states.last_sampled_tokens,
                    runner.req_states.next_prefill_tokens,
                    sampling.temperature.gpu,
                    sampling.seeds.gpu,
                    num_speculative_tokens=runner.num_speculative_steps,
                )
            return [
                t.clone() for t in (output.sampled_token_ids, sampled, rejected, drafts)
            ]

        outputs = stock()
        after = [state[name].clone() for name in names]
        for name, saved in zip(names, before, strict=True):
            state[name].copy_(saved)
        # The repeat, like the replay, starts right after a restore: time it.
        timing = self._timer()
        repeat = stock()
        self.ab_timing.append(timing())
        noise = self._mismatch(outputs, repeat, after, [state[n] for n in names])
        for name, saved in zip(names, before, strict=True):
            state[name].copy_(saved)
        return outputs, after, noise

    @staticmethod
    def _mismatch(
        outputs: list[torch.Tensor],
        other_outputs: list[torch.Tensor],
        state: list[torch.Tensor],
        other_state: list[torch.Tensor],
    ) -> torch.Tensor:
        """Device flags: [outputs differ, *each state storage differs].

        Outputs are [sampled ids, num sampled, num rejected, drafts]; sampled-id
        columns past num sampled are never written, so they are not compared.
        """
        ids, num_sampled, *rest = outputs
        other_ids, other_num_sampled, *other_rest = other_outputs
        cols = torch.arange(ids.shape[-1], device=ids.device)
        valid = cols < torch.minimum(num_sampled, other_num_sampled).unsqueeze(-1)
        differ = [
            ((ids != other_ids) & valid).any(),
            (num_sampled != other_num_sampled).any(),
        ]
        differ += [(a != b).any() for a, b in zip(rest, other_rest, strict=True)]
        flags = [torch.stack(differ).any()]
        flags += [(a != b).any() for a, b in zip(state, other_state, strict=True)]
        return torch.stack(flags)

    def _record_ab(
        self,
        outputs: list[torch.Tensor],
        state: list[torch.Tensor],
        noise: torch.Tensor,
    ) -> None:
        assert self.sample_output is not None and self.draft_tokens is not None
        output, sampled, rejected = self.sample_output
        current = self._state()
        graph = self._mismatch(
            outputs,
            [output.sampled_token_ids, sampled, rejected, self.draft_tokens],
            state,
            [current[name] for name in self.ab_names],
        )
        self.ab_flags.append(torch.stack([noise, graph]))

    def _fallback(self, reason: str) -> None:
        self.fallbacks[reason] += 1
        self._log_counts()

    def _log_counts(self) -> None:
        now = time.monotonic()
        if self.log_counts and now - self.last_log >= 60:
            self.last_log = now
            logger.info(
                "DSpark post-forward graph: %d replays, stock steps by reason %s",
                self.replay_count,
                dict(self.fallbacks),
            )

    def _ab_fits(self) -> bool:
        """Whether every TP rank has room for the two snapshot copies."""
        if self.ab_names:
            return True
        need = 2 * sum(t.numel() for t in self._state().values()) + 2 * 1024**3
        fits = torch.tensor([int(need < torch.accelerator.get_memory_info()[0])])
        group = get_tp_group()
        if group.world_size > 1:
            torch.distributed.all_reduce(
                fits, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
            )
        if not fits.item():
            logger.warning("DSpark A/B disabled: snapshot needs %d bytes", need)
            self.ab_steps = 0
        return bool(fits.item())

    def _log_ab(self) -> None:
        """Log the A/B outcome once (server runs); synchronizes."""
        with gpu_sync_allowed():
            report = self.ab_report()
        failed = [
            i
            for i, step in enumerate(report["steps"])
            if not set(step["graph"]) <= set(step["noise"])
        ]
        noise = sorted({n for step in report["steps"] for n in step["noise"]})
        gpu = [t["graph_gpu_ms"] for t in report["timing"]]
        stock = [t["stock_gpu_ms"] for t in report["timing"]]
        (logger.error if failed else logger.info)(
            "DSpark A/B %s: %d steps, %d storages (%d bytes), noise %s, "
            "failed steps %s, GPU ms stock %.3f graph %.3f, excluded %d",
            "FAIL" if failed else "PASS",
            len(report["steps"]),
            report["num_storages"],
            report["state_bytes"],
            noise,
            [(i, report["steps"][i]["graph"]) for i in failed],
            float(np.median(stock)),
            float(np.median(gpu)),
            len(report["excluded"]),
        )

    @staticmethod
    def _timer():
        """Start CUDA events and a host clock; the returned call stops both."""
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        host = time.perf_counter()
        start.record()

        def stop() -> tuple[torch.cuda.Event, torch.cuda.Event, float]:
            end.record()
            return start, end, time.perf_counter() - host

        return stop

    def ab_report(self) -> dict[str, Any]:
        """Host summary of recorded comparisons; synchronizes, call after use."""
        names = ["outputs", *self.ab_names]
        steps = []
        for flags in self.ab_flags:
            noise, graph = flags.tolist()
            steps.append(
                {
                    "noise": [n for n, f in zip(names, noise, strict=True) if f],
                    "graph": [n for n, f in zip(names, graph, strict=True) if f],
                }
            )
        torch.accelerator.synchronize()
        timing = [
            {
                "stock_gpu_ms": s0.elapsed_time(s1),
                "stock_host_ms": sh * 1e3,
                "graph_gpu_ms": g0.elapsed_time(g1),
                "graph_host_ms": gh * 1e3,
            }
            for (s0, s1, sh), (g0, g1, gh) in zip(
                self.ab_timing[0::2], self.ab_timing[1::2], strict=True
            )
        ]
        return {
            "steps": steps,
            "timing": timing,
            "num_storages": len(self.ab_names),
            "state_bytes": sum(t.numel() for t in self._state().values()),
            "excluded": self.ab_excluded,
        }

    def run(
        self,
        batch: InputBatch,
        hidden: torch.Tensor,
        drafter_hidden: torch.Tensor,
        aux: list[torch.Tensor] | None,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        grammar: "GrammarOutput | None",
        num_spec_tokens: int,
    ) -> tuple[SampleOutput, torch.Tensor] | None:
        runner = self.runner
        spec = runner.speculator
        assert spec is not None and runner.sampler is not None
        assert runner.prompt_logprobs_worker is not None
        states = runner.sampler.sampling_states
        indices = batch.idx_mapping_np
        k = runner.num_speculative_steps
        checks = (
            ("prefill", batch.has_prefill),
            ("num_reqs", batch.num_reqs != 1),
            (
                "structured_output",
                batch.has_structured_output_reqs or grammar is not None,
            ),
            ("num_tokens", batch.num_tokens != k + 1),
            (
                "padding",
                not self.persistent_draft_metadata
                and batch.num_tokens_after_padding != batch.num_tokens,
            ),
            ("num_drafts", batch.num_draft_tokens != k or num_spec_tokens != k),
            ("no_aux", not aux),
            (
                "logits_processing",
                np.any(runner.sampler.needs_logits_processing[indices]),
            ),
            (
                "logprobs",
                states.max_num_logprobs(indices) != NO_LOGPROBS
                or np.any(runner.prompt_logprobs_worker.uses_prompt_logprobs[indices])
                or runner.prompt_logprobs_worker.token_id_scores,
            ),
        )
        reason = next((name for name, failed in checks if failed), None)
        if reason is not None:
            self._fallback(reason)
            return None
        assert aux is not None

        warmup = self.batch is None
        if warmup:
            copies = {
                field.name: value.clone()
                for field in fields(batch)
                if isinstance(value := getattr(batch, field.name), torch.Tensor)
                and value.is_cuda
            }
            copies["seq_lens_cpu_upper_bound"] = torch.full_like(
                batch.seq_lens_cpu_upper_bound, runner.max_model_len
            )
            self.batch = replace(batch, **copies)
            self.hidden = torch.empty_like(hidden)
            self.drafter_hidden = torch.empty_like(drafter_hidden)
            self.aux = [torch.empty_like(t) for t in aux]
        assert self.batch is not None and self.hidden is not None
        assert self.drafter_hidden is not None
        if (
            hidden.shape != self.hidden.shape
            or drafter_hidden.shape != self.drafter_hidden.shape
            or batch.num_tokens_after_padding != self.batch.num_tokens_after_padding
            or len(aux) != len(self.aux)
        ):
            self._fallback("shape")
            return None
        if any(a.shape != b.shape for a, b in zip(self.aux, aux, strict=True)):
            self._fallback("shape")
            return None
        self.batch.idx_mapping_np = batch.idx_mapping_np.copy()
        for field in fields(batch):
            value = getattr(batch, field.name)
            if isinstance(value, torch.Tensor) and value.is_cuda:
                target = getattr(self.batch, field.name)
                if target.shape != value.shape:
                    self._fallback("shape")
                    return None
        # UVA read-only inputs rotate between host buffers each step.
        views = [t.gpu for t in self.host_backed]
        dsts = [self.hidden, self.drafter_hidden, *self.aux, *self.device_copies]
        srcs = [hidden, drafter_hidden, *aux, *views]
        for field in fields(batch):
            value = getattr(batch, field.name)
            if isinstance(value, torch.Tensor) and value.is_cuda:
                dsts.append(getattr(self.batch, field.name))
                srcs.append(value)
        # Separate copies left ~130 us of GPU gaps per step on TP4 H200. The
        # foreach fast path needs one dtype, so contiguous same-dtype pairs copy
        # as bytes; a converting pair keeps its own copy_.
        groups: dict[torch.dtype, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for dst, src in zip(dsts, srcs, strict=True):
            if dst.dtype != src.dtype:
                dst.copy_(src)
                continue
            if dst.dim() > 0 and dst.is_contiguous() and src.is_contiguous():
                dst, src = dst.view(torch.uint8), src.view(torch.uint8)
            group = groups.setdefault(dst.dtype, ([], []))
            group[0].append(dst)
            group[1].append(src)
        for group_dsts, group_srcs in groups.values():
            torch._foreach_copy_(group_dsts, group_srcs)

        if (
            self.persistent_draft_metadata
            and not warmup
            and self.draft_attn_metadata is None
        ):
            # Build only after a stock proposal populated valid draft inputs.
            spec.draft_max_seq_len = runner.max_model_len
            self.draft_attn_metadata = spec._build_uniform_attn_metadata(
                batch_desc=BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.NONE,
                    num_tokens=spec.num_query_per_req,
                    num_reqs=1,
                ),
                num_reqs=1,
                num_query_per_req=spec.num_query_per_req,
                seq_lens_cpu_upper_bound=self.batch.seq_lens_cpu_upper_bound,
                step=spec.num_query_per_req,
                causal=spec._group_causal,
            )
            assert self.draft_attn_metadata
            from vllm.v1.attention.backends.mla.sparse_swa import (
                DeepseekSparseSWAMetadata,
            )

            assert all(
                metadata.num_decodes == 1
                and metadata.num_prefills == 0
                and metadata.num_decode_tokens == spec.num_query_per_req
                for metadata in self.draft_attn_metadata.values()
                if isinstance(metadata, DeepseekSparseSWAMetadata)
            )

        for tensor, copy in zip(self.host_backed, self.device_copies, strict=True):
            tensor.gpu = copy

        def region() -> tuple[SampleOutput, torch.Tensor]:
            static = self.batch
            assert static is not None and self.hidden is not None
            assert self.drafter_hidden is not None
            result = runner.sample(self.hidden, static, None)
            output, sampled, rejected = result
            runner.postprocess_sampled(
                static.idx_mapping,
                output.sampled_token_ids,
                sampled,
                rejected,
                static.query_start_loc,
            )
            with use_workspace_lane(runner._draft_workspace_lane):
                drafts = spec.propose(
                    static,
                    attn_metadata,
                    slot_mappings,
                    self.drafter_hidden,
                    self.aux,
                    sampled,
                    rejected,
                    runner.req_states.last_sampled_tokens,
                    runner.req_states.next_prefill_tokens,
                    self.device_copies[0],
                    self.device_copies[1],
                    num_speculative_tokens=runner.num_speculative_steps,
                    post_forward_attn_metadata=self.draft_attn_metadata,
                )
            return result, drafts

        try:
            if warmup or (
                self.persistent_draft_metadata and not self.inline_draft_warmed
            ):
                self.sample_output, self.draft_tokens = region()
                if self.draft_attn_metadata is not None:
                    self.inline_draft_warmed = True
            else:
                stream = torch.cuda.current_stream()
                # Replayed output buffers cannot overwrite an in-flight D2H copy.
                stream.wait_stream(runner.output_copy_stream)
                if self.graph is None:
                    graph = torch.cuda.CUDAGraph()
                    # Registers TP all-reduce buffers on every rank at exit.
                    with (
                        graph_capture(device=runner.device) as context,
                        torch.cuda.graph(
                            graph,
                            stream=context.stream,
                            capture_error_mode="thread_local",
                        ),
                    ):
                        self.sample_output, self.draft_tokens = region()
                    self.graph = graph
                    stream.wait_stream(context.stream)
                    logger.info("Captured DSpark post-forward graph")
                reference = None
                if self.ab_steps > 0 and self._ab_fits():
                    self.ab_steps -= 1
                    for tensor, view in zip(self.host_backed, views, strict=True):
                        tensor.gpu = view
                    reference = self._stock_reference(
                        batch, hidden, drafter_hidden, aux, attn_metadata, slot_mappings
                    )
                    for tensor, copy in zip(
                        self.host_backed, self.device_copies, strict=True
                    ):
                        tensor.gpu = copy
                timing = self._timer() if reference is not None else None
                self.graph.replay()
                self.replay_count += 1
                if reference is not None:
                    assert timing is not None
                    self.ab_timing.append(timing())
                    self._record_ab(*reference)
                    if self.ab_skip_kv and self.ab_steps == 0:
                        self._log_ab()
                self._log_counts()
        finally:
            for tensor, view in zip(self.host_backed, views, strict=True):
                tensor.gpu = view
        assert self.sample_output is not None and self.draft_tokens is not None
        return self.sample_output, self.draft_tokens
