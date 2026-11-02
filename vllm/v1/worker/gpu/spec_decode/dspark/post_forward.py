# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental DSpark sampling, commit and drafter CUDA graph.

The target forward and scheduler remain outside this graph. With
SUPERINFER_DSPARK_PREPARE_NEXT=1 it also writes the next verify step's inputs and
metadata into the buffers the target's FULL graph reads, and a later step that
passes ``prepared_step`` skips the eager preparation. The first eligible step warms
kernels; the second captures and replays. A private pool holds one shape's
temporaries, outside the startup memory profile.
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
from vllm.superinfer_flags import flag
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    combine_sampled_and_draft_tokens,
    prepare_pos_seq_lens,
)
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
from vllm.v1.worker.workspace import use_workspace_lane

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner

logger = init_logger(__name__)
SampleOutput = tuple[SamplerOutput, torch.Tensor, torch.Tensor]
# A/B storages a draft-token flip reaches: the drafter samples, so its chain
# differs between two stock runs too (the repeat). Flips there count against
# the repeat's; a graph-only difference anywhere else fails.
DRAFT_CHAIN = {
    "outputs",
    "speculator.draft_logits",
    "speculator.draft_tokens",
    "speculator.hidden_states",
    "req_states.draft_tokens",
    "input_buffers.input_ids",
}
# Graph-only flips allowed beyond the repeat-only ones (two ~5%/step Poisson
# counts over 32 steps differ by 4 or more 2.5% of the time).
FLIP_MARGIN = 3


def default_s1(
    *,
    model: str,
    revision: str | None,
    tp_size: int,
    k: int,
    draft_method: str,
    capability: tuple[int, int] | None,
    device_name: str,
    full_decode: bool,
    cpu_offload_gb: float,
    offload_group_size: int,
) -> bool:
    """Default policy only; create() still enforces all runtime support checks."""
    return (
        model == "deepseek-ai/DeepSeek-V4.1-Flash"
        and revision == "314113f8a7dadb388215396ba5fbee2c610a04d6"
        and tp_size == 4
        and k == 5
        and draft_method == "probabilistic"
        and capability == (9, 0)
        and "H200" in device_name
        and full_decode
        and cpu_offload_gb == 0
        and offload_group_size == 0
    )


class DSparkPostForwardGraph:
    @classmethod
    def create(cls, runner: "GPUModelRunner") -> "DSparkPostForwardGraph | None":
        graph_override = "VLLM_DSPARK_POST_FORWARD_GRAPH" in os.environ
        if graph_override and not envs.VLLM_DSPARK_POST_FORWARD_GRAPH:
            return None

        from vllm.platforms import current_platform

        config = runner.vllm_config
        speculative = config.speculative_config
        default_on = (
            config.model_config.model == "deepseek-ai/DeepSeek-V4.1-Flash"
            and speculative is not None
            and speculative.method == "dspark"
            and speculative.rejection_sample_method in ("standard", "synthetic")
            and config.engram_config is not None
            and config.engram_config.cpu_offload
            and runner.cudagraph_manager is not None
            and not runner.uses_inputs_embeds
            and current_platform.is_cuda()
            and default_s1(
                model=config.model_config.model,
                revision=config.model_config.revision,
                tp_size=config.parallel_config.tensor_parallel_size,
                k=runner.num_speculative_steps,
                draft_method=speculative.draft_sample_method,
                capability=current_platform.get_device_capability(),
                device_name=current_platform.get_device_name(),
                full_decode=(
                    runner.cudagraph_manager.cudagraph_mode.decode_mode()
                    == CUDAGraphMode.FULL
                ),
                cpu_offload_gb=config.offload_config.uva.cpu_offload_gb,
                offload_group_size=config.offload_config.prefetch.offload_group_size,
            )
        )
        if not graph_override and not default_on:
            return None

        from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder
        from vllm.v1.attention.backends.triton_attn import (
            TritonAttentionMetadataBuilder,
        )
        from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR
        from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

        parallel = config.parallel_config
        spec = runner.speculator
        capability = current_platform.get_device_capability()
        qwen = (
            capability == (8, 9)
            and config.model_config.hf_config.model_type == "qwen3"
            and runner.model.__class__.__name__ == "Qwen3ForCausalLM"
            and (
                config.model_config.enforce_eager
                or os.environ.get("SUPERINFER_DSPARK_PREPARE_NEXT") == "1"
            )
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
        prepare_next = (
            os.environ.get("SUPERINFER_DSPARK_PREPARE_NEXT", "1" if default_on else "0")
            == "1"
        )
        logger.info(
            "Enabled DSpark post-forward graph (auto scope=%s, prepare_next=%s)",
            default_on,
            prepare_next,
        )
        return cls(
            runner, persistent_draft_metadata=persistent, prepare_next=prepare_next
        )

    def __init__(
        self,
        runner: "GPUModelRunner",
        *,
        persistent_draft_metadata: bool,
        prepare_next: bool,
    ) -> None:
        self.runner = runner
        self.persistent_draft_metadata = persistent_draft_metadata
        self.draft_attn_metadata: dict[str, Any] | None = None
        self.inline_draft_warmed = False
        self.batch: InputBatch | None = None
        self.graph: torch.cuda.CUDAGraph | None = None
        self.replay_count = 0
        self.temperature_replays = 0
        self.fallbacks: Counter[str] = Counter()
        # Temperature-only requests (T not in {0, 1}) replay their own captured
        # variant; T in {0, 1} keeps the neutral graph exactly as before.
        self.temperature_graph = flag("SUPERINFER_DSPARK_TEMPERATURE_GRAPH")
        self.variant = False
        self.variants: dict[bool, tuple[Any, Any, Any]] = {}
        self.last_log = time.monotonic()
        self.log_counts = get_tensor_model_parallel_rank() == 0
        self.sample_output: SampleOutput | None = None
        self.draft_tokens: torch.Tensor | None = None
        self.hidden: torch.Tensor | None = None
        self.drafter_hidden: torch.Tensor | None = None
        self.aux: list[torch.Tensor] = []
        assert runner.sampler is not None
        self.prepare_next = prepare_next
        if self.prepare_next and runner.uses_inputs_embeds:
            logger.warning("Next-step preparation disabled: inputs_embeds model")
            self.prepare_next = False
        host_backed = [
            runner.sampler.sampling_states.temperature,
            runner.sampler.sampling_states.seeds,
            runner.req_states.prefill_len,
        ]
        if self.prepare_next:
            # The block-table gather reads block counts from a device copy.
            host_backed.append(runner.block_tables.num_blocks)
            logger.info("DSpark post-forward graph prepares the next verify step")
        self.host_backed = tuple(host_backed)
        self.device_copies = [torch.empty_like(t.gpu) for t in self.host_backed]
        # Request (id, slot) whose next verify inputs the last replay wrote.
        self.prepared_req: tuple[str, int] | None = None
        self.prepared_batch: InputBatch | None = None
        self.wrote_drafts = False
        self.prepared_steps = 0
        self.prep_ab: list[tuple[list[str], torch.Tensor]] = []
        # Test instrumentation, set over trusted RPC or by the env var: compare
        # this many replays against the stock path on identical inputs and state.
        # The env var (server runs) leaves KV caches out of the snapshot: a run
        # overwrites this step's slots before reading them, so outputs still
        # compare, but KV writes themselves are not checked.
        self.ab_steps = int(os.environ.get("SUPERINFER_DSPARK_AB_STEPS", "0"))
        self.ab_skip_kv = self.ab_steps > 0
        # Server runs re-arm the budget on every variant switch, so each
        # captured variant gets its own A/B window whatever traffic came first.
        self.ab_budget = self.ab_steps if self.ab_skip_kv else 0
        self.ab_names: list[str] = []
        self.ab_excluded: list[tuple[str, int]] = []
        self.ab_flags: list[torch.Tensor] = []
        self.ab_prepared: list[bool] = []
        self.ab_variants: list[bool] = []
        # Per step: draft-logit max |diff| for (stock repeat, graph), max |logit|.
        self.ab_logits: list[torch.Tensor] = []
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
        if self.prepare_next:
            roots.update(self._prep_roots())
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

    def _graph_outputs(self) -> set[int]:
        """Storages of the target FULL graph's persistent outputs (if preparing)."""
        runner = self.runner
        manager = runner.cudagraph_manager
        if not self.prepare_next or manager is None or manager.hidden_states is None:
            return set()
        tensors = [manager.hidden_states, *manager.aux_hidden_states]
        mtp = getattr(runner.model, "get_mtp_target_hidden_states", None)
        if mtp is not None and (target := mtp()) is not None:
            tensors.append(target)
        return {t.untyped_storage().data_ptr() for t in tensors}

    def _prep_roots(self) -> dict[str, object]:
        runner = self.runner
        roots: dict[str, object] = {
            "input_buffers": runner.input_buffers,
            "block_tables": runner.block_tables,
            "model_state": runner.model_state,
        }
        for i, groups in enumerate(runner.attn_groups):
            for j, group in enumerate(groups):
                for k, builder in enumerate(group.metadata_builders):
                    roots[f"target_builder{i}.{j}.{k}"] = builder
        return roots

    def _prep_state(self) -> dict[str, torch.Tensor]:
        """Byte views of the CUDA storages the next-step preparation writes."""
        found: dict[int, tuple[str, torch.UntypedStorage]] = {}
        for root_name, root in self._prep_roots().items():
            for attr, value in vars(root).items():
                items = value if isinstance(value, (list, tuple)) else (value,)
                for item in items:
                    for name, t in (
                        (f"{root_name}.{attr}", item),
                        (f"{root_name}.{attr}.gpu", getattr(item, "gpu", None)),
                    ):
                        if isinstance(t, torch.Tensor) and t.is_cuda:
                            storage = t.untyped_storage()
                            found.setdefault(storage.data_ptr(), (name, storage))
        empty = torch.empty(0, dtype=torch.uint8, device=self.runner.device)
        return {name: empty.clone().set_(s) for name, s in found.values()}

    def _prepare_next(self, batch: InputBatch, drafts: torch.Tensor) -> None:
        """Write the next verify step's inputs and metadata, as execute_model would
        for the same single decode request with all drafts scheduled."""
        runner = self.runner
        states = runner.req_states
        buffers = runner.input_buffers
        states.draft_tokens[batch.idx_mapping] = drafts
        prepare_pos_seq_lens(
            batch.idx_mapping,
            batch.query_start_loc,
            states.num_computed_tokens.gpu,
            buffers.positions,
            buffers.seq_lens,
        )
        logits_indices = combine_sampled_and_draft_tokens(
            buffers.input_ids,
            batch.idx_mapping,
            states.last_sampled_tokens,
            batch.query_start_loc,
            buffers.seq_lens[: batch.num_reqs_after_padding],
            states.prefill_len.gpu,
            states.draft_tokens,
            batch.cu_num_logits,
            int(batch.cu_num_logits_np[-1]),
            runner.model_state.num_new_sampled_tokens_per_step,
        )
        batch.logits_indices.copy_(logits_indices)
        block_tables, slot_mappings = runner.prepare_attn(batch)
        runner.model_state.prepare_attn(
            batch,
            CUDAGraphMode.FULL,
            block_tables,
            slot_mappings,
            runner.attn_groups,
            runner.kv_cache_config,
        )
        runner.model_state.prepare_inputs(batch, states)

    def prepared_step(
        self,
        scheduler_output: "SchedulerOutput",
        batch_req_state: "BatchReqState | None",
        batch_desc: BatchExecutionDescriptor,
    ) -> InputBatch | None:
        """The static batch, if the last replay already wrote this step's verify
        inputs and nothing the scheduler sent since invalidates them."""
        last, self.prepared_req = self.prepared_req, None
        if last is None:
            return None
        runner = self.runner
        assert self.batch is not None and runner.sampler is not None
        assert runner.prompt_logprobs_worker is not None
        k = runner.num_speculative_steps
        cached = scheduler_output.scheduled_cached_reqs
        state = batch_req_state
        checks = (
            (
                "requests",
                scheduler_output.scheduled_new_reqs
                or scheduler_output.finished_req_ids
                or scheduler_output.preempted_req_ids
                or cached.resumed_req_ids
                or state is None
                or state.req_ids != [last[0]]
                or int(state.idx_mapping_np[0]) != last[1],
            ),
            ("prefill", state is not None and state.has_prefill),
            (
                "num_drafts",
                state is None
                or state.num_tokens != k + 1
                or state.num_draft_tokens_np is None
                or int(state.num_draft_tokens_np[0]) != k
                or scheduler_output.num_spec_tokens_to_schedule != k,
            ),
            (
                "graph",
                batch_desc.cg_mode != CUDAGraphMode.FULL
                or batch_desc.num_tokens != self.batch.num_tokens_after_padding,
            ),
            (
                "blocks",
                any(ids is not None and any(ids) for ids in cached.new_block_ids)
                or scheduler_output.new_block_ids_to_zero
                or scheduler_output.kv_cache_block_copies,
            ),
            (
                "structured_output",
                scheduler_output.has_structured_output_requests
                or scheduler_output.num_invalid_spec_tokens
                or scheduler_output.scheduled_encoder_inputs,
            ),
            ("logits_processing", self._processing(np.array([last[1]]))[0]),
            (
                "logprobs",
                runner.sampler.sampling_states.max_num_logprobs(np.array([last[1]]))
                != NO_LOGPROBS
                or runner.prompt_logprobs_worker.uses_prompt_logprobs[last[1]]
                or runner.prompt_logprobs_worker.token_id_scores,
            ),
        )
        reason = next((name for name, failed in checks if failed), None)
        if reason is not None:
            self._fallback(f"prepare:{reason}")
            return None
        assert state is not None
        self.prepared_steps += 1
        return replace(
            self.batch,
            req_ids=state.req_ids,
            idx_mapping_np=state.idx_mapping_np,
            num_scheduled_tokens=state.num_scheduled_tokens,
            num_draft_tokens_per_req=state.num_draft_tokens_np,
            num_computed_tokens_np=runner.req_states.num_computed_tokens_np[
                state.idx_mapping_np
            ],
            prefill_len_np=state.prefill_len_np,
            num_computed_prefill_tokens_np=state.num_computed_prefill_tokens_np,
            is_prefilling_np=state.is_prefilling_np,
            max_seq_len_np=state.max_seq_len_np,
        )

    def run_target(
        self,
        batch: InputBatch,
        scheduler_output: "SchedulerOutput",
        batch_req_state: "BatchReqState",
        batch_desc: BatchExecutionDescriptor,
        dp_sync_state: "DPSyncState | None",
    ) -> None:
        """Replay the target's FULL graph on inputs the last replay prepared."""
        from vllm.v1.worker.gpu.model_runner import ExecuteModelState

        runner = self.runner
        attn_metadata = slot_mappings = None
        if self.ab_steps > 0:
            attn_metadata, slot_mappings = self._prep_reference(
                batch, scheduler_output, batch_req_state, batch_desc
            )
        runner.step_timing.record_batch(batch, True)
        runner.step_timing.forward_start()
        assert runner.cudagraph_manager is not None
        runner.kv_connector.pre_forward(scheduler_output, batch, attn_metadata=None)
        model_output = runner.cudagraph_manager.run_fullgraph(batch_desc)
        runner.kv_connector.finish_forward()
        hidden, aux = (
            model_output if isinstance(model_output, tuple) else (model_output, None)
        )
        assert isinstance(hidden, torch.Tensor)
        self.prepared_batch = batch
        runner.execute_model_state = ExecuteModelState(
            input_batch=batch,
            attn_metadata=attn_metadata,
            slot_mappings_by_layer=slot_mappings,
            hidden_states=hidden,
            aux_hidden_states=aux,
            dp_sync_state=dp_sync_state,
            finished_req_ids=scheduler_output.finished_req_ids,
            ec_connector_output=None,
            cudagraph_stats=None,
            num_spec_tokens_to_schedule=scheduler_output.num_spec_tokens_to_schedule,
        )

    def _prep_reference(
        self,
        batch: InputBatch,
        scheduler_output: "SchedulerOutput",
        batch_req_state: "BatchReqState",
        batch_desc: BatchExecutionDescriptor,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        """Run the stock preparation over the prepared buffers and record which
        storages and batch tensors it would have written differently."""
        runner = self.runner
        state = self._prep_state()
        names = sorted(state)
        prepared = [state[name].clone() for name in names]
        stock = runner.prepare_inputs(scheduler_output, batch_req_state, batch_desc, 0)
        block_tables, slot_mappings = runner.prepare_attn(stock)
        attn_metadata = runner.model_state.prepare_attn(
            stock,
            batch_desc.cg_mode,
            block_tables,
            slot_mappings,
            runner.attn_groups,
            runner.kv_cache_config,
        )
        runner.model_state.prepare_inputs(stock, runner.req_states)
        tensors = (
            "idx_mapping",
            "cu_num_logits",
            "expanded_idx_mapping",
            "expanded_local_pos",
            "logits_indices",
        )
        flags = []
        for name in tensors:
            a, b = getattr(batch, name), getattr(stock, name)
            if a.shape == b.shape:
                flags.append((a != b).any())
            else:
                flags.append(torch.ones((), dtype=torch.bool, device=a.device))
        flags += [
            (state[name] != saved).any()
            for name, saved in zip(names, prepared, strict=True)
        ]
        self.prep_ab.append(
            ([f"batch.{n}" for n in tensors] + names, torch.stack(flags))
        )
        return attn_metadata, build_slot_mappings_by_layer(
            slot_mappings, runner.kv_cache_config
        )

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
            if self.prepare_next:
                self._prepare_next(batch, drafts)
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
        self.ab_logits.append(self._logit_delta(after, [state[n] for n in names]))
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
        """Device flags: [outputs differ, outputs other than the drafts differ,
        *each state storage differs].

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
        flags = [torch.stack(differ).any(), torch.stack(differ[:3]).any()]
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
        noise_delta, scale = self.ab_logits[-1]
        graph_delta = self._logit_delta(state, [current[n] for n in self.ab_names])[0]
        self.ab_logits[-1] = torch.stack([noise_delta, graph_delta, scale])

    def _logit_delta(
        self, state: list[torch.Tensor], other_state: list[torch.Tensor]
    ) -> torch.Tensor:
        """Device [max |draft-logit difference|, max |draft logit|], finite only."""
        name = "speculator.draft_logits"
        spec = self.runner.speculator
        logits = spec.draft_logits if spec is not None else None
        if name not in self.ab_names or logits is None:
            return torch.zeros(2, device=self.runner.device)
        i = self.ab_names.index(name)
        a, b = (x[i].view(logits.dtype).float() for x in (state, other_state))
        finite = a.isfinite() & b.isfinite()
        zero = torch.zeros((), device=a.device)
        return torch.stack(
            [
                torch.where(finite, (a - b).abs(), zero).max(),
                torch.where(finite, a.abs(), zero).max(),
            ]
        )

    def _processing(self, indices: np.ndarray) -> tuple[bool, bool]:
        """(Fall back, use the temperature variant) for the requests at indices."""
        sampler = self.runner.sampler
        assert sampler is not None
        needs = bool(np.any(sampler.needs_logits_processing[indices]))
        if not self.temperature_graph:
            return needs, False
        other = bool(np.any(sampler.needs_other_processing[indices]))
        return other, needs and not other

    def _select_variant(self, variant: bool) -> None:
        """Swap in the graph and output buffers captured for ``variant``."""
        if variant == self.variant:
            return
        self.variants[self.variant] = (
            self.graph,
            self.sample_output,
            self.draft_tokens,
        )
        self.graph, self.sample_output, self.draft_tokens = self.variants.pop(
            variant, (None, self.sample_output, self.draft_tokens)
        )
        self.variant = variant
        if self.ab_budget:
            self.ab_steps = self.ab_budget

    def _fallback(self, reason: str) -> None:
        self.fallbacks[reason] += 1
        self._log_counts()

    def _log_counts(self) -> None:
        now = time.monotonic()
        if self.log_counts and now - self.last_log >= 60:
            self.last_log = now
            logger.info(
                "DSpark post-forward graph: %d replays, %d prepared steps, "
                "stock steps by reason %s, %d temperature-variant replays",
                self.replay_count,
                self.prepared_steps,
                dict(self.fallbacks),
                self.temperature_replays,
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
            self.ab_steps = self.ab_budget = 0
        return bool(fits.item())

    def _log_ab(self) -> None:
        """Log the A/B outcome once (server runs); synchronizes."""
        with gpu_sync_allowed():
            report = self.ab_report()
        steps = report["steps"]
        failed = [
            i for i, s in enumerate(steps) if not set(s["graph"]) <= set(s["noise"])
        ]
        repeat_only = [
            i for i, s in enumerate(steps) if not set(s["noise"]) <= set(s["graph"])
        ]
        hard = [i for i in failed if not set(steps[i]["graph"]) <= DRAFT_CHAIN]
        prep_failed = [(i, d) for i, d in enumerate(report["prep"]) if d]
        verdict = (
            "FAIL"
            if hard or prep_failed or len(failed) > len(repeat_only) + FLIP_MARGIN
            else "PASS"
        )
        noise = sorted({n for step in steps for n in step["noise"]})
        deltas = [step["draft_logit_delta"] for step in steps]
        gpu = [t["graph_gpu_ms"] for t in report["timing"]]
        stock = [t["stock_gpu_ms"] for t in report["timing"]]
        (logger.error if verdict == "FAIL" else logger.info)(
            "DSpark A/B %s: %d steps, %d prepared steps (failed %s), %d storages "
            "(%d bytes), noise %s, graph-only steps %s (outside the draft chain "
            "%s, repeat-only %d), GPU ms stock %.3f graph %.3f, "
            "excluded %d, draft-logit max |diff| repeat %s graph %s "
            "(max |logit| %.3g), prepared %s, variants %s",
            verdict,
            len(steps),
            len(report["prep"]),
            prep_failed,
            report["num_storages"],
            report["state_bytes"],
            noise,
            [(i, steps[i]["graph"]) for i in failed],
            hard,
            len(repeat_only),
            float(np.median(stock)),
            float(np.median(gpu)),
            len(report["excluded"]),
            [round(d["repeat"], 4) for d in deltas],
            [round(d["graph"], 4) for d in deltas],
            max((d["scale"] for d in deltas), default=0.0),
            "".join("P" if step["prepared"] else "s" for step in steps),
            "".join("T" if v else "N" for v in self.ab_variants),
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
        names = ["outputs", "sampled", *self.ab_names]
        steps = []
        for flags, prepared, logits in zip(
            self.ab_flags, self.ab_prepared, self.ab_logits, strict=True
        ):
            noise, graph = flags.tolist()
            steps.append(
                {
                    "noise": [n for n, f in zip(names, noise, strict=True) if f],
                    "graph": [n for n, f in zip(names, graph, strict=True) if f],
                    "prepared": prepared,
                    "draft_logit_delta": dict(
                        zip(("repeat", "graph", "scale"), logits.tolist(), strict=True)
                    ),
                }
            )
        prep = [
            [n for n, f in zip(labels, flags.tolist(), strict=True) if f]
            for labels, flags in self.prep_ab
        ]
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
            "prep": prep,
            "prepared_steps": self.prepared_steps,
            "fallbacks": dict(self.fallbacks),
            "temperature_replays": self.temperature_replays,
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
        fallback, variant = self._processing(indices)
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
            ("logits_processing", fallback),
            (
                "logprobs",
                states.max_num_logprobs(indices) != NO_LOGPROBS
                or np.any(runner.prompt_logprobs_worker.uses_prompt_logprobs[indices])
                or runner.prompt_logprobs_worker.token_id_scores,
            ),
        )
        prepared = batch is self.prepared_batch
        self.prepared_batch = None
        self.wrote_drafts = False
        reason = next((name for name, failed in checks if failed), None)
        if reason is not None:
            if prepared:
                raise RuntimeError(f"Prepared DSpark step fell back: {reason}")
            self._fallback(reason)
            return None
        assert aux is not None
        self._select_variant(variant)

        warmup = self.batch is None
        if warmup:
            # Next-step preparation writes the runner's input buffers in place.
            shared = {
                t.untyped_storage().data_ptr()
                for t in vars(runner.input_buffers).values()
                if self.prepare_next and isinstance(t, torch.Tensor)
            }
            copies = {
                field.name: value.clone()
                for field in fields(batch)
                if isinstance(value := getattr(batch, field.name), torch.Tensor)
                and value.is_cuda
                and value.untyped_storage().data_ptr() not in shared
            }
            copies["seq_lens_cpu_upper_bound"] = torch.full_like(
                batch.seq_lens_cpu_upper_bound, runner.max_model_len
            )
            self.batch = replace(batch, **copies)
            # Read the target graph's own outputs in place when preparing ahead,
            # so a prepared step needs no copy before the replay.
            outputs = self._graph_outputs()

            def static(t: torch.Tensor) -> torch.Tensor:
                if t.untyped_storage().data_ptr() in outputs:
                    return t
                return torch.empty_like(t)

            self.hidden = static(hidden)
            self.drafter_hidden = static(drafter_hidden)
            self.aux = [static(t) for t in aux]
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
        dsts = [self.hidden, self.drafter_hidden, *self.aux]
        srcs = [hidden, drafter_hidden, *aux]
        if not prepared:
            # A prepared step's batch is the static one, and its host-backed
            # inputs are unchanged since the last unprepared step copied them.
            dsts += self.device_copies
            srcs += views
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
            if dst.data_ptr() == src.data_ptr():
                continue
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
            assert self.drafter_hidden is not None and runner.sampler is not None
            with runner.sampler.temperature_only(self.variant):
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
            if self.prepare_next:
                self._prepare_next(static, drafts)
            return result, drafts

        try:
            if warmup or (
                self.persistent_draft_metadata and not self.inline_draft_warmed
            ):
                self.sample_output, self.draft_tokens = region()
                self.wrote_drafts = self.prepare_next
                if self.draft_attn_metadata is not None:
                    self.inline_draft_warmed = True
            else:
                stream = torch.cuda.current_stream()
                # Replayed output buffers cannot overwrite an in-flight D2H copy.
                stream.wait_stream(runner.output_copy_stream)
                if self.graph is None:
                    # torch.cuda.graph empties the allocator cache on entry; do it
                    # first so the delta is the capture's own pool growth.
                    with gpu_sync_allowed():
                        torch.accelerator.synchronize()
                    torch.accelerator.empty_cache()
                    reserved = torch.accelerator.memory_reserved()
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
                    logger.info(
                        "Captured DSpark post-forward graph%s, %+.1f MiB reserved",
                        " (temperature variant)" if self.variant else "",
                        (torch.accelerator.memory_reserved() - reserved) / 2**20,
                    )
                reference = None
                # A prepared step has metadata only when its prep A/B ran.
                if self.ab_steps > 0 and attn_metadata is not None and self._ab_fits():
                    self.ab_steps -= 1
                    for tensor, view in zip(self.host_backed, views, strict=True):
                        tensor.gpu = view
                    reference = self._stock_reference(
                        batch, hidden, drafter_hidden, aux, attn_metadata, slot_mappings
                    )
                    self.ab_prepared.append(prepared)
                    self.ab_variants.append(self.variant)
                    for tensor, copy in zip(
                        self.host_backed, self.device_copies, strict=True
                    ):
                        tensor.gpu = copy
                timing = self._timer() if reference is not None else None
                self.graph.replay()
                self.replay_count += 1
                self.temperature_replays += self.variant
                self.wrote_drafts = self.prepare_next
                if self.prepare_next:
                    self.prepared_req = (batch.req_ids[0], int(indices[0]))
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
