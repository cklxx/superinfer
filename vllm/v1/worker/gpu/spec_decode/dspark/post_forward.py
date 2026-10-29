# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental Qwen3 DSpark sampling, commit and drafter CUDA graph.

The target forward, scheduler and next-target metadata remain outside this graph.
The first eligible step warms kernels; the second captures and replays. A private
pool holds one shape's temporaries, outside the startup memory profile.
"""

from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.logger import init_logger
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
        from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR
        from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

        config = runner.vllm_config
        parallel = config.parallel_config
        spec = runner.speculator
        supported = (
            current_platform.is_cuda()
            and current_platform.get_device_capability() == (8, 9)
            and config.model_config.hf_config.model_type == "qwen3"
            and runner.model.__class__.__name__ == "Qwen3ForCausalLM"
            and runner.num_speculative_steps == 5
            and config.model_config.dtype == torch.bfloat16
            and config.model_config.enforce_eager
            and not config.model_config.enable_sleep_mode
            and config.model_config.quantization is None
            and parallel.world_size == 1
            and parallel.data_parallel_size == 1
            and runner.dcp_size == 1
            and runner.pcp_manager is None
            and runner.max_num_reqs == 1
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
            supported = (
                spec.model.__class__.__name__ == "Qwen3DSparkForCausalLM"
                and spec.draft_model_config.quantization is None
                and not spec.enable_adaptive_verification
                and runner.sampler is not None
                and runner.prompt_logprobs_worker is not None
                and not runner.sampler.compute_nans
                and not runner.sampler.return_sampling_mask
                and all(
                    type(builder) is FlashAttentionMetadataBuilder
                    and not builder.aot_schedule
                    and not builder.fa4_hd256
                    for groups in spec.attn_groups
                    for group in groups
                    for builder in group.metadata_builders
                )
            )
        if not supported:
            logger.warning(
                "DSpark post-forward graph disabled: requires eager BF16 Qwen3 "
                "DSpark, SM89/FlashAttention2, max_num_seqs=1, TP/DP/CP=1, "
                "and no offload, sleep, LoRA, connectors or adaptive verification."
            )
            return None
        logger.info("Enabled experimental Qwen3 DSpark post-forward graph")
        return cls(runner)

    def __init__(self, runner: "GPUModelRunner") -> None:
        self.runner = runner
        self.batch: InputBatch | None = None
        self.graph: torch.cuda.CUDAGraph | None = None
        self.capture_stream = torch.cuda.Stream(device=runner.device)
        self.replay_count = 0
        self.sample_output: SampleOutput | None = None
        self.draft_tokens: torch.Tensor | None = None
        self.hidden: torch.Tensor | None = None
        self.aux: list[torch.Tensor] = []
        assert runner.sampler is not None
        self.host_backed = (
            runner.sampler.sampling_states.temperature,
            runner.sampler.sampling_states.seeds,
            runner.req_states.prefill_len,
        )
        self.device_copies = [torch.empty_like(t.gpu) for t in self.host_backed]

    def run(
        self,
        batch: InputBatch,
        hidden: torch.Tensor,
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
        if (
            batch.has_prefill
            or batch.num_reqs != 1
            or batch.has_structured_output_reqs
            or batch.num_tokens != runner.num_speculative_steps + 1
            or batch.num_tokens_after_padding != batch.num_tokens
            or batch.num_draft_tokens != runner.num_speculative_steps
            or num_spec_tokens != runner.num_speculative_steps
            or grammar is not None
            or not aux
            or np.any(runner.sampler.needs_logits_processing[indices])
            or states.max_num_logprobs(indices) != NO_LOGPROBS
            or np.any(runner.prompt_logprobs_worker.uses_prompt_logprobs[indices])
            or runner.prompt_logprobs_worker.token_id_scores
        ):
            return None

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
            self.aux = [torch.empty_like(t) for t in aux]
        assert self.batch is not None and self.hidden is not None
        if hidden.shape != self.hidden.shape or len(aux) != len(self.aux):
            return None
        if any(a.shape != b.shape for a, b in zip(self.aux, aux, strict=True)):
            return None
        for field in fields(batch):
            value = getattr(batch, field.name)
            if isinstance(value, torch.Tensor) and value.is_cuda:
                getattr(self.batch, field.name).copy_(value)
        self.hidden.copy_(hidden)
        for dst, src in zip(self.aux, aux, strict=True):
            dst.copy_(src)

        # UVA read-only inputs rotate between host buffers each step.
        views = [t.gpu for t in self.host_backed]
        for tensor, copy in zip(self.host_backed, self.device_copies, strict=True):
            copy.copy_(tensor.gpu)
            tensor.gpu = copy

        def region() -> tuple[SampleOutput, torch.Tensor]:
            static = self.batch
            assert static is not None and self.hidden is not None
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
                    self.hidden,
                    self.aux,
                    sampled,
                    rejected,
                    runner.req_states.last_sampled_tokens,
                    runner.req_states.next_prefill_tokens,
                    self.device_copies[0],
                    self.device_copies[1],
                    num_speculative_tokens=runner.num_speculative_steps,
                )
            return result, drafts

        try:
            if warmup:
                self.sample_output, self.draft_tokens = region()
            else:
                stream = torch.cuda.current_stream()
                # Replayed output buffers cannot overwrite an in-flight D2H copy.
                stream.wait_stream(runner.output_copy_stream)
                if self.graph is None:
                    graph = torch.cuda.CUDAGraph()
                    self.capture_stream.wait_stream(stream)
                    with torch.cuda.graph(
                        graph,
                        stream=self.capture_stream,
                        capture_error_mode="thread_local",
                    ):
                        self.sample_output, self.draft_tokens = region()
                    self.graph = graph
                    stream.wait_stream(self.capture_stream)
                    logger.info("Captured Qwen3 DSpark post-forward graph")
                self.graph.replay()
                self.replay_count += 1
        finally:
            for tensor, view in zip(self.host_backed, views, strict=True):
                tensor.gpu = view
        assert self.sample_output is not None and self.draft_tokens is not None
        return self.sample_output, self.draft_tokens
