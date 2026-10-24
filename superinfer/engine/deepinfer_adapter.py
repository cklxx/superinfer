"""The only module in superinfer that imports `deepinfer`.

Process model (one instance = one DeepInfer engine group):

    HTTP process                        engine worker process, one per DP rank (spawned)
    ------------                        -----------------------------------------------
    DeepInferEngine  --SubmitBatch-->   run_engine_worker(): owns one `LLMEngine` (engine_rank=dp_rank)
                     <--DeltaBatch---     loop: drain commands -> add_request / abort_request
                                                has_unfinished_requests()  (DP all-reduce: collective)
                                                step() or flush_inflight_reqs()
                                                RequestOutput -> TokenDelta

All DP ranks of a DeepInfer group step in lockstep: `LLMEngine.has_unfinished_requests` all-reduces
over the DP group and MoE EP dispatch is collective, so a rank with no work still steps (placeholder
step) while any rank has work. Idle sleeping is therefore decided by the collective, never locally.

Every `deepinfer` import happens inside the worker process, after CUDA_VISIBLE_DEVICES is set,
following examples/_config.py:create_llm. Importing this module never imports torch.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from superinfer.disagg.transfer import KVTransferBackend
from superinfer.engine.ipc import IpcAddresses
from superinfer.engine.types import (
    EngineHealth,
    EngineInfo,
    EngineLoad,
    EngineRequest,
    EngineRole,
    FinishReason,
    ParallelLayout,
    SamplingSpec,
    TokenDelta,
)
from superinfer.models.tokenizer import Tokenizer

if TYPE_CHECKING:
    from superinfer.balance.policy import DPRankPolicy


@dataclass(frozen=True, slots=True)
class DeepInferEngineConfig:
    """Everything needed to build `deepinfer.engine.arg_utils.EngineArgs` on each rank."""

    model_path: str  # local HF checkpoint directory (resolved before spawning)
    served_model_name: str
    model_family: str
    role: EngineRole
    parallel: ParallelLayout
    node_rank: int = 0
    max_model_len: int | None = None
    max_num_seqs: int = 256
    max_num_batched_tokens: int | None = None
    gpu_memory_utilization: float = 0.85
    chunked_prefill: bool = True
    lookahead_tokens: int = 0
    trust_remote_code: bool = True
    ipc_dir: str = "/tmp/superinfer"
    env: dict[str, str] = field(default_factory=dict)  # DEEPINFER_* overrides applied in each worker


class DeepInferEngine:
    """`Engine` over a group of DeepInfer `LLMEngine` workers, one per local DP rank."""

    def __init__(
        self,
        config: DeepInferEngineConfig,
        dp_policy: DPRankPolicy,
        kv_transfer: KVTransferBackend | None,
    ) -> None:
        """`kv_transfer` is required for PREFILL and DECODE roles and must be None for UNIFIED."""
        raise NotImplementedError("group C")

    @property
    def info(self) -> EngineInfo:
        raise NotImplementedError("group C")

    async def start(self) -> None:
        """Spawn one worker per local DP rank (spawn context), wait for every `WorkerReady`."""
        raise NotImplementedError("group C")

    async def shutdown(self) -> None:
        raise NotImplementedError("group C")

    def generate(self, request: EngineRequest) -> AsyncIterator[TokenDelta]:
        """Pick a DP rank with `dp_policy`, send `SubmitBatch`, yield that request's deltas."""
        raise NotImplementedError("group C")

    async def abort(self, request_id: str) -> bool:
        raise NotImplementedError("group C")

    async def flush_cache(self) -> int:
        raise NotImplementedError("group C")

    def health(self) -> EngineHealth:
        raise NotImplementedError("group C")

    def load(self) -> EngineLoad:
        raise NotImplementedError("group C")


def load_tokenizer(model_path: str, trust_remote_code: bool) -> Tokenizer:
    """Wrap `deepinfer.hugging_face.tokenizer.get_hf_tokenizer` (release BOS/PAD/multimodal fixups) as a `Tokenizer`.

    Safe in the HTTP process: deepinfer.hugging_face.tokenizer imports transformers, not torch.
    """
    raise NotImplementedError("group C")


def run_engine_worker(config: DeepInferEngineConfig, dp_rank: int, addresses: IpcAddresses) -> None:
    """Worker process entry point. Sets CUDA_VISIBLE_DEVICES for `dp_rank`, builds the `LLMEngine`
    (or the role subclass from `engine_class_for_role`), sends `WorkerReady`, then runs the step loop
    described in the module docstring until `Shutdown`."""
    raise NotImplementedError("group C")


def engine_class_for_role(role: EngineRole, kv_transfer: KVTransferBackend | None) -> type:
    """Return `LLMEngine` for UNIFIED, or a subclass for PREFILL / DECODE that overrides LLMEngine's
    PD virtual hooks (`init_pd_split`, `send_processed_prompts`, `pe_prepare_save_kvcache`,
    `pe_do_save_kvcache`, `do_save_kvcache`, `finalize_seq`) to call `kv_transfer`. The subclass is
    defined inside this function so that deepinfer is imported only in the worker."""
    raise NotImplementedError("group C")


def to_sampling_params(spec: SamplingSpec) -> Any:
    """SamplingSpec -> deepinfer.sampling_params.SamplingParams.

    max_new_tokens -> max_tokens, seed -> seq_seed, top_logprobs -> top_logprobs,
    structured_output -> so_args={"schema_type": kind, "schema": schema}. stop_token_ids beyond the
    tokenizer EOS are enforced by the server layer (DeepInfer has no stop-token list)."""
    raise NotImplementedError("group C")


def to_token_delta(request_output: Any, request_id: str, first: bool) -> TokenDelta:
    """One deepinfer._C.engine.RequestOutput (token_id, token_logprobs, top_token_ids, top_logprobs,
    finished, finish_reason, prompt_len) -> TokenDelta. Must clone before the next step (see LLMEngine.step)."""
    raise NotImplementedError("group C")


def to_finish_reason(deepinfer_reason: str) -> FinishReason:
    raise NotImplementedError("group C")
