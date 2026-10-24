"""Hybrid decoder orchestration, independent of CUDA imports.

The worker supplies a runtime owning loaded parameters and per-sequence GPU state. It must
implement the family-specific normalization/residual operations and return DeepInfer outputs.
No token/KV state is retained in this executor: abort, fork, and checkpoint ownership remain
with the worker/cache runtime. This is not a generic DeepSeek decoder or a logits reference.
"""

from __future__ import annotations

from typing import Any, Protocol

from superinfer.models.ports.plan import Attention, LayerPlan, ModelPlan


class PortRuntime(Protocol):
    def embed(self, metadata: Any) -> Any: ...
    def begin_residual(self, hidden: Any, plan: ModelPlan) -> Any: ...
    def prepare(self, hidden: Any, residual: Any, layer: LayerPlan, sublayer: str) -> Any: ...
    def kda(self, hidden: Any, layer: LayerPlan, caches: Any, metadata: Any) -> Any: ...
    def sparse_mla(self, hidden: Any, layer: LayerPlan, caches: Any, metadata: Any) -> Any: ...
    def gated_mla(self, hidden: Any, layer: LayerPlan, caches: Any, metadata: Any) -> Any: ...
    def dense_mlp(self, hidden: Any, layer: LayerPlan, metadata: Any) -> Any: ...
    def moe(self, hidden: Any, layer: LayerPlan, metadata: Any) -> Any: ...
    def complete(self, output: Any, residual: Any, layer: LayerPlan, sublayer: str) -> tuple[Any, Any]: ...
    def head(self, hidden: Any, residual: Any, metadata: Any) -> Any: ...


class HybridPort:
    def __init__(self, plan: ModelPlan, runtime: PortRuntime) -> None:
        self.plan = plan
        self.runtime = runtime

    def forward(self, kv_caches: Any, input_metadata: Any, hidden_states: Any = None) -> Any:
        runtime = self.runtime
        hidden = runtime.embed(input_metadata) if hidden_states is None else hidden_states
        residual = runtime.begin_residual(hidden, self.plan)
        attention_ops = {
            Attention.KDA: runtime.kda,
            Attention.SPARSE_MLA: runtime.sparse_mla,
            Attention.GATED_MLA: runtime.gated_mla,
        }
        for layer in self.plan.layers:
            normalized = runtime.prepare(hidden, residual, layer, "attention")
            output = attention_ops[layer.attention](normalized, layer, kv_caches, input_metadata)
            hidden, residual = runtime.complete(output, residual, layer, "attention")
            normalized = runtime.prepare(hidden, residual, layer, "mlp")
            ffn = runtime.dense_mlp if layer.dense_mlp else runtime.moe
            output = ffn(normalized, layer, input_metadata)
            hidden, residual = runtime.complete(output, residual, layer, "mlp")
        return runtime.head(hidden, residual, input_metadata)
