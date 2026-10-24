"""SM90 choices from docs/kernels.md; declarations, not a successful build/probe claim.

BF16 KV is the documented safe default (D-15 is still open). Kimi routed experts keep their
MXFP4 storage and use the Marlin W4A16 dequant-to-BF16 MMA path (D-18); no native FP4 claim.
Availability is supplied by the worker's actual build/probe, never inferred from import success.
"""

from __future__ import annotations

from dataclasses import dataclass

from superinfer.models.registry import ModelFamily


@dataclass(frozen=True, slots=True)
class KernelChoice:
    probe_key: str
    implementation: str
    fallback: str | None = None

    def select(self, available: set[str]) -> str:
        for implementation in (self.implementation, self.fallback):
            if implementation is not None and implementation in available:
                return implementation
        raise RuntimeError(f"No built SM90 implementation for {self.probe_key}; "
                           f"need {self.implementation}" + (f" or {self.fallback}" if self.fallback else ""))


@dataclass(frozen=True, slots=True)
class H200Profile:
    family: ModelFamily
    kv_dtype: str
    max_context: int
    min_gpus: int
    prefix_reuse: bool
    kernels: tuple[KernelChoice, ...]

    def select(self, available: set[str]) -> dict[str, str]:
        return {choice.probe_key: choice.select(available) for choice in self.kernels}


def profile_for(family: ModelFamily, *, expert_parallel: bool = False) -> H200Profile:
    deployments = {
        ModelFamily.GLM_5_3: dict(kv_dtype="bfloat16", max_context=1048576, min_gpus=8, prefix_reuse=False),
        ModelFamily.KIMI_K3: dict(kv_dtype="bfloat16", max_context=32768, min_gpus=16, prefix_reuse=False),
    }
    if family not in deployments:
        raise ValueError(f"No group-E H200 profile for {family}")

    from deepinfer.platform import platform_facts, resolve_kernels

    kernels = resolve_kernels(platform_facts("sm90"), family.value, None)
    choices = []
    for role, facts, _ in kernels.roles:
        options = kernels.options(role, expert_parallel=expert_parallel) if "expert_parallel" in facts else kernels.options(role)
        if options:
            choices.append(KernelChoice(role, options[0].kernel, options[1].kernel if len(options) > 1 else None))
    return H200Profile(family, **deployments[family], kernels=tuple(choices))
