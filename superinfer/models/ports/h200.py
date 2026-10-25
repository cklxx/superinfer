"""SM90 choices from docs/kernels.md; declarations, not a successful build/probe claim.

BF16 KV is the documented safe default (D-15 is still open). Kimi routed experts keep their
MXFP4 storage and use the Marlin W4A16 dequant-to-BF16 MMA path (D-18); no native FP4 claim.
Availability is supplied by the worker's actual build/probe, never inferred from import success.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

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


# GLM-5.3-Flash config.json, top-level quantization_config: every key and the only accepted value.
# modules_to_not_convert lists the BF16 modules (KDA, MLA kv_b, indexer, gate, lm_head, embed, vision).
_GLM_QUANT = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
# Kimi-K3 config.json, text_config.quantization_config (compressed-tensors) and its one config group.
_KIMI_QUANT = {
    "quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized", "quantization_status": "compressed",
    "kv_cache_scheme": None, "global_compression_ratio": None,
}
_KIMI_WEIGHTS = {
    "num_bits": 4, "type": "float", "group_size": 32, "strategy": "group", "symmetric": True,
    "scale_dtype": "torch.uint8", "dynamic": False, "actorder": None, "block_structure": None, "zp_dtype": None,
    "observer": "minmax", "observer_kwargs": {},
}
# Only the routed experts are MXFP4: these BF16 exclusions must be exactly the checkpoint's.
_KIMI_IGNORE = [
    "re:.*self_attn.*", "re:.*shared_experts.*", r"re:.*mlp\.(gate|up|gate_up|down)_proj.*",
    "re:.*lm_head.*", "re:.*vision_tower.*", "re:.*mm_projector.*",
]


def _expect(table: dict, actual: dict, where: str) -> None:
    for key in actual.keys() - table.keys():
        raise ValueError(f"{where}.{key}: unknown quantization metadata")
    for key, value in table.items():
        if actual.get(key) != value:
            raise ValueError(f"{where}.{key}={actual.get(key)!r}: expected {value!r}")


def precision_for(family: ModelFamily, checkpoint: dict, platform: str = "sm90"):
    """Port-owned expert/dense precision, derived from the checkpoint's real quantization_config.

    GLM-5.3: FP8 E4M3 dense + experts, 128x128 blocks, FP32 block scales (SM90 DeepGEMM wants
    FP32 scales, docs/facts-models-h200.md; research-glm53 #34), served natively: no dequant on load.
    Kimi-K3: MXFP4 (E2M1, group 32, E8M0 = uint8 scale) routed experts kept packed and dequantized
    in-register to BF16 for the MMA (Marlin W4A16, module docstring); everything else BF16.
    Unknown or unexpected quantization metadata is a ValueError naming the key.
    """
    from deepinfer.platform import MissingCapability, Precision

    if platform != "sm90":
        raise MissingCapability(f"{platform}: {family} port precision is defined for sm90 only (superinfer/models/ports/h200.py)")
    if family == ModelFamily.GLM_5_3:
        quant = dict(checkpoint.get("quantization_config") or {})
        quant.pop("modules_to_not_convert", None)
        _expect(_GLM_QUANT, quant, "quantization_config")
        return Precision(
            expert_dtype="fp8", granularity=128, weight_block=(128, 128), packed_scales=False,
            dequant_on_load=False,
            index_dtype="fp8",  # indexer K cache: FP8 E4M3 via kpool_compress (research-glm53 #20)
            source_expert_dtype="fp8", source_block=(128, 128), source_scale="float32",
        )
    if family == ModelFamily.KIMI_K3:
        text = checkpoint.get("text_config") or {}
        quant = dict(text.get("quantization_config") or {})
        groups = quant.pop("config_groups", None)
        ignore = quant.pop("ignore", None)
        _expect(_KIMI_QUANT, quant, "text_config.quantization_config")
        if not isinstance(groups, dict) or list(groups) != ["group_0"]:
            raise ValueError(f"text_config.quantization_config.config_groups={groups!r}: expected one group_0")
        group = dict(groups["group_0"])
        weights = group.pop("weights", None)
        _expect({"format": "mxfp4-pack-quantized", "targets": ["Linear"], "input_activations": None, "output_activations": None},
                group, "text_config.quantization_config.config_groups.group_0")
        _expect(_KIMI_WEIGHTS, weights if isinstance(weights, dict) else {},
                "text_config.quantization_config.config_groups.group_0.weights")
        if ignore != _KIMI_IGNORE:
            raise ValueError(f"text_config.quantization_config.ignore={ignore!r}: expected {_KIMI_IGNORE!r}")
        return Precision(
            expert_dtype="bf16", granularity=32, weight_block=(1, 32), packed_scales=False,
            dequant_on_load=False,
            index_dtype="none",  # Kimi-K3 has no sparse indexer
            source_expert_dtype="fp4", source_block=(1, 32), source_scale="e8m0",
        )
    raise ValueError(f"{family}: precision is not owned by the H200 ports")


# DeepSeek-V4.1 is native to DeepInfer, not a port. The dry-run reaches its resolution through
# these two calls because only the adapter and the ports may import deepinfer
# (tests/server/test_engine_seam.py; docs/CHANGE-REQUESTS.md BOOT-DRY).
def native_precision(platform: str, checkpoint: dict, expert_dtype: str | None = None):
    """(Precision, main KV dtype) for V4.1, as `Platform.resolve_checkpoint` resolves them.

    `expert_dtype` ($DEEPINFER_SM90_EXPERT_DTYPE) applies only where the platform lacks FP4 MMA.
    """
    from deepinfer.platform import NATIVE_FAMILY, platform_facts, resolve_cache, resolve_precision

    facts = platform_facts(platform)
    precision = resolve_precision(facts, NATIVE_FAMILY, checkpoint,
                                  expert_dtype=None if facts.has("fp4_mma") else expert_dtype)
    return precision, resolve_cache(facts, NATIVE_FAMILY, checkpoint, precision).main_kv


def native_kernels(platform: str, precision):
    """Every V4.1 kernel role after static filtering for (platform, precision); MissingCapability otherwise."""
    from deepinfer.platform import NATIVE_FAMILY, platform_facts, resolve_kernels

    return resolve_kernels(platform_facts(platform), NATIVE_FAMILY, precision)


def kernel_sets(platforms=None, table_path=None, *, detect_build_capabilities: bool = False):
    """Yield (family, platform, KernelSet, role -> options on every platform) per family with an option there.

    V4.1 resolves with its default precision for the platform; port families carry no precision.
    Device probes detect the same build capabilities as the worker. Static probes use only the
    table's architecture capabilities, without importing optional kernel packages.
    """
    from deepinfer.platform import NATIVE_FAMILY, build_profile, detect_capabilities, load_kernel_table, platform_facts, resolve_kernels

    table = load_kernel_table(table_path)
    for platform in table.platforms if platforms is None else platforms:
        facts = platform_facts(platform, table)
        if detect_build_capabilities:
            facts = replace(facts, capabilities=detect_capabilities(facts))
        for family, spec in table.families.items():
            if not any(platform in option.platforms for role in spec.roles.values() for option in role.options):
                continue
            if family == NATIVE_FAMILY:
                kernels = build_profile(platform, table=table, capabilities=facts.capabilities).kernels
            else:
                kernels = resolve_kernels(facts, family, None, table)
            yield family, platform, kernels, {role: role_spec.options for role, role_spec in spec.roles.items()}
