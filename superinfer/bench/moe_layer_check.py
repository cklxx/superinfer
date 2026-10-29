# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check one real-weight H200 MoE layer against the pinned vLLM implementation.

Run node_check.sh first, then torchrun this file with four processes inside the
pinned image. --reference-only never reports a candidate correctness/speedup
result. Compare mode requires explicit tolerances and a module:factory adapter.
The factory receives (LoadedReference, vllm_config, max_rows) and returns a
callable taking BF16 [M,5120] and returning the already TP-reduced BF16 output.
Factory setup may repack weights but must not modify the reference module.
Only final-output agreement is checked here; routing-ID agreement and model
quality remain separate gates. Humming stream-K can be nondeterministic: for
each M/rank we calibrate the largest same-input reference-pair rel_l2 across
three input trials, then use effective_rtol=max(rtol, 3*spread). The check is
RMSE(error) <= atol + effective_rtol*max(RMS(reference), relative_floor).
Max absolute error is also reported, but is not an independent pass threshold.

Example (pinned image, local checkpoint at the revision in superinfer/pins.yaml):
    PYTHONSAFEPATH=1 .venv/bin/python -I -m torch.distributed.run \
        --standalone --nproc-per-node=4 superinfer/bench/moe_layer_check.py \
        --model /models/DeepSeek-V4.1-Flash --reference-only --output reference.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

DEFAULT_ROWS = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48]


@dataclass
class LoadedReference:
    moe: Any
    routed: Any
    raw_experts: dict[str, torch.Tensor]
    checkpoint_keys: list[str]


def checkpoint_files(
    model_dir: Path, layer: int, num_experts: int, *, vision_bias: bool = False
):
    """Require every projection and scale before loading any expert shards."""
    prefix = f"layers.{layer}.ffn."
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    weights = index["weight_map"]
    expected = {prefix + "gate.weight", prefix + "gate.bias"}
    if vision_bias:
        expected.add(prefix + "gate.bias_vl")
    for owner in ["shared_experts", *(f"experts.{e}" for e in range(num_experts))]:
        for projection in ("w1", "w2", "w3"):
            expected.update(
                f"{prefix}{owner}.{projection}.{suffix}"
                for suffix in ("weight", "scale")
            )
    actual = {name for name in weights if name.startswith(prefix)}
    if actual != expected:
        raise ValueError(
            f"Incomplete/unsupported FFN checkpoint: "
            f"missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )
    files: dict[Path, list[str]] = {}
    for name in sorted(expected):
        shard = Path(weights[name])
        if shard.name != str(shard) or shard.suffix != ".safetensors":
            raise ValueError(f"Invalid shard filename: {shard}")
        path = model_dir / shard
        if not path.is_file():
            raise FileNotFoundError(path)
        files.setdefault(path, []).append(name)
    return files


def load_reference(
    model_dir: Path,
    layer: int,
    vllm_config,
    device,
    *,
    keep_raw_experts: bool = False,
) -> LoadedReference:
    """Load only one FFN with the stock mapper, TP loaders and quant finalizers.

    The caller owns distributed/config contexts and workspace initialization.
    With the pinned multimodal checkpoint, call ``moe(x, text_ids)`` even for
    text-only inputs; zero int64 IDs select text routing. Raw expert tensors are
    pre-transform GPU copies, not views of the processed Humming parameters.

    Args:
        model_dir: Local indexed safetensors checkpoint directory.
        layer: Backbone layer index, retained in the MoE construction prefix.
        vllm_config: Initialized vLLM config; distributed setup is caller-owned.
        device: This rank's CUDA device.
        keep_raw_experts: Clone rank-local packed expert parameters before the
            Humming transform. These GPU tensors retain the stock loader layout.

    """
    import torch
    from safetensors import safe_open

    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v41.nvidia.model import (
        DeepseekV4Model,
        DeepseekV4MoE,
        _linear_scale_param_name,
        _make_deepseek_v4_weights_mapper,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    cfg = vllm_config.model_config.hf_config
    if not 0 <= layer < cfg.num_hidden_layers:
        raise ValueError("--layer must select a backbone layer, not a draft layer")
    files = checkpoint_files(
        model_dir,
        layer,
        cfg.n_routed_experts,
        vision_bias=getattr(cfg, "vision_n_layers", 0) > 0,
    )

    class LayerCheckpoint(DeepseekV4Model):
        def __init__(self):
            # Reuse the model loader without allocating attention or other layers.
            torch.nn.Module.__init__(self)
            self.config = cfg
            self.quant_config = vllm_config.quant_config
            self.use_sequence_parallel = False
            self.start_layer, self.end_layer = 0, 1
            holder = torch.nn.Module()
            holder.ffn = DeepseekV4MoE(
                vllm_config, prefix=f"model.layers.{layer}.ffn", reduce_results=True
            )
            self.layers = torch.nn.ModuleList([holder])

    mapper = _make_deepseek_v4_weights_mapper(
        cfg.expert_dtype, _linear_scale_param_name(vllm_config, cfg.expert_dtype)
    )

    def tensors():
        for shard, names in files.items():
            with safe_open(shard, framework="pt", device="cpu") as f:
                for name in names:
                    yield name, f.get_tensor(name)

    mapped_prefix = f"model.layers.{layer}."
    weights = (
        ("layers.0." + name.removeprefix(mapped_prefix), tensor)
        for name, tensor in mapper.apply(tensors())
    )
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        device,
    ):
        holder = LayerCheckpoint()
        required = set(dict(holder.named_parameters()))
        loaded = holder.load_weights(weights)
        if required - loaded:
            raise ValueError(f"Parameters not loaded: {sorted(required - loaded)}")
        moe = holder.layers[0].ffn
        routed = moe.experts.routed_experts
        raw = {}
        if keep_raw_experts:
            for name in (
                "w13_weight",
                "w13_weight_scale",
                "w2_weight",
                "w2_weight_scale",
            ):
                raw[name] = getattr(routed, name).detach().clone()
        process_weights_after_loading(moe, vllm_config.model_config, device)
        moe.eval()
    return LoadedReference(
        moe, routed, raw, sorted(n for ns in files.values() for n in ns)
    )


def reference_metadata(reference: LoadedReference) -> dict:
    """Record selected kernels and physical layouts, not inferred log defaults."""
    layers = {}
    for name, module in reference.moe.named_modules():
        quant = getattr(module, "quant_method", None)
        if quant is None:
            continue
        entry = {"quant_method": type(quant).__name__}
        for attr in ("kernel", "experts_cls"):
            value = getattr(quant, attr, None)
            if value is not None:
                entry[attr] = (
                    value.__name__ if isinstance(value, type) else type(value).__name__
                )
        entry["parameters"] = {
            key: {"shape": list(p.shape), "dtype": str(p.dtype)}
            for key, p in module.named_parameters(recurse=False)
        }
        layers[name] = entry
    return layers


def error_metrics(actual, expected, relative_floor: float, atol, rtol) -> dict:
    """Use RMS-scaled L2 tolerance; max-abs remains an independent diagnostic."""
    import torch

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("Candidate output shape/dtype does not match the reference")
    a, b = actual.float(), expected.float()
    delta = a - b
    finite = bool(torch.isfinite(a).all() & torch.isfinite(b).all())
    rmse = torch.linalg.vector_norm(delta) / math.sqrt(delta.numel())
    scale = (torch.linalg.vector_norm(b) / math.sqrt(b.numel())).clamp_min(
        relative_floor
    )
    finite = finite and bool(torch.isfinite(rmse) & torch.isfinite(scale))
    return {
        "finite": finite,
        "max_abs": delta.abs().max().item() if finite else None,
        "rel_l2": (rmse / scale).item() if finite else None,
        "rmse": rmse.item() if finite else None,
        "reference_rms_floor": scale.item() if finite else None,
        "close": finite and bool(rmse <= atol + rtol * scale)
        if atol is not None
        else None,
    }


def capture(call, x, config):
    import torch

    from vllm.distributed import graph_capture
    from vllm.forward_context import set_forward_context

    graph = torch.cuda.CUDAGraph()
    with (
        graph_capture(x.device) as context,
        set_forward_context(None, config, num_tokens=x.shape[0]),
        torch.cuda.graph(graph, stream=context.stream),
    ):
        output = call(x)
    torch.cuda.current_stream().wait_stream(context.stream)
    torch.accelerator.synchronize()
    return graph, output


def cold_times(graph, flush, iterations: int, cpu_group) -> list[float]:
    import torch
    import torch.distributed as dist

    samples = []
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(iterations):
        dist.barrier(group=cpu_group)
        flush.zero_()
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000)
    return samples


def timing_summary(samples: list[float]) -> dict:
    ordered = sorted(samples)
    return {
        "median_us": statistics.median(samples),
        "p95_us": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "min_us": ordered[0],
        "max_us": ordered[-1],
        "samples_us": samples,
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--layer", type=int, default=3)
    p.add_argument("--rows", type=int, nargs="+", default=DEFAULT_ROWS)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference-only", action="store_true")
    mode.add_argument(
        "--candidate", help="Importable module:factory; never defaults to stock"
    )
    p.add_argument("--atol", type=float)
    p.add_argument("--rtol", type=float)
    p.add_argument(
        "--relative-floor",
        type=float,
        default=1e-6,
        help="Floor on reference RMS in the tensor relative-L2 metric",
    )
    p.add_argument("--reference-repeats", type=int, default=3)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261029)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if any(m < 1 or m > 48 for m in args.rows) or len(set(args.rows)) != len(args.rows):
        p.error("--rows must contain distinct counts in 1..48")
    if args.reference_repeats < 2:
        p.error("--reference-repeats must be at least two to measure the noise floor")
    if args.iterations < 1 or args.warmup < 1:
        p.error("--iterations and --warmup must be positive")
    if not math.isfinite(args.relative_floor) or args.relative_floor <= 0:
        p.error("--relative-floor must be finite and positive")
    if args.candidate and (args.atol is None or args.rtol is None):
        p.error("Compare mode requires explicit --atol and --rtol")
    for tolerance in (args.atol, args.rtol):
        if tolerance is not None and (not math.isfinite(tolerance) or tolerance < 0):
            p.error("Tolerances must be finite and nonnegative")
    if args.output.exists():
        p.error("--output already exists; use a new result path")
    return args


def main():
    args = parse_args()
    # vLLM's registry subprocess must also resolve the pinned installed package.
    os.environ["PYTHONSAFEPATH"] = "1"
    import torch
    import torch.distributed as dist

    import vllm
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        get_tp_group,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.engine.arg_utils import EngineArgs
    from vllm.forward_context import set_forward_context
    from vllm.v1.worker.workspace import init_workspace_manager, lock_workspace

    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 4:
        raise ValueError("This harness requires torchrun --nproc-per-node=4")
    torch.accelerator.set_device_index(local_rank)
    device = torch.device("cuda", local_rank)
    props = torch.cuda.get_device_properties(device)
    if torch.cuda.get_device_capability(device) != (9, 0) or "H200" not in props.name:
        raise ValueError("This harness requires H200/SM90; local SM89 is not a result")
    config = EngineArgs(
        model=str(args.model),
        tensor_parallel_size=4,
        distributed_executor_backend="external_launcher",
        language_model_only=True,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        moe_backend="humming",
        max_model_len=4096,
        load_format="safetensors",
    ).create_engine_config()
    cfg = config.model_config.hf_config
    actual = (
        cfg.hidden_size,
        cfg.n_routed_experts,
        cfg.num_experts_per_tok,
        cfg.moe_intermediate_size,
        cfg.n_shared_experts,
        cfg.expert_dtype,
    )
    if actual != (5120, 384, 6, 2304, 1, "fp4"):
        raise ValueError(f"Unsupported checkpoint dimensions/format: {actual}")

    with torch.inference_mode(), set_current_vllm_config(config):
        init_distributed_environment(world_size=4, rank=rank, local_rank=local_rank)
        initialize_model_parallel(tensor_model_parallel_size=4)
        init_workspace_manager(device)
        group = get_tp_group().cpu_group
        reference = load_reference(
            args.model,
            args.layer,
            config,
            device,
            keep_raw_experts=bool(args.candidate),
        )
        candidate = None
        if args.candidate:
            module, factory = args.candidate.split(":", 1)
            candidate = getattr(importlib.import_module(module), factory)(
                reference, config, max(args.rows)
            )
            if not callable(candidate) or candidate is reference.moe:
                raise ValueError("Factory must return a distinct candidate callable")
        l2_bytes = props.L2_cache_size
        flush = torch.empty(
            max(2 * l2_bytes, 128 * 1024**2), device=device, dtype=torch.uint8
        )
        generator = torch.Generator(device=device).manual_seed(args.seed)
        largest = torch.randn(
            max(args.rows),
            5120,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        text_ids = torch.zeros(max(args.rows), device=device, dtype=torch.int64)

        def stock(x):
            return reference.moe(x, text_ids[: x.shape[0]])

        calls = {"reference": stock}
        if candidate is not None:
            calls["candidate"] = candidate
        for rows in sorted(args.rows, reverse=True):
            for call in calls.values():
                for _ in range(args.warmup):
                    with set_forward_context(None, config, num_tokens=rows):
                        call(largest[:rows])
        torch.accelerator.synchronize()
        lock_workspace()
        if type(reference.routed.quant_method).__name__ != "Mxfp4MoEMethod":
            raise ValueError("Stock reference did not select MXFP4")
        if (
            reference.routed.quant_method.experts_cls.__name__
            != "HummingIndexedExperts"
        ):
            raise ValueError("Stock reference did not select HummingIndexedExperts")
        metadata: list[Any] = [None] * 4
        dist.all_gather_object(
            metadata,
            {
                "rank": rank,
                "device": props.name,
                "kernels": reference_metadata(reference),
            },
            group=group,
        )
        results = []
        passed = True
        for rows in args.rows:
            x = largest[:rows].clone()
            graphs = {name: capture(call, x, config) for name, call in calls.items()}
            checks, noise_checks, cases = [], [], []
            for trial in range(3):
                x.copy_(
                    torch.randn(
                        x.shape, device=device, dtype=x.dtype, generator=generator
                    )
                )
                input_copy = x.clone()
                with set_forward_context(None, config, num_tokens=rows):
                    eager = stock(x).clone()
                ref_graph, ref_output = graphs["reference"]
                repeats = []
                for _ in range(args.reference_repeats):
                    ref_graph.replay()
                    repeats.append(ref_output.clone())
                for i, output in enumerate(repeats):
                    for j in range(i):
                        metrics = error_metrics(
                            output, repeats[j], args.relative_floor, None, None
                        )
                        noise_checks.append({"trial": trial, "pair": [j, i], **metrics})
                        passed &= metrics["finite"]
                eager_metrics = error_metrics(
                    eager, repeats[0], args.relative_floor, None, None
                )
                checks.append(
                    {"path": "reference_eager", "trial": trial, **eager_metrics}
                )
                passed &= eager_metrics["finite"] and torch.equal(x, input_copy)
                cases.append((input_copy, repeats[0]))
            # Calibrate from stock only, never from the candidate's errors.
            spread = max(m["rel_l2"] or 0.0 for m in noise_checks)
            effective_rtol = max(args.rtol or 0.0, 3 * spread)
            for trial, (input_copy, expected) in enumerate(cases):
                for name, (graph, output) in graphs.items():
                    x.copy_(input_copy)
                    graph.replay()
                    metrics = error_metrics(
                        output, expected, args.relative_floor, args.atol, effective_rtol
                    )
                    metrics["input_unchanged"] = torch.equal(x, input_copy)
                    checks.append({"path": name, "trial": trial, **metrics})
                    passed &= metrics["finite"] and metrics["input_unchanged"]
                    if candidate is not None:
                        passed &= metrics["close"]
            x.copy_(input_copy)
            times = {
                name: cold_times(graph, flush, args.iterations, group)
                for name, (graph, _) in graphs.items()
            }
            local = {
                "rank": rank,
                "checks": checks,
                "times": times,
                "reference_noise": noise_checks,
                "reference_rel_l2_spread": spread,
                "effective_rtol": effective_rtol,
            }
            gathered: list[Any] = [None] * 4
            dist.all_gather_object(gathered, local, group=group)
            summary = {}
            for name in calls:
                slowest = [
                    max(item["times"][name][i] for item in gathered)
                    for i in range(args.iterations)
                ]
                summary[name] = timing_summary(slowest)
            results.append(
                {"rows": rows, "ranks": gathered, "slowest_rank_per_sample": summary}
            )
            if rank == 0:
                print(json.dumps({"rows": rows, "timings": summary}), flush=True)
            del graphs
        flags = torch.tensor([int(passed)], dtype=torch.int32)
        dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=group)
        passed = bool(flags.item())
        if rank == 0:
            report = {
                "status": ("OUTPUT_COMPARE_PASS" if passed else "OUTPUT_COMPARE_FAIL")
                if candidate is not None
                else ("REFERENCE_ONLY" if passed else "REFERENCE_ONLY_FAIL"),
                "checks_passed": passed,
                "routing_ids_checked": False,
                "boundary": "normalized FFN input -> MoE + TP all-reduce; excludes mHC",
                "model": str(args.model.resolve()),
                "config_sha256": hashlib.sha256(
                    (args.model / "config.json").read_bytes()
                ).hexdigest(),
                "index_sha256": hashlib.sha256(
                    (args.model / "model.safetensors.index.json").read_bytes()
                ).hexdigest(),
                "harness_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "layer": args.layer,
                "checkpoint_tensor_count": len(reference.checkpoint_keys),
                "device": props.name,
                "torch": torch.__version__,
                "vllm": vllm.__version__,
                "vllm_source": vllm.__file__,
                "iterations": args.iterations,
                "warmup": args.warmup,
                "l2_bytes": l2_bytes,
                "flush_bytes": flush.numel(),
                "seed": args.seed,
                "atol": args.atol,
                "rtol": args.rtol,
                "relative_floor": args.relative_floor,
                "reference_repeats": args.reference_repeats,
                "noise_multiplier": 3,
                "comparison": (
                    "RMSE(error) <= atol + effective_rtol * max(RMS(ref), floor)"
                ),
                "candidate": args.candidate,
                "reference_kernels": metadata,
                "results": results,
            }
            with args.output.open("x") as f:
                json.dump(report, f, indent=2, allow_nan=False)
            print(f"MOE_LAYER_CHECK {report['status']}", flush=True)
        dist.barrier(group=group)
        dist.destroy_process_group()
        if not passed:
            raise RuntimeError(
                "Nonfinite output, mutated input, or comparison mismatch"
            )


if __name__ == "__main__":
    main()
