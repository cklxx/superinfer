# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reduced dummy-weight DSv4.1 gate for the DSpark post-forward graph (1xH200).

Real generation with the pinned serve arguments that matter for the captured
path (max_num_seqs=16, CUDA graphs, k5 synthetic acceptance). The primary
oracle is the in-process A/B (``--ab-steps``): graph replays against the stock
path from one snapshot. Cross-process ID differences are reported, not
asserted, because the pinned kernels are not run-to-run deterministic.
"""

import argparse
import hashlib
import json
from pathlib import Path

PROMPT_LENGTHS = (96, 160, 224)


def capture_stats(worker):
    graph = getattr(worker.model_runner, "dspark_post_forward_graph", None)
    return {
        "enabled": graph is not None,
        "replays": graph.replay_count if graph is not None else 0,
        "prepare_next": getattr(graph, "prepare_next", False),
        "prepared_steps": getattr(graph, "prepared_steps", 0),
        "fallbacks": dict(getattr(graph, "fallbacks", {})),
    }


def enable_ab(worker, steps):
    graph = getattr(worker.model_runner, "dspark_post_forward_graph", None)
    if graph is not None:
        graph.ab_steps = steps


def ab_report(worker):
    graph = getattr(worker.model_runner, "dspark_post_forward_graph", None)
    return graph.ab_report() if graph is not None else None


def weights(worker):
    """Fingerprint (not cryptographic) of every target and draft parameter."""
    import torch

    runner = worker.model_runner
    rows, sums = [], []
    zero = torch.zeros((), dtype=torch.int64, device=runner.device)
    total = 0
    meta_params = []
    for prefix, model in (("target", runner.model), ("draft", runner.speculator.model)):
        for name, param in model.named_parameters():
            if not param.is_cuda or param.numel() == 0:
                # Meta (never materialized) or empty: nothing to fingerprint.
                meta_params.append(
                    f"{prefix}.{name}:{param.device}:{list(param.shape)}"
                )
                continue
            data = param.detach().contiguous().view(-1).view(torch.uint8)
            total += data.numel()
            parts = []
            for chunk in data.split(1 << 28):
                weight = torch.arange(chunk.numel(), device=chunk.device) % 251 + 1
                values = chunk.to(torch.int64)
                parts.append(torch.stack([values.sum(), (values * weight).sum()]))
                zero += (chunk == 0).sum()
            rows.append((f"{prefix}.{name}", str(param.dtype), list(param.shape)))
            sums.append(torch.stack(parts).sum(0))
    digest = hashlib.sha256()
    zero_params = []
    for row, (plain, weighted) in zip(rows, torch.stack(sums).tolist(), strict=True):
        digest.update(json.dumps([*row, plain, weighted]).encode())
        if plain == 0:
            zero_params.append(row[0])
    return {
        "fingerprint": digest.hexdigest(),
        "bytes": total,
        "zero_bytes": int(zero),
        "num_params": len(rows),
        "num_zero_params": len(zero_params),
        "zero_param_examples": zero_params[:8],
        "num_meta_params": len(meta_params),
        "meta_params": meta_params,
    }


def fill_scales(worker, log2):
    """Kit fixture: the dummy loader leaves integer/e8m0 scales zero, so every FP8
    linear outputs ~0. Fill each non-routed weight scale with one constant 2**log2
    (layout-invariant, so repacked views stay consistent). Routed experts stay zero.
    """
    import torch

    runner = worker.model_runner
    filled, skipped = 0, []
    byte = 127 + log2  # e8m0: value 2**(byte - 127)
    for prefix, model in (("target", runner.model), ("draft", runner.speculator.model)):
        for name, param in model.named_parameters():
            leaf = name.rsplit(".", 1)[-1]
            if "weight_scale" not in leaf or leaf.startswith(("w13_", "w2_")):
                continue
            data = param.data
            if not param.is_cuda:
                skipped.append(f"{prefix}.{name}:{param.device}")
            elif data.dtype == torch.uint8 or "e8m0" in str(data.dtype):
                data.view(torch.uint8).fill_(byte)
            elif data.dtype == torch.int32:  # four packed e8m0 bytes
                data.fill_(byte * 0x01010101)
            elif data.is_floating_point():
                data.fill_(2.0**log2)
            else:
                skipped.append(f"{prefix}.{name}:{data.dtype}")
                continue
            filled += 1
    return {"filled": filled, "log2": log2, "skipped": skipped}


def install_slot_recorder(worker):
    """Record request-state slots of every sampled step (host array, no sync)."""
    runner = worker.model_runner
    slots: set[int] = set()
    sample_tokens = runner.sample_tokens

    def recording(*args, **kwargs):
        state = runner.execute_model_state
        if state is not None:
            slots.update(int(i) for i in state.input_batch.idx_mapping_np)
        return sample_tokens(*args, **kwargs)

    runner.sample_tokens = recording
    worker._si_slots = slots


def cuda_profiler(worker, start):
    """Bracket the timed section for `nsys --capture-range=cudaProfilerApi`."""
    import torch

    if start:
        torch.cuda.cudart().cudaProfilerStart()
    else:
        torch.cuda.cudart().cudaProfilerStop()


def install_router_check(worker):
    """Finite, non-constant router logits on eager forwards; replays skip hooks."""
    import torch

    flags = torch.ones(2, dtype=torch.bool, device=worker.model_runner.device)
    calls = [0]

    def hook(module, args, output):
        if torch.cuda.is_current_stream_capturing():
            return
        logits = output[0] if isinstance(output, tuple) else output
        if logits.numel() == 0:
            return
        logits = logits.float()
        flags.logical_and_(
            torch.stack([torch.isfinite(logits).all(), logits.std() > 0])
        )
        calls[0] += 1

    runner = worker.model_runner
    for model in (runner.model, runner.speculator.model):
        for name, module in model.named_modules():
            if name.endswith(".gate") and type(module).__name__ == "GateLinear":
                module.register_forward_hook(hook)
    worker._si_router = (flags, calls)


def router_report(worker):
    flags, calls = worker._si_router
    finite, varied = flags.tolist()
    return {"calls": calls[0], "finite": finite, "non_constant": varied}


def finite_snapshot(worker):
    """NaN/inf counts of retained post-generation buffers only (not every step)."""
    runner = worker.model_runner
    spec = runner.speculator
    graph = getattr(runner, "dspark_post_forward_graph", None)
    tensors = {
        "draft_logits": spec.draft_logits,
        "draft_hidden_states": spec.hidden_states,
        "target_mtp_hidden": runner.model.get_mtp_target_hidden_states(),
        "graph_hidden": getattr(graph, "hidden", None),
        "graph_drafter_hidden": getattr(graph, "drafter_hidden", None),
    }

    # Stock code leaves NaN in draft_logits rows of slots no request used, so
    # draft_logits is judged per used slot; other buffers as a whole.
    # -inf is a legitimate masked logit; NaN and +inf are not.
    def counts(t):
        return {
            "nan": int(t.isnan().sum()),
            "posinf": int((t == float("inf")).sum()),
            "neginf": int((t == float("-inf")).sum()),
            "total": t.numel(),
        }

    slots = sorted(worker._si_slots)
    report = {"used_slots": slots}
    for name, t in tensors.items():
        if t is None or not t.is_floating_point():
            continue
        t = t.float()
        if name == "draft_logits":
            report["draft_logits_nan_per_slot"] = [int(row.isnan().sum()) for row in t]
            report[name] = counts(t[slots])
        else:
            report[name] = counts(t)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="reduced config directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--ab-steps", type=int, default=0, help="A/B replays per request"
    )
    parser.add_argument("--compare", type=Path, help="report ID deltas vs this run")
    parser.add_argument(
        "--timing-tokens",
        type=int,
        default=0,
        help="after the checks, time decode steps of requests this long",
    )
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument(
        "--scale-log2", type=int, default=-7, help="non-routed FP8 weight scale"
    )
    args = parser.parse_args()

    import numpy as np

    import vllm.envs as envs
    from vllm import LLM, SamplingParams

    # The stock image has no such flag.
    enabled = getattr(envs, "VLLM_DSPARK_POST_FORWARD_GRAPH", False)
    llm = LLM(
        model=args.config,
        load_format="dummy",
        skip_tokenizer_init=True,
        language_model_only=True,
        dtype="bfloat16",
        seed=42,
        max_model_len=2048,
        max_num_seqs=16,
        max_num_batched_tokens=4096,
        max_cudagraph_capture_size=64,
        kv_cache_memory_bytes=2 * 1024**3,
        per_request_spec_decode_metrics="detailed",
        speculative_config={
            "method": "dspark",
            "model": args.config,
            "num_speculative_tokens": 5,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "synthetic",
            "synthetic_acceptance_length": 3.51,
            "enable_adaptive_verification": False,
        },
    )
    scales = llm.collective_rpc(fill_scales, args=(args.scale_log2,))[0]
    print(f"SCALES (fixture, routed experts left zero): {json.dumps(scales)}")
    weight_info = llm.collective_rpc(weights)[0]
    print(f"WEIGHTS: {json.dumps(weight_info)}")
    llm.collective_rpc(install_router_check)
    llm.collective_rpc(install_slot_recorder)
    rng = np.random.default_rng(1234)
    prompts = [rng.integers(1000, 128000, n).tolist() for n in PROMPT_LENGTHS]

    def params(i, max_tokens=128):
        return SamplingParams(
            temperature=1.0,
            seed=42 + i,
            max_tokens=max_tokens,
            ignore_eos=True,
            detokenize=False,
        )

    results = []
    for i, prompt in enumerate(prompts):
        if args.ab_steps:
            assert enabled, "--ab-steps requires the capture flag"
            llm.collective_rpc(enable_ab, args=(args.ab_steps,))
        batch = [{"prompt_token_ids": prompt}]
        sampling = [params(i)]
        if i == 1:
            # A one-token companion takes the first request slot and finishes,
            # leaving the measured request alone in a nonzero slot.
            batch.insert(0, {"prompt_token_ids": prompts[0][:32]})
            sampling.insert(0, params(100, max_tokens=1))
        output = llm.generate(batch, sampling, use_tqdm=False)[-1].outputs[0]
        ids = list(output.token_ids)
        metrics = output.spec_decode_metrics.to_dict()
        print(
            f"TOKENS request {i}: {len(set(ids))} distinct, first {ids[:12]}, "
            f"accepted {metrics['num_accepted_draft_tokens']}"
        )
        results.append(
            {"prompt_token_ids": prompt, "token_ids": ids, "acceptance": metrics}
        )
    # Diagnostics first, so a blocked run still reports why.
    router = llm.collective_rpc(router_report)[0]
    finite = llm.collective_rpc(finite_snapshot)[0]
    stats = llm.collective_rpc(capture_stats)[0]
    print(f"ROUTER: {router}")
    print(f"FINITE (post-generation buffers): {finite}")
    for i, r in enumerate(results):
        ids = r["token_ids"]
        assert len(ids) == 128, len(ids)
        assert len(set(ids)) >= 8, f"request {i}: near-constant output {set(ids)}"
        assert r["acceptance"]["num_accepted_draft_tokens"] > 0
    assert len({tuple(r["token_ids"]) for r in results}) == len(results)
    assert router["calls"] > 0 and router["finite"] and router["non_constant"]
    bad = {
        n: c
        for n, c in finite.items()
        if isinstance(c, dict) and (c["nan"] or c["posinf"])
    }
    assert finite["used_slots"], "no sampled slots recorded"
    assert not bad, f"NaN/+inf in post-generation buffers: {bad}"
    print("BASELINE-READY: generation varies by token, acceptance > 0, finite checks")
    if enabled:
        print(f"CAPTURE-ATTEMPTED: helper enabled={stats['enabled']}")
        assert stats["enabled"], "flag set but helper not created (gate rejected)"
        assert stats["replays"] > 0, "helper enabled but never replayed"
        print(
            f"PREPARED: next-step preparation {stats['prepare_next']}, "
            f"{stats['prepared_steps']} prepared steps of {stats['replays']} replays, "
            f"stock steps by reason {stats['fallbacks']}"
        )
    timing = None
    if args.timing_tokens:
        # Per-step decode time: (long - one-token wall) / spec steps. Same
        # synthetic acceptance and seeds, so flag on and off take the same steps.
        import statistics
        import time

        def wall(prompt, i, max_tokens):
            start = time.perf_counter()
            out = llm.generate(
                [{"prompt_token_ids": prompt}],
                params(200 + i, max_tokens=max_tokens),
                use_tqdm=False,
            )[0].outputs[0]
            return time.perf_counter() - start, out

        replays_before = llm.collective_rpc(capture_stats)[0]["replays"]
        llm.collective_rpc(cuda_profiler, args=(True,))
        step_ms = []
        for _ in range(args.timing_repeats):
            for i, prompt in enumerate(prompts):
                short, _ = wall(prompt, i, 1)
                long, out = wall(prompt, i, args.timing_tokens)
                steps = out.spec_decode_metrics.to_dict()["num_spec_steps"]
                step_ms.append((long - short) * 1e3 / steps)
        llm.collective_rpc(cuda_profiler, args=(False,))
        replays = llm.collective_rpc(capture_stats)[0]["replays"] - replays_before
        timing = {
            "step_ms": step_ms,
            "median_step_ms": statistics.median(step_ms),
            "replays_during_timing": replays,
        }
        print(
            f"TIMING (wall, flag {'on' if enabled else 'off'}): median decode step "
            f"{timing['median_step_ms']:.3f} ms over {len(step_ms)} requests; "
            f"min {min(step_ms):.3f} max {max(step_ms):.3f}; replays {replays}"
        )
        if args.ab_steps:
            llm.collective_rpc(enable_ab, args=(args.ab_steps,))
            llm.generate(
                [{"prompt_token_ids": prompts[0]}], params(300), use_tqdm=False
            )
    ab = llm.collective_rpc(ab_report)[0] if args.ab_steps else None
    if ab is not None:
        steps = ab["steps"]
        expected = (3 + bool(args.timing_tokens)) * args.ab_steps
        assert len(steps) == expected, f"only {len(steps)} of {expected} A/B steps ran"
        for i, step in enumerate(steps):
            assert "outputs" not in step["noise"], (
                f"A/B step {i}: stock is noisy in {step['noise']}"
            )
            assert "outputs" not in step["graph"], f"A/B step {i}: outputs differ"
            beyond = sorted(set(step["graph"]) - set(step["noise"]))
            assert not beyond, (
                f"A/B step {i}: graph state differs beyond noise {beyond}"
            )
        if stats["prepare_next"]:
            assert ab["prep"], "no prepared step ran the prep A/B"
            for i, differ in enumerate(ab["prep"]):
                assert not differ, f"prep A/B step {i}: inputs differ {differ}"
            print(
                f"PREP-PASS: {len(ab['prep'])} prepared steps match stock preparation"
            )
        noise = sorted({name for step in steps for name in step["noise"]})
        print(
            f"CAPTURE-PASS: {len(steps)} replays match the stock path in outputs and "
            f"{ab['num_storages']} storages ({ab['state_bytes']} bytes); "
            f"stock-repeat noise {noise}; replays {stats['replays']}"
        )
    if ab is not None and ab["timing"]:
        import statistics

        region = {
            key: statistics.median(t[key] for t in ab["timing"])
            for key in ab["timing"][0]
        }
        print(
            f"REGION (median of {len(ab['timing'])} A/B steps, same inputs, after "
            f"a restore): {json.dumps(region)}"
        )
    record = {
        "enabled": enabled,
        "timing": timing,
        "scales": scales,
        "weights": weight_info,
        "router": router,
        "finite": finite,
        "capture_stats": stats,
        "ab": ab,
        "results": results,
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    if args.compare:
        reference = json.loads(args.compare.read_text())
        same = reference["weights"]["fingerprint"] == weight_info["fingerprint"]
        print(f"WEIGHTS-IDENTICAL vs {args.compare.name}: {same}")
        assert same, "weight fingerprints differ; runs are not comparable"
        for i, (a, b) in enumerate(zip(reference["results"], results, strict=True)):
            assert a["prompt_token_ids"] == b["prompt_token_ids"]
            diff = sum(x != y for x, y in zip(a["token_ids"], b["token_ids"]))
            first = next(
                (
                    j
                    for j, (x, y) in enumerate(zip(a["token_ids"], b["token_ids"]))
                    if x != y
                ),
                None,
            )
            print(
                f"IDS vs {args.compare.name} request {i}: {diff}/128 differ, "
                f"first at {first}; acceptance equal "
                f"{a['acceptance'] == b['acceptance']}"
            )


if __name__ == "__main__":
    main()
