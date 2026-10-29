# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Black-box on/off and in-process A/B gate for the DSpark post-forward graph."""

import argparse
import json
import os
from pathlib import Path


def capture_stats(worker):
    graph = worker.model_runner.dspark_post_forward_graph
    if graph is None:
        return {"replays": 0}
    return {
        "replays": graph.replay_count,
        "prepared_steps": graph.prepared_steps,
        "fallbacks": dict(graph.fallbacks),
    }


def enable_ab(worker, steps):
    graph = worker.model_runner.dspark_post_forward_graph
    if graph is not None:
        graph.ab_steps = steps


def ab_report(worker):
    graph = worker.model_runner.dspark_post_forward_graph
    return graph.ab_report() if graph is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--mode", choices=("block", "synthetic"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--draft-attention", choices=("flash", "triton"))
    parser.add_argument(
        "--target-graph",
        action="store_true",
        help="run the target forward as a FULL decode CUDA graph",
    )
    parser.add_argument(
        "--prepare-next",
        action="store_true",
        help="SUPERINFER_DSPARK_PREPARE_NEXT=1 (needs --target-graph)",
    )
    parser.add_argument(
        "--ab-steps",
        type=int,
        default=0,
        help="compare this many replays with the stock path in-process",
    )
    args = parser.parse_args()
    assert args.target_graph or not args.prepare_next
    os.environ["SUPERINFER_DSPARK_PREPARE_NEXT"] = "1" if args.prepare_next else "0"

    import vllm.envs as envs
    from vllm import LLM, SamplingParams

    enabled = envs.VLLM_DSPARK_POST_FORWARD_GRAPH
    speculative = {
        "method": "dspark",
        "model": args.draft,
        "num_speculative_tokens": 5,
        "draft_sample_method": "probabilistic"
        if args.mode == "synthetic"
        else "greedy",
        "rejection_sample_method": args.mode,
        "enable_adaptive_verification": False,
    }
    if args.draft_attention == "triton":
        speculative["attention_backend"] = "TRITON_ATTN"
    if args.mode == "synthetic":
        speculative["synthetic_acceptance_length"] = 3.51
    llm = LLM(
        model=args.target,
        speculative_config=speculative,
        dtype="bfloat16",
        max_model_len=1024,
        max_num_seqs=1,
        max_num_batched_tokens=256,
        gpu_memory_utilization=0.75,
        kv_cache_memory_bytes=512 * 1024**2,
        enforce_eager=not args.target_graph,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [6],
        }
        if args.target_graph
        else None,
        per_request_spec_decode_metrics="detailed",
        seed=42,
    )
    prompts = [
        "Write a Python function that returns the first n Fibonacci numbers.",
        "Explain why the sum of two even integers is even.",
        "Write a Python function to merge two sorted lists without sorting again.",
    ]
    if args.ab_steps:
        assert enabled, "--ab-steps requires the capture flag"
        llm.collective_rpc(enable_ab, args=(args.ab_steps,))
    tokenizer = llm.get_tokenizer()
    results = []
    for index, prompt in enumerate(prompts):
        token_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        output = llm.generate(
            [{"prompt_token_ids": token_ids}],
            SamplingParams(
                temperature=1.0 if args.mode == "synthetic" else 0,
                seed=42 + index,
                max_tokens=128,
                ignore_eos=True,
            ),
            use_tqdm=False,
        )[0].outputs[0]
        assert len(output.token_ids) == 128
        assert output.spec_decode_metrics is not None
        metrics = output.spec_decode_metrics.to_dict()
        assert metrics["num_accepted_draft_tokens"] > 0
        results.append(
            {
                "prompt_token_ids": token_ids,
                "token_ids": list(output.token_ids),
                "acceptance": metrics,
            }
        )
    stats = llm.collective_rpc(capture_stats)
    if enabled:
        assert stats[0]["replays"] > 0, "Capture flag fell back to the stock path"
        if args.prepare_next:
            assert stats[0]["prepared_steps"] > 0, "No step used prepared inputs"
    else:
        assert stats[0]["replays"] == 0
    ab = llm.collective_rpc(ab_report)[0] if args.ab_steps else None
    if ab is not None:
        steps = ab["steps"]
        for i, step in enumerate(steps):
            assert "outputs" not in step["noise"], (
                f"A/B step {i}: stock is noisy in {step['noise']}"
            )
            assert "outputs" not in step["graph"], f"A/B step {i}: outputs differ"
            beyond = sorted(set(step["graph"]) - set(step["noise"]))
            assert not beyond, (
                f"A/B step {i}: graph state differs beyond noise {beyond}"
            )
        if args.prepare_next:
            assert ab["prep"], "no prepared step ran the prep A/B"
            for i, differ in enumerate(ab["prep"]):
                assert not differ, f"prep A/B step {i}: prepared inputs differ {differ}"
            print(f"PREP A/B PASS: {len(ab['prep'])} prepared steps match stock prep")
        timing = ab["timing"]
        region = {k: sorted(t[k] for t in timing)[len(timing) // 2] for k in timing[0]}
        print(f"REGION (median of {len(timing)} A/B steps): {region}")
        assert len(steps) == args.ab_steps, f"only {len(steps)} A/B steps ran"
        noise = sorted({name for step in steps for name in step["noise"]})
        print(
            f"A/B PASS: {len(steps)} replays match the stock path in outputs and "
            f"{ab['num_storages']} state storages; stock-repeat noise {noise}; "
            f"excluded {ab['excluded']}"
        )
    record = {
        "enabled": enabled,
        "draft_attention": args.draft_attention,
        "target_graph": args.target_graph,
        "prepare_next": args.prepare_next,
        "ab": ab,
        "target": args.target,
        "draft": args.draft,
        "mode": args.mode,
        "capture_stats": stats,
        "results": results,
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    if args.compare:
        reference = json.loads(args.compare.read_text())
        assert reference["enabled"] is False and enabled
        for key in ("target", "draft", "mode", "draft_attention", "target_graph"):
            assert reference[key] == record[key], key
        for i, (expected, actual) in enumerate(
            zip(reference["results"], results, strict=True)
        ):
            assert expected == actual, f"Request {i}: IDs or acceptance differ"
        print(f"PASS: {args.mode} IDs and detailed acceptance match; {stats}")
    else:
        print(f"Recorded {args.mode} reference; {stats}")


if __name__ == "__main__":
    main()
