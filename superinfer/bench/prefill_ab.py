# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill latency A/B driver: `vllm bench latency` at output length 1, plus one
profiled iteration in the same process.

It uses the same LLM, dummy prompt and SamplingParams as
vllm/benchmarks/latency.py, prefix caching off. After the timed iterations,
`--profile` runs one more under `llm.start_profile()` (use
`--profiler-config '{"profiler":"cuda"}'` under nsys
`--capture-range=cudaProfilerApi`), so a side needs one model load, not two.

`--expect` fails loud unless every rank's target attention layers took the flags:
off = no back-half layers, layer = SUPERINFER_ATTN_LAYER layers present,
back_half = back-half layers without layer kernels, any = no check.
"""

import argparse
import json
import sys
import time

import numpy as np

from vllm import LLM, SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.inputs import TokensPrompt


def counts(model) -> dict[str, int]:
    attn = [m for m in model.modules() if hasattr(m, "use_back_half")]
    return {
        "attn_layers": len(attn),
        "back_half": sum(bool(m.use_back_half) for m in attn),
        "layer_kernel": sum(bool(getattr(m, "use_layer_kernel", False)) for m in attn),
    }


def flag_state(worker) -> dict[str, int]:
    """Target model counts; the draft's are reported but not checked."""
    state = counts(worker.model_runner.model)
    spec = getattr(worker.model_runner, "speculator", None)
    if spec is not None and getattr(spec, "model", None) is not None:
        state.update({f"draft_{k}": v for k, v in counts(spec.model).items()})
    return state


def check(states: list[dict[str, int]], expect: str) -> bool:
    ok = {
        "off": lambda s: s["back_half"] == 0 and s["layer_kernel"] == 0,
        "layer": lambda s: s["layer_kernel"] > 0 and s["back_half"] == s["attn_layers"],
        "back_half": lambda s: s["layer_kernel"] == 0
        and s["back_half"] == s["attn_layers"] > 0,
        "any": lambda s: True,
    }[expect]
    return all(ok(s) for s in states)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-len", type=int, default=4096)
    parser.add_argument("--output-len", type=int, default=1)
    parser.add_argument("--num-iters-warmup", type=int, default=3)
    parser.add_argument("--num-iters", type=int, default=10)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output-json")
    parser.add_argument(
        "--expect", choices=("off", "layer", "back_half", "any"), required=True
    )
    parser = EngineArgs.add_cli_args(parser)
    parser.set_defaults(enable_prefix_caching=False)
    args = parser.parse_args()

    llm = LLM.from_engine_args(EngineArgs.from_cli_args(args))
    states = llm.collective_rpc(flag_state)
    print(f"FLAGS: expect {args.expect}, per rank {states}", flush=True)
    if not check(states, args.expect):
        print("FLAGS-FAIL: the attention layers did not take the expected path")
        sys.exit(2)

    params = SamplingParams(
        temperature=1.0, top_p=1.0, ignore_eos=True, max_tokens=args.output_len
    )
    rng = np.random.default_rng(0)
    token_ids = rng.integers(10000, size=args.input_len).tolist()
    prompt = [TokensPrompt(prompt_token_ids=token_ids)]

    def run() -> float:
        start = time.perf_counter()
        llm.generate(prompt, sampling_params=params, use_tqdm=False)
        return time.perf_counter() - start

    for _ in range(args.num_iters_warmup):
        run()
    latencies = np.array([run() for _ in range(args.num_iters)]) * 1e3
    p10, p50, p90 = np.percentile(latencies, [10, 50, 90])
    print(
        f"LATENCY: input {args.input_len} output {args.output_len}, "
        f"{args.num_iters} iters, ms p50 {p50:.2f} p10 {p10:.2f} p90 {p90:.2f} "
        f"min {latencies.min():.2f} max {latencies.max():.2f}",
        flush=True,
    )
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(
                {"latencies_ms": latencies.tolist(), "p50_ms": p50, "flags": states},
                f,
                indent=1,
            )
    if args.profile:
        llm.start_profile()
        run()
        llm.stop_profile()
        print("PROFILED: one iteration", flush=True)


if __name__ == "__main__":
    main()
