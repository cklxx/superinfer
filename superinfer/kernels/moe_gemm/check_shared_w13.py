# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU check of SUPERINFER_SHARED_AFTER_W13: vLLM's SharedExperts parks
the shared expert and forks it from the w13_done event that
``HummingIndexedExperts.apply`` has the dock record after W13.

Two layers run the MoE runner's sequence (``maybe_forward_async``, routed
``apply``, ``fork_parked``, ``wait``) with a dense shared expert (bf16 W13,
silu_and_mul, W2) on vLLM's aux stream, eager and in a CUDA graph, once with
SharedExperts built stock and once with the flag. Per case:

- decode (dock takes): routed and shared outputs bitwise equal to stock, and
  in the graph DOT each layer's shared act_and_mul has its own layer's W13
  kernel as an ancestor (stock: only earlier layers'); 1 token takes
  moe_gemm.cu (w13_act_kernel), 6 the ring (w13_ring);
- 9 tokens (dock refuses, records nothing): the fork falls back to the input
  event, capture works and the shared outputs equal stock bitwise (each layer
  reads x, since Humming's routed output is not bitwise reproducible).

    SUPERINFER_MOE_GEMM=1 python superinfer/kernels/moe_gemm/check_shared_w13.py

``--mutant no-slot`` hides the parked fork from the routed experts and
``--mutant always-recorded`` trusts w13_done even when the dock did not record
it; both must FAIL. Prints ``SHARED-W13-CHECK PASS`` / ``FAIL``.
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import regex as re
import torch

ROOT = Path(__file__).resolve().parents[3]
NUM_EXPERTS, HIDDEN, INTER, LAYERS = 32, 5120, 576, 2
CASES = [(1, 6), (6, 21), (9, 32)]


class Shared(torch.nn.Module):
    def __init__(self, seed, device):
        super().__init__()
        g = torch.Generator(device).manual_seed(seed)
        self.w13 = torch.randn(2 * INTER, HIDDEN, generator=g, device=device) / 64
        self.w2 = torch.randn(HIDDEN, INTER, generator=g, device=device) / 24
        self.w13, self.w2 = self.w13.bfloat16(), self.w2.bfloat16()

    def forward(self, x):
        act = torch.empty(x.size(0), INTER, dtype=x.dtype, device=x.device)
        torch.ops._C.silu_and_mul(act, x @ self.w13.t())
        return act @ self.w2.t()


def w13_ancestors(path):
    """W13 kernels (w13_ring, or v1's w13_act_kernel) above each shared
    act_and_mul node of a CUDA graph DOT dump, in node order."""
    names, parents = {}, {}
    with open(path) as f:
        text = f.read()
    for node, body in re.findall(r'"(graph_\d+_node_\d+)"\[(.*?)\];\n', text, re.S):
        m = re.search(r"\| \{ID \| \d+ \(topoId: \d+\) \| (\S+?)\\<", body)
        names[node] = m.group(1) if m else ""
    for a, b in re.findall(r'"(graph_\d+_node_\d+)" -> "(graph_\d+_node_\d+)"', text):
        parents.setdefault(b, set()).add(a)
    counts = []
    for node in sorted(names, key=lambda n: int(n.rsplit("_", 1)[1])):
        if "act_and_mul" not in names[node]:
            continue
        seen, stack = set(), list(parents.get(node, ()))
        while stack:
            n = stack.pop()
            if n not in seen:
                seen.add(n)
                stack.extend(parents.get(n, ()))
        w13 = ("w13_ring" in names[n] or "w13_act_kernel" in names[n] for n in seen)
        counts.append(sum(w13))
    return counts


def run(shared_layers, x, routes, apply, outs, mutant):
    """The MoE runner's sequence per layer; returns whether each recorded."""
    import vllm.model_executor.layers.fused_moe.runner.shared_experts as se

    decode, cur, recorded = x.size(0) <= 8, x, []
    for i, shared in enumerate(shared_layers):
        topk_ids, topk_weights = routes[i]
        assert shared.maybe_forward_async(cur)
        if mutant == "no-slot":
            se.W13Fork.current = None
        apply(cur, topk_weights, topk_ids, outs[2 * i])
        fork = shared._w13_fork
        recorded.append(fork is not None and fork.recorded)
        shared.fork_parked()
        shared.wait()
        outs[2 * i + 1].copy_(shared.output)
        if decode:
            cur = outs[2 * i] + outs[2 * i + 1]
    return recorded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mutant", choices=("no-slot", "always-recorded"))
    args = parser.parse_args()
    if os.environ.get("SUPERINFER_MOE_GEMM") != "1":
        raise SystemExit("set SUPERINFER_MOE_GEMM=1")
    from types import SimpleNamespace

    import vllm.model_executor.layers.fused_moe.runner.shared_experts as se
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context

    sys.path.append(str(ROOT))

    spec = importlib.util.spec_from_file_location(
        "moe_gemm_bench", ROOT / "superinfer/bench/moe_gemm_bench.py"
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    device = torch.device("cuda")
    torch.manual_seed(0)
    raw = bench.make_random_weights(NUM_EXPERTS, HIDDEN, INTER, 3, device)
    experts, layer = bench.build_humming(raw, NUM_EXPERTS, HIDDEN, INTER, device)
    del raw
    moe_config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(
            enable_eplb=False, use_fi_nvl_two_sided_kernels=False
        )
    )

    def build(after):
        se._AFTER_W13 = after
        return [
            se.SharedExperts(Shared(i, device), moe_config, False, lambda: False)
            for i in range(LAYERS)
        ]

    stock, after = build(False), build(True)
    if args.mutant == "always-recorded":
        fork_parked = se.SharedExperts.fork_parked

        def trusting(self):
            if self._w13_fork is not None:
                self._w13_fork.recorded = True
            fork_parked(self)

        se.SharedExperts.fork_parked = trusting
    vllm_config = VllmConfig()
    passed = after[0]._w13_fork is not None and stock[0]._w13_fork is None
    for tokens, distinct in CASES:
        routes = [
            bench.make_routing(tokens, distinct, NUM_EXPERTS, 100 * i + tokens, device)
            for i in range(LAYERS)
        ]
        apply = bench.humming_apply(experts, layer, tokens, device)
        x = torch.randn(tokens, HIDDEN, device=device).bfloat16()
        outs = [torch.empty_like(x) for _ in range(2 * LAYERS)]
        decode = tokens <= 8

        call = (x, routes, apply, outs, args.mutant)
        results = {}
        for name, shared_layers in (("stock", stock), ("after", after)):
            for mode in ("eager", "graph"):
                ok, recorded, deps = True, None, None
                try:
                    with set_forward_context(None, vllm_config, num_tokens=tokens):
                        recorded = run(shared_layers, *call)
                        if mode == "graph":
                            torch.accelerator.synchronize()
                            graph = torch.cuda.CUDAGraph(keep_graph=True)
                            graph.enable_debug_mode()
                            with torch.cuda.graph(graph):
                                recorded = run(shared_layers, *call)
                            for o in outs:
                                o.fill_(float("nan"))
                            graph.replay()
                            if decode:
                                path = f"{os.environ.get('TMPDIR', '/tmp')}/sw13.dot"
                                graph.debug_dump(path)
                                deps = w13_ancestors(path)
                    torch.accelerator.synchronize()
                except RuntimeError as e:
                    ok = False
                    print(f"  {name} {mode}: {type(e).__name__}: {str(e)[:160]}")
                    torch.accelerator.synchronize()
                results[name, mode] = [o.clone() for o in outs] if ok else None
                want = [decode] * LAYERS if name == "after" else [False] * LAYERS
                # Layer i's shared expert sits below i W13 kernels when it
                # forks at its input, i + 1 when it forks at its own W13.
                want_deps = [i + (name == "after") for i in range(LAYERS)]
                ok &= recorded == want and deps in (None, want_deps)
                print(
                    f"tokens={tokens} {name} {mode}: w13_done recorded {recorded} "
                    f"(want {want})"
                    f"{'' if deps is None else f', W13 above shared {deps}'}"
                    f"{'' if deps is None else f' (want {want_deps})'} "
                    f"{'ok' if ok else 'FAIL'}"
                )
                passed &= ok
        for mode in ("eager", "graph"):
            a, s = results["after", mode], results["stock", mode]
            same = a is not None and s is not None
            # Routed outputs only when the dock took them (Humming is not
            # bitwise reproducible); shared outputs always.
            pick = range(2 * LAYERS) if decode else range(1, 2 * LAYERS, 2)
            same = same and all(torch.equal(a[j], s[j]) for j in pick)
            what = "routed + shared" if decode else "shared"
            print(f"tokens={tokens} {mode}: after == stock ({what}) bitwise {same}")
            passed &= same
    print(f"SHARED-W13-CHECK {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
