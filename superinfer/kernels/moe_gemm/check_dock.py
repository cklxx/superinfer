# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU check of the SUPERINFER_MOE_GEMM dock (``dock.py``) through
vLLM's own ``HummingIndexedExperts.apply``.

Builds the routed experts of one TP rank the way moe_gemm_bench.py does
(random checkpoint bytes through vLLM's Humming conversion), then per case
runs ``apply`` with the dock, ``apply`` with it removed (stock Humming), and
``routed_fn(layer)``. Decode cases must be taken and stay within
max(1e-2, 3 x Humming's replay spread) rel L2 of the bench's fp32 reference;
``routed_fn`` must match ``apply`` bitwise and record its ``w13_done`` event;
a 9-token call must fall back and record none. If
the installed vLLM predates the hook (local image), the tree's
``fused_humming_moe.py`` is executed over it first.

    SUPERINFER_MOE_GEMM=1 python superinfer/kernels/moe_gemm/check_dock.py

Each line names the kernel the dock ran (stream.cu from
SUPERINFER_MOE_GEMM_RING_TOKENS tokens where it fits; on the 4070 that needs
SI_MOE_STAGES=5 SI_MOE_STAGES2=5).

Prints ``MOE-DOCK-CHECK PASS`` / ``FAIL``; exits 0 on PASS.
"""

import importlib.util
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
CASES = [(1, 6, torch.int32), (2, 12, torch.int32), (6, 21, torch.int32)]
CASES += [(8, 32, torch.int64), (9, 32, torch.int32)]
NUM_EXPERTS, HIDDEN, INTER = 32, 5120, 576


def main():
    if os.environ.get("SUPERINFER_MOE_GEMM") != "1":
        raise SystemExit("set SUPERINFER_MOE_GEMM=1")
    import vllm.model_executor.layers.fused_moe.experts.fused_humming_moe as fhm
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context

    if not hasattr(fhm, "_SUPERINFER_MOE_GEMM"):
        print(f"installed {fhm.__file__} has no hook: running the tree's copy")
        if importlib.util.find_spec("vllm.superinfer_flags") is None:
            spec = importlib.util.spec_from_file_location(
                "vllm.superinfer_flags", ROOT / "vllm/superinfer_flags.py"
            )
            flags = importlib.util.module_from_spec(spec)
            sys.modules["vllm.superinfer_flags"] = flags
            spec.loader.exec_module(flags)
        src = ROOT / "vllm/model_executor/layers/fused_moe/experts"
        src = (src / "fused_humming_moe.py").read_text()
        exec(compile(src, fhm.__file__, "exec"), fhm.__dict__)
    sys.path.append(str(ROOT))
    from superinfer.kernels.moe_gemm import dock

    spec = importlib.util.spec_from_file_location(
        "moe_gemm_bench", ROOT / "superinfer/bench/moe_gemm_bench.py"
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    device = torch.device("cuda")
    raw = bench.make_random_weights(NUM_EXPERTS, HIDDEN, INTER, 3, device)
    experts, layer = bench.build_humming(
        {k: v.clone() for k, v in raw.items()}, NUM_EXPERTS, HIDDEN, INTER, device
    )
    docked = experts.superinfer_dock
    layer_fn = dock.routed_fn(layer)
    passed = docked is not None and docked.ok and layer_fn is not None
    ring = getattr(docked, "ring", None)
    ring = "off" if ring is None else f"from {dock.RING_TOKENS} tokens"
    print(f"stream.cu {ring}")
    vllm_config = VllmConfig()
    for tokens, distinct, id_dtype in CASES:
        topk_ids, topk_weights = bench.make_routing(
            tokens, distinct, NUM_EXPERTS, tokens, device
        )
        topk_ids = topk_ids.to(id_dtype)
        x = torch.randn(tokens, HIDDEN, device=device).bfloat16()
        apply = bench.humming_apply(experts, layer, tokens, device)

        def run(dock_or_none, out, apply=apply, inputs=(x, topk_weights, topk_ids)):
            experts.superinfer_dock = dock_or_none
            with set_forward_context(None, vllm_config, num_tokens=inputs[0].size(0)):
                apply(*inputs, out)
            experts.superinfer_dock = docked

        taken = docked.taken
        out = torch.empty_like(x)
        run(docked, out)
        took_apply = docked.taken > taken
        stock = [torch.empty_like(x) for _ in range(3)]
        for s in stock:
            run(None, s)
        out_fn = torch.empty_like(x)
        w13_done = torch.cuda.Event()
        took_fn = layer_fn(x, topk_weights, topk_ids, out_fn, w13_done=w13_done)
        recorded = layer_fn.dock.w13_recorded
        torch.accelerator.synchronize()
        expected = bench.reference(raw, x, topk_weights, topk_ids, INTER)
        spread = max(bench.compare(s, stock[0])["rel_l2"] for s in stock[1:])
        tol = max(1e-2, 3 * spread)
        ours = bench.compare(out, expected)["rel_l2"]
        humming = bench.compare(stock[0], expected)["rel_l2"]
        decode = tokens <= 8
        ok = took_apply == decode and bool(took_fn) == decode and ours <= tol
        ok &= recorded == decode and (not decode or w13_done.query())
        if decode:
            ok &= torch.equal(out, out_fn)
        passed &= ok
        print(
            f"tokens={tokens} D={distinct} ids={id_dtype} taken={took_apply} "
            f"{docked.last if took_apply else ''} "
            f"ours~ref {ours:.2e} humming~ref {humming:.2e} tol {tol:.1e} "
            f"{'ok' if ok else 'FAIL'}"
        )
    print(f"MOE-DOCK-CHECK {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
