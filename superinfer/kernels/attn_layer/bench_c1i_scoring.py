# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measurement only (CLAIMS.md record 3): one candidate-consumer (C1i) layer's
top 512 at decode, 6 flattened rows of one request, two ways, same inputs:

- chain: vLLM's default on SM90: clear the top-k buffer, DeepGEMM
  ``fp8_fp4_paged_mqa_logits`` over every position, ``apply_candidate_mask``,
  then the ``auto`` indexer top-k;
- kernel: the standalone candidate-only indexer (``indexer.launch``), which
  scores only the 2048 candidate blocks.

Each is captured alone as a CUDA graph on its own stream and timed over
replays with a read flush (96 MB, clean L2) before each. Both sets are checked
against check_indexer's fp64 reference. ``--logits torch`` swaps DeepGEMM for
a torch stand-in (plumbing only, no timing claim), for GPUs without SM90.

    python superinfer/kernels/attn_layer/bench_c1i_scoring.py
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_back_half as cb  # noqa: E402
import check_indexer as ci  # noqa: E402

from superinfer.kernels.attn_layer import indexer as ix  # noqa: E402

ROWS = 6
MAX_MODEL_LEN = 1 << 20
# MODEL (run 24 cc-traces, steps spread over ISL..ISL+OSL): share of decode
# steps per length band, and the length that stands for it.
BANDS = ((70_000, 0.051), (100_000, 0.356), (161_000, 0.317), (360_000, 0.277))
BOUND_US = 42.5  # 170 us/step over the 4 consumer layers


def chain_fn(c, logits_impl, mutant=False):
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        apply_candidate_mask,
    )
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk

    dev = c["q"].device
    seq_lens = c["lens"].view(ROWS, 1)
    q = c["q"].view(ROWS, 1, ix.HEADS, ix.HEAD_DIM)
    kv = c["cache"].unsqueeze(2)
    out = torch.empty(ROWS, ix.TOP_K, dtype=torch.int32, device=dev)
    topk = get_indexer_topk("auto")
    max_len = int(c["lens_cpu"].max())
    if logits_impl == "deepgemm":
        from vllm.utils.deep_gemm import (
            fp8_fp4_paged_mqa_logits,
            get_num_sms,
            get_paged_mqa_logits_metadata,
        )

        meta = get_paged_mqa_logits_metadata(seq_lens, ci.BS, get_num_sms())

        def logits_of():
            return fp8_fp4_paged_mqa_logits(
                (q, None), kv, c["w"], seq_lens, c["bt"], meta,
                max_model_len=MAX_MODEL_LEN, clean_logits=False,
            )  # fmt: skip
    else:
        ref = torch.full((ROWS, MAX_MODEL_LEN), -float("inf"), device=dev)
        for r in range(ROWS):
            L = int(c["lens_cpu"][r])
            pos = torch.arange(L, device=dev)
            k = c["keys"][c["bt"][r].long()[pos // ci.BS], pos % ci.BS]
            s = torch.relu(c["q"][r].float() @ k.T)
            ref[r, :L] = (c["w"][r, :, None] * s).sum(0)

        def logits_of():
            return ref.clone()

    def fn():
        out.fill_(-1)
        logits = logits_of()
        if not mutant:
            apply_candidate_mask(logits, None, c["lens"], c["cand"], ix.CAND_BLOCK, 1)
        topk(logits, seq_lens, 1, out, ix.TOP_K, max_len)

    return fn, out


def set_errors(out, ref, tol):
    """check_indexer's set rule: the row's clear winners all in, nothing
    picked below the k-th value minus the band, -1 padding."""
    errs = []
    out = out.cpu()
    for r, lr in enumerate(ref):
        lr = lr.cpu()
        valid = int((lr != -float("inf")).sum())
        k = min(ix.TOP_K, valid)
        band = tol * float(lr[lr != -float("inf")].abs().max())
        sel = out[r, :k].long()
        if (out[r, k:] != -1).any() or (sel < 0).any() or sel.unique().numel() != k:
            errs.append(f"row {r}: {k} distinct entries expected")
            continue
        if (sel >= lr.numel()).any() or (lr[sel] == -float("inf")).any():
            errs.append(f"row {r}: selected a non-candidate or a future position")
            continue
        kth = lr.topk(k).values[-1]
        winners = set(torch.nonzero(lr > kth + band).view(-1).tolist())
        if winners - set(sel.tolist()) or lr[sel].min() < kth - band:
            errs.append(f"row {r}: set differs beyond the band")
    return errs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--lens", type=int, nargs="+", default=[b[0] for b in BANDS])
    p.add_argument("--logits", choices=("deepgemm", "torch"), default="deepgemm")
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument(
        "--mutant", action="store_true", help="chain without the candidate mask"
    )
    args = p.parse_args()
    dev = torch.device("cuda")
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(dev)
    flush = cb.make_flush("read", dev)
    ok, saved = True, {}
    for L in args.lens:
        c = ci.make_case([L], ROWS, False, torch.Generator().manual_seed(L), dev)
        ref = ci.reference(c)
        chain, chain_out = chain_fn(c, args.logits, args.mutant)
        chain()
        ci.run(c)
        torch.accelerator.synchronize()
        errs = [f"chain {e}" for e in set_errors(chain_out, ref, args.tol)]
        kerrs, _ = ci.check(c, ref, args.tol)
        errs += [f"kernel {e}" for e in kerrs]
        t_chain = cb.time_graph(chain, flush, args.samples)
        t_kernel = cb.time_graph(lambda c=c: ci.run(c), flush, args.samples)
        saved[L] = t_chain[1] - t_kernel[1]
        ok &= not errs
        print(
            f"MEASURED L={L}: chain p10/p50/p90 {t_chain[0]:.2f}/{t_chain[1]:.2f}/"
            f"{t_chain[2]:.2f} us | kernel {t_kernel[0]:.2f}/{t_kernel[1]:.2f}/"
            f"{t_kernel[2]:.2f} us | saved p50 {saved[L]:.2f} us"
            + (f"  SET FAIL {errs[:3]}" if errs else "  sets ok"),
            flush=True,
        )
    if set(args.lens) >= {b[0] for b in BANDS}:
        mix = sum(share * saved[L] for L, share in BANDS) / sum(s for _, s in BANDS)
        verdict = "SUPPORTED" if ok and mix >= BOUND_US else "REJECTED"
        if args.logits != "deepgemm":
            verdict = "PLUMBING-ONLY"
        print(
            f"C1I-SCORING {verdict}: step-weighted saving {mix:.2f} us a layer "
            f"(MODEL weights, bound {BOUND_US}), x4 = {4 * mix:.1f} us/step"
        )
    print(f"BENCH-C1I {'PASS' if ok else 'FAIL'} (sets)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
