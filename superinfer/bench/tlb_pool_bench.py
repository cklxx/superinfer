# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measurement only: does a serving-sized KV pool (TLB misses) explain the
layer launch's serving-only gap (LATENCY.md I6: nsys 60.4 us in serving vs
about 47 alone plus about 6.5 for the mHC side work)?

The harness keeps every cache in a few MB and replays against warm address
translations: the memset flush clears L2, not the TLBs. Serving reads its
pages from a per-layer slice of a pool of tens of GB, and between two launches
of a layer the other layers touch their own pages. Cases, per layer type
(ratio 0, and ratio 2 with ``--cmp`` compressed positions), front half on,
S off, after the harness's memset flush:

- ``base``: make_inputs as is (the harness);
- ``pool G``: the same blocks (the same bytes) copied to random block ids of a
  G GB pool slice, with swa_idx, the block table and the front half's SWA
  slot remapped;
- ``+touch``: before each launch, one read per 2 MB across the whole pool, so
  the launch starts with cold translations. The other cases run the same
  reads within a few MB first, so every case has the same pre-launch work.

Each case is check_back_half's ``timeline``; its "end" row's last CTA is the
in-kernel span, the figure to set beside the nsys 60.4. A pool case must give
an output bitwise equal to its base case.

    python3 superinfer/bench/tlb_pool_bench.py [--pool-gb 40] [--slice-gb 2]
        [--cmp 39000] [--runs 50]

Prints ``TLB-POOL DONE``.
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "superinfer/kernels/attn_layer"))
sys.path.append(str(ROOT))
import check_back_half as cb  # noqa: E402

from superinfer.kernels.attn_layer import back_half as bh  # noqa: E402


def into_pool(inp, fa, pool, gen):
    """``inp`` and ``fa`` with every cache block moved to random ids of
    ``pool`` [N, page, record]."""
    swa = inp["swa_cache"]
    page = swa.shape[1]
    cmp = inp["compressed"]
    n_cmp = cmp[0].shape[0] if cmp else 0
    assert not cmp or cmp[0].shape[1:] == swa.shape[1:]
    ids = torch.randperm(pool.shape[0], generator=gen)[: swa.shape[0] + n_cmp]
    ids = ids.to(swa.device)
    swa_ids, cmp_ids = ids[: swa.shape[0]], ids[swa.shape[0] :]
    pool[swa_ids] = swa

    def slots(s):
        moved = swa_ids[(s // page).clamp(min=0).long()] * page + s % page
        return torch.where(s >= 0, moved, s).to(s.dtype)

    out = dict(inp, swa_cache=pool, swa_idx=slots(inp["swa_idx"]))
    if cmp:
        cache, top, req, bt, valid = cmp
        pool[cmp_ids] = cache
        out["compressed"] = (pool, top, req, cmp_ids[bt.long()].to(bt.dtype), valid)
    return out, (*fa[:-1], slots(fa[-1]))


def run_once(inp, packed, fa):
    out = torch.empty(inp["T"], bh.HIDDEN, dtype=torch.bfloat16, device=inp["q"].device)
    bh.launch(None, *cb.kernel_args(inp)[1:], *packed, out, front=fa)
    torch.accelerator.synchronize()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-gb", type=float, default=40)
    ap.add_argument("--slice-gb", type=float, default=2)
    ap.add_argument("--cmp", type=int, default=39000)
    ap.add_argument("--runs", type=int, default=50)
    a = ap.parse_args()
    dev = torch.device("cuda")
    label = "MEASURED" if torch.cuda.get_device_capability(dev) == (9, 0) else "LOCAL"
    gen = torch.Generator().manual_seed(20261030)
    big = torch.empty(int(a.pool_gb * (1 << 30)), dtype=torch.uint8, device=dev)
    far = big[: big.numel() >> 21 << 21].view(-1, 2 << 20)[:, 0]
    near = big[: far.numel() * 64].view(-1, 64)[:, 0]

    def touch(launch):
        far.sum()
        launch()

    def control(launch):
        near.sum()  # the same reads within a few MB
        launch()

    w = torch.randn(4096, 4096, device=dev)
    for _ in range(400):
        w @ w  # leave the idle clock
    for name, x in (("far", far), ("near", near)):
        us = cb.time_graph(x.sum, lambda: None, 50)[1]
        print(f"{label} touch {name}: {x.numel()} reads, p50 {us:.2f} us", flush=True)

    ok = True
    for ratio, cmp_len in ((0, 0), (2, a.cmp)):
        inp = cb.make_inputs(6, ratio, ratio + 1, dev, cmp_len)
        packed = (
            bh.pack_tiles(*bh.requant_exact(inp["wa"])),
            bh.pack_tiles(*bh.requant_exact(inp["wb"])),
        )
        fa = cb.front_args(cb.make_front(inp, ratio + 11, dev))
        ref = run_once(inp, packed, fa)
        rec = inp["swa_cache"].shape[1] * inp["swa_cache"].shape[2]
        print(f"=== {label} ratio {ratio} cmp {cmp_len} base", flush=True)
        cb.timeline(inp, packed, a.runs, ratio, "memset", False, fa, control)
        # The slice cases run before the whole-pool layout overwrites them.
        for gb in (a.slice_gb, a.pool_gb):
            n = int(gb * (1 << 30)) // rec
            pool = big[: n * rec].view(n, *inp["swa_cache"].shape[1:])
            p_inp, p_fa = into_pool(inp, fa, pool, gen)
            same = torch.equal(run_once(p_inp, packed, p_fa), ref)
            ok &= same
            print(f"{label} ratio {ratio} pool {gb:g} GB: bitwise {same}", flush=True)
            for around in (control, touch) if gb == a.slice_gb else (touch,):
                tag = f"pool {gb:g} GB" + (" +touch" if around is touch else "")
                print(f"=== {label} ratio {ratio} cmp {cmp_len} {tag}", flush=True)
                cb.timeline(p_inp, packed, a.runs, ratio, "memset", False, p_fa, around)
    print("TLB-POOL DONE" if ok else "TLB-POOL FAIL: a pool case is not bitwise")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
