"""MPK's FP4 indexer against what the release reference computed on the node (scripts/node_reference.py indexcap):

    python scripts/index_fp4_proof.py CAPS_DIR CONFIG_JSON [--rows N]

CAPS_DIR holds rank<r>.pt from `indexcap` (one index source layer's prefill, MP = 4 ranks of 8 index heads);
CONFIG_JSON is the snapshot's config.json (the layer's RoPE frequencies). Lines, then the verdict:
  cast     the CPU runtime's FP4 cast (`_pack_fp4`, which v41_index_q_prep / k_store match bit for bit) of the
           reference's q and k inputs equals its fp4_act_quant output, value for value
  partial  each rank's index_score before the all_reduce equals `_fp4_scores` over its 8 heads (one group), bit for
           bit, on every row's valid compressed positions
  final    the scores after the all_reduce (NCCL's bf16 sum) against MPK's (the 4 partials in fp32, one rounding):
           how many differ, by how many bf16 steps of the largest rank partial; and each row's top-512 set against
           the reference's
  spread   the largest e_q + e_k spread over a dot's 4 blocks: the block terms sum exactly in fp32 up to about 2^10
  act_quant  q through wq_b without the reference's activation quant (as MPK runs it): FP4 values that differ from
           the reference's q, and the rows whose top-512 set moves
  rope     MPK's RoPE (float64 angles rounded to fp32 tables, each product and sum rounded) on wq_b's output against
           the reference's (fp32 complex on the GPU): bf16 values and then FP4 values that differ; then, on the
           reference's own freqs_cis, which arithmetic its complex64 multiply ran: each product and sum rounded (rn,
           MPK's), or contracted to fma(a, c, -(b s)) / fma(a, s, b c), or fma(-b, s, a c) / fma(b, c, a s):
           rotated bf16 values that differ from the reference's, real and imaginary lanes apart
`--rows N` scores every N-th query row only (default 1: all). Last line `INDEX-FP4-PROOF: PASS|FAIL ...`: PASS when
cast and partial are exact; the rest are measurements.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from superinfer.mpk.adapters.cpu.runtime import _fp4_scores, _pack_fp4, _rotate, _unpack_fp4  # noqa: E402
from superinfer.mpk.builders.weights import rope_inv_freq  # noqa: E402


def decoded(b: torch.Tensor, n: int) -> torch.Tensor:
    val, exp = _unpack_fp4(b, n)
    return (val.double() / 2 * torch.pow(2.0, exp.double()).repeat_interleave(32, dim=-1)).float()


def fp4(x: torch.Tensor) -> torch.Tensor:
    """[..., d] bf16 values -> [..., d] the index byte layout."""
    d = x.shape[-1]
    return _pack_fp4(x.reshape(-1, d).float(), d).reshape(*x.shape[:-1], d)


def ordered(x: torch.Tensor) -> torch.Tensor:
    """bf16 values -> their bits as integers, -0 and +0 equal."""
    bits = x.view(torch.int16).int()
    return torch.where(bits == -32768, 0, bits)


def topk_sets(scores: torch.Tensor, valid: list[int], k: int) -> list[set[int]]:
    return [set(scores[i, :n].float().topk(min(k, n)).indices.tolist()) if n else set() for i, n in enumerate(valid)]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("caps", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("--rows", type=int, default=1, help="score every N-th query row")
    p.add_argument("--topk", type=int, default=512)
    a = p.parse_args(argv)
    caps = [torch.load(f, map_location="cpu") for f in sorted(a.caps.glob("rank*.pt"))]
    caps.sort(key=lambda c: c["rank"])
    if len(caps) != 4 or [c["rank"] for c in caps] != [0, 1, 2, 3]:
        print(f"INDEX-FP4-PROOF: FAIL {len(caps)} rank captures in {a.caps}, need ranks 0-3")
        return 1
    layer, ratio = caps[0]["layer"], caps[0]["ratio"]
    seq = caps[0]["q_in"].shape[1]
    rows = list(range(0, seq, a.rows))
    valid = [(s + 1) // ratio for s in rows]
    d = caps[0]["q_in"].shape[-1]

    # cast: our FP4 of the reference's inputs is its output
    bad_q = sum(int((decoded(fp4(c["q_in"][0]), d) != c["q_fp4"][0].float()).sum()) for c in caps)
    bad_k = sum(int((decoded(fp4(c["k_in"][0]), d) != c["k_fp4"][0].float()).sum()) for c in caps)
    n_q, n_k = sum(c["q_in"].numel() for c in caps), sum(c["k_in"].numel() for c in caps)
    cast_ok = bad_q == 0 and bad_k == 0
    print(f"INDEX-FP4-PROOF cast: {'ok' if cast_ok else 'FAIL'} q {bad_q} of {n_q} values differ, k {bad_k} of {n_k}")

    # partial: each rank's 8 heads, one bf16 sum
    keys = fp4(caps[0]["k_in"][0])  # every rank holds the same index K
    same_k = all(torch.equal(c["k_fp4"], caps[0]["k_fp4"]) for c in caps)
    q_b = [fp4(c["q_in"][0]) for c in caps]  # [s, 8, d] each
    ours = torch.zeros(4, len(rows), keys.shape[0])
    bad_p = total_p = 0
    for r, c in enumerate(caps):
        w = c["weights"][0].float()
        for i, (s, n) in enumerate(zip(rows, valid, strict=True)):
            if n == 0:
                continue
            got = _fp4_scores(q_b[r][s], w[s], keys[:n], group=w.shape[-1])
            ours[r, i, :n] = got
            bad_p += int((got != c["score_rank"][0, s, :n].float()).sum())
            total_p += n
    partial_ok = bad_p == 0 and same_k
    print(f"INDEX-FP4-PROOF partial: {'ok' if partial_ok else 'FAIL'} {bad_p} of {total_p} per-rank scores differ "
          f"(index K equal on every rank: {same_k})")

    # final: the 4 partials in fp32, one rounding, against NCCL's bf16 all_reduce
    mine = (((ours[0] + ours[1]) + ours[2]) + ours[3]).bfloat16()
    ref = caps[0]["score"][0, rows].bfloat16()
    diff, steps = 0, 0.0
    for i, n in enumerate(valid):
        diff += int((ordered(mine[i, :n]) != ordered(ref[i, :n])).sum())
        if n:  # in bf16 steps of the largest partial: a sum that cancels has no steps of its own to count in
            big = ours[:, i, :n].abs().amax(0).clamp(min=2.0 ** -126)
            ulp = torch.pow(2.0, torch.floor(torch.log2(big)) - 7)
            steps = max(steps, float(((mine[i, :n].float() - ref[i, :n].float()).abs() / ulp).max()))
    ours_k, ref_k = topk_sets(mine.float(), valid, a.topk), topk_sets(ref.float(), valid, a.topk)
    moved = [len(x ^ y) // 2 for x, y in zip(ours_k, ref_k, strict=True)]
    print(f"INDEX-FP4-PROOF final: {diff} of {sum(valid)} scores differ from the reference's all_reduce, at most "
          f"{steps:.2f} bf16 steps of the largest partial; top-{a.topk} sets differ on {sum(m > 0 for m in moved)} of {len(rows)} rows "
          f"({sum(moved)} positions swapped)")

    # spread of e_q + e_k over a dot's blocks
    _, ke = _unpack_fp4(keys, d)
    spread = 0
    for r in range(4):
        _, qe = _unpack_fp4(q_b[r][rows], d)  # [s, 8, B]
        sums = qe[:, :, None, :] + ke[None, None]  # [s, 8, n, B]
        spread = max(spread, int((sums.amax(-1) - sums.amin(-1)).max()))
    print(f"INDEX-FP4-PROOF spread: max e_q + e_k spread over a dot's blocks {spread} (exact in fp32 up to about 10)")

    # act_quant: q as MPK computes it (no activation quant before wq_b)
    flips = sum(int((decoded(fp4(c["q_noaq_in"][0]), d) != decoded(q, d)).sum()) for c, q in zip(caps, q_b, strict=True))
    noaq = torch.zeros(len(rows), keys.shape[0])
    for i, (s, n) in enumerate(zip(rows, valid, strict=True)):
        if n:
            parts = [_fp4_scores(fp4(c["q_noaq_in"][0, s]), c["weights"][0, s].float(), keys[:n], group=8)
                     for c in caps]
            noaq[i, :n] = (((parts[0] + parts[1]) + parts[2]) + parts[3]).bfloat16().float()
    moved_aq = [len(x ^ y) // 2 for x, y in zip(topk_sets(noaq, valid, a.topk), ref_k, strict=True)]
    print(f"INDEX-FP4-PROOF act_quant: without it {flips} of {n_q} q values differ; top-{a.topk} sets differ on "
          f"{sum(m > 0 for m in moved_aq)} of {len(rows)} rows ({sum(moved_aq)} positions swapped)")

    # rope: MPK's rotation of wq_b's output against the reference's
    inv = rope_inv_freq(json.loads(a.config.read_text()), layer)
    pos = torch.arange(seq)
    rope_bf16 = rope_fp4 = 0
    for c in caps:
        pre = c["q_pre_rope"][0].float()  # [s, 8, d]
        heads = pre.shape[1]
        mine_rot = _rotate(pre.reshape(seq * heads, d), pos.repeat_interleave(heads), inv).bfloat16()
        theirs = c["q_in"][0].reshape(seq * heads, d)
        rope_bf16 += int((mine_rot != theirs).sum())
        rope_fp4 += int((decoded(fp4(mine_rot.float()), d) != decoded(fp4(theirs.float()), d)).sum())
    print(f"INDEX-FP4-PROOF rope: {rope_bf16} of {n_q} rotated bf16 values differ, {rope_fp4} FP4 values")

    # the reference's contraction, on its own tables: f32() is one fp32 rounding of a float64 expression (a product of
    # two fp32 values is exact in float64, so f32(a * c - f32(b * s)) is the fma)
    def f32(x: torch.Tensor) -> torch.Tensor:
        return x.float().double()

    variants = {"rn": (lambda a, b, c, s: f32(f32(a * c) - f32(b * s)), lambda a, b, c, s: f32(f32(a * s) + f32(b * c))),
                "fma(ac)": (lambda a, b, c, s: f32(a * c - f32(b * s)), lambda a, b, c, s: f32(a * s + f32(b * c))),
                "fma(bs)": (lambda a, b, c, s: f32(f32(a * c) - b * s), lambda a, b, c, s: f32(f32(a * s) + b * c))}
    off = {k: [0, 0] for k in variants}
    rd = caps[0]["freqs"].shape[-1] * 2
    for c in caps:
        f = c["freqs"]  # [s, rd / 2] complex64
        cs, sn = f.real.double()[:, None], f.imag.double()[:, None]  # [s, 1, rd / 2]
        pre = c["q_pre_rope"][0, ..., d - rd:].double()  # [s, 8, rd]
        a_, b_ = pre[..., 0::2], pre[..., 1::2]
        got = c["q_in"][0, ..., d - rd:]
        for k, (re_, im_) in variants.items():
            off[k][0] += int((re_(a_, b_, cs, sn).bfloat16() != got[..., 0::2]).sum())
            off[k][1] += int((im_(a_, b_, cs, sn).bfloat16() != got[..., 1::2]).sum())
    n_rot = sum(c["q_in"][0, ..., d - rd:].numel() for c in caps) // 2
    print("INDEX-FP4-PROOF rope arithmetic (the reference's tables): " + "; ".join(
        f"{k} real {v[0]} imag {v[1]} of {n_rot}" for k, v in off.items()))

    ok = cast_ok and partial_ok
    print(f"INDEX-FP4-PROOF: {'PASS' if ok else 'FAIL'} layer {layer}, {seq} rows: cast {bad_q + bad_k} off, partials "
          f"{bad_p} off; final {diff} off (<= {steps:.2f} steps), top-{a.topk} moved on {sum(m > 0 for m in moved)} rows; "
          f"spread {spread}; act_quant {flips} q flips; rope {rope_fp4} q flips")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
