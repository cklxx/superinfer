# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode-step floor for DeepSeek-V4.1-Flash, batch 1, DSpark k5 (MODEL), next to
the measured sublayer windows of job 8 (segment.py output).

Bytes per rank come from the release tensor table (name, dtype, shape[, experts])
and vLLM's TP sharding: attention wq_b/wo_a/wo_b, shared experts, each routed
expert, engram.wkv and the vocab head split `--tp` ways; everything else is
replicated. A routed-MoE layer reads D distinct experts. KV and indexer-key reads
follow the config at context L. Engram and Markov embedding tables are lookups
(CPU-offloaded or a few rows) and count zero.

Per sublayer window three floors (us):
  bytes    all bytes at --bw;
  latency  dependent hand-offs only, bytes free;
  floor    attention: max(bytes, chain) + boundary (weights prefetch freely);
           MoE: max(bytes, gate + routed experts in dependency order + hand-offs)
           + boundary (routed weights cannot start before top-k).
A boundary is one all-reduce plus mHC post/pre as two hand-offs.

Usage: floor_model.py tensors.tsv config.json seg-6b.json seg-6c.json [options]
"""

import argparse
import json
from collections import defaultdict

DTYPE_BYTES = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}
SPLIT = ("attn.wq_b.", "attn.wo_a.", "attn.wo_b.", "shared_experts.", "engram.wkv.")
LOOKUP = ("engram.embed.", "markov_head.embed.", "confidence_head.")
KV_TOKEN = 584  # 448 FP8 nope + 64 bf16 rope + 8 B scales
INDEX_TOKEN = 132  # 128 FP8 + 4 B scale
ROWS, MARKOV_POSITIONS = 6, 5


def part_of(rest: str) -> str:
    if ".experts.{e}." in rest:
        return "routed"
    if rest.startswith("ffn.shared"):
        return "shared"
    if rest.startswith("ffn."):
        return "router"
    if rest.startswith(("attn.indexer", "attn.compressor")):
        return "index"
    for prefix, part in (
        ("engram", "engram"),
        ("hc_", "mhc"),
        ("markov_head", "markov"),
        ("main_", "main_proj"),
        ("attn", "attn"),
    ):
        if rest.startswith(prefix):
            return part
    return "norm"


def weights(path: str, tp: int, d_target: int, d_draft: int) -> dict:
    out = defaultdict(float)
    for line in open(path):
        name, dtype, shape, *count = line.rstrip("\n").split("\t")
        n = DTYPE_BYTES[dtype]
        for dim in shape.split(","):
            n *= int(dim)
        if name.startswith("embed.") or any(p in name for p in LOOKUP):
            continue
        if name.startswith("head."):
            out[("head", "head")] += n / tp
            continue
        if not name.startswith(("layers.", "mtp.")):
            out[("head", "norm")] += n
            continue
        kind, idx, rest = name.split(".", 2)
        part = part_of(rest)
        if any(p in rest for p in SPLIT):
            n /= tp
        if part == "routed":
            n = n / tp * (d_draft if kind == "mtp" else d_target)
        if part == "markov":
            n *= MARKOV_POSITIONS
        out[(f"{kind}.{idx}", part)] += n
    return out


def context_reads(cfg: dict, layer: int, L: int) -> dict:
    ratio = cfg["compress_ratios"][layer]
    out = {"kv": (cfg["sliding_window"] + ROWS - 1) * KV_TOKEN}
    if ratio and layer < cfg["num_hidden_layers"]:
        out["kv"] += ROWS * cfg["index_topk"] * KV_TOKEN  # no overlap across rows
    if layer in cfg["index_source_layer_ids"]:
        keys = L // ratio
        if layer not in cfg["kv_source_layer_ids"]:
            candidates = cfg["candidate_topk_blocks"] * cfg["candidate_block_size"]
            keys = min(keys, candidates)
        out["index_keys"] = keys * INDEX_TOKEN
    return out


def label(cfg: dict, w: int) -> str:
    if w == -1:
        return "prologue"
    layer, moe = divmod(w, 2)
    if moe:
        return "moe + engram" if layer + 1 in cfg["engram_layer_ids"] else "moe"
    if cfg["compress_ratios"][layer] == 0:
        return "attn SWA"
    if layer == cfg["candidate_source_layer_id"]:
        return "attn c1 full index"
    if layer in cfg["kv_source_layer_ids"]:
        return "attn c2 full index"
    if layer in cfg["index_source_layer_ids"]:
        return "attn c1 candidate index"
    return "attn reuse"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("tensors")
    p.add_argument("config")
    p.add_argument("seg", nargs=2)
    p.add_argument("--context", type=int, nargs="+", default=[4096])
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--d-target", type=int, default=22)
    p.add_argument("--d-draft", type=int, default=18)
    # 330.97 MB vocab-parallel head / 81.9 us (6c eager nvjet, step.txt)
    p.add_argument("--bw", type=float, default=330.97e6 / 81.9e-6 / 1e12)
    p.add_argument("--ar", type=float, default=2.82)  # FlashInfer one-shot, rows 6
    p.add_argument("--hand-off", type=float, default=1.0)
    p.add_argument("--attn-chain", type=float, default=12.0)
    a = p.parse_args()
    cfg = json.load(open(a.config))["text_config"]
    nl = cfg["num_hidden_layers"]
    seg = [json.load(open(s))["windows"] for s in a.seg]
    w = weights(a.tensors, a.tp, a.d_target, a.d_draft)
    H, boundary = a.hand_off, a.ar + 2 * a.hand_off

    def us(n: float) -> float:
        return n / (a.bw * 1e6)

    def window(rows: dict, owner: str, moe: bool, next_owner: str | None) -> tuple:
        get = lambda part, o=owner: rows.get((o, part), 0.0)  # noqa: E731
        mhc = get("mhc") / 2
        if moe:
            engram = get("engram", next_owner) if next_owner else 0.0
            n = get("router") + get("shared") + get("routed") + mhc + engram
            hops = 4 * H + (a.ar + H if engram else 0.0)
            ordered = us(get("router") + get("routed") + mhc + engram) + hops
            return n, us(n), hops + boundary, max(us(n), ordered) + boundary
        n = sum(get(k) for k in ("attn", "kv", "index", "index_keys", "main_proj"))
        n += mhc
        chain = a.attn_chain + (3 * H if get("index_keys") else 0.0)
        chain += H if get("main_proj") else 0.0
        return n, us(n), chain + boundary, max(us(n), chain) + boundary

    for L in a.context:
        rows = defaultdict(float, w)
        for i in range(nl + 3):
            owner = f"layers.{i}" if i < nl else f"mtp.{i - nl}"
            for part, n in context_reads(cfg, i, L).items():
                rows[(owner, part)] += n
        agg = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        for wi in range(-1, 2 * nl):
            layer, moe = divmod(wi, 2)
            if wi == -1:
                f = (0.0, 0.0, boundary, boundary)
            else:
                nxt = f"layers.{layer + 1}" if layer + 1 < nl else None
                f = window(rows, f"layers.{layer}", bool(moe), nxt)
            row = agg[label(cfg, wi)]
            row[0] += 1
            row[1] += seg[0][str(wi)]["span"]
            row[2] += seg[1][str(wi)]["span"]
            for i, v in enumerate(f):
                row[3 + i] += v
        draft = [0.0] * 4
        for i in range(3):
            for moe in (False, True):
                for j, v in enumerate(window(rows, f"mtp.{i}", moe, None)):
                    draft[j] += v
        head = rows[("head", "head")]
        markov = sum(n for (o, part), n in rows.items() if part == "markov")
        # Head: GEMV, cross-rank max/gather; Markov per position: GEMV, bias and
        # Gumbel, argmax, next embedding; then accept and next inputs.
        tail = {
            "draft head": (head, us(head), a.ar + H, us(head) + a.ar + H),
            "markov x5": (markov, us(markov), 20 * H, us(markov) + 20 * H),
            "target head": (head, us(head), a.ar + H, us(head) + a.ar + H),
            "accept + inputs": (0.0, 0.0, 2 * H, 2 * H),
        }

        print(
            f"\nL={L} tp={a.tp} D={a.d_target}/{a.d_draft} bw={a.bw:.3f} TB/s "
            f"ar={a.ar} hand-off={H} attn-chain={a.attn_chain} boundary={boundary:.2f}"
        )
        print(
            f"{'sublayer':26s} {'n':>3s} {'6b us':>8s} {'6c us':>8s} {'MB/rank':>8s} "
            f"{'bytes':>8s} {'latency':>8s} {'floor':>8s} {'6c-floor':>8s}"
        )
        tot = [0.0] * 6
        for name, (n, m6b, m6c, mb, fb, fl, fx) in sorted(
            agg.items(), key=lambda x: -x[1][2]
        ):
            print(
                f"{name:26s} {n:3d} {m6b:8.1f} {m6c:8.1f} {mb / 1e6:8.1f} "
                f"{fb:8.1f} {fl:8.1f} {fx:8.1f} {m6c - fx:8.1f}"
            )
            for i, v in enumerate((m6b, m6c, mb, fb, fl, fx)):
                tot[i] += v
        print(
            f"{'verify graph':26s} {'':3s} {tot[0]:8.1f} {tot[1]:8.1f} "
            f"{tot[2] / 1e6:8.1f} {tot[3]:8.1f} {tot[4]:8.1f} {tot[5]:8.1f} "
            f"{tot[1] - tot[5]:8.1f}"
        )
        print(
            f"{'draft 3 layers+main_proj':26s} {'':3s} {'':8s} {'':8s} "
            f"{draft[0] / 1e6:8.1f} {draft[1]:8.1f} {draft[2]:8.1f} {draft[3]:8.1f}"
        )
        for name, (n, fb, fl, fx) in tail.items():
            print(
                f"{name:26s} {'':3s} {'':8s} {'':8s} {n / 1e6:8.1f} "
                f"{fb:8.1f} {fl:8.1f} {fx:8.1f}"
            )
        parts = [tot[2:], draft, *tail.values()]
        step = [sum(x[i] for x in parts) for i in range(4)]
        print(
            f"{'STEP':26s} {'':3s} {'':8s} {'':8s} {step[0] / 1e6:8.1f} "
            f"{step[1]:8.1f} {step[2]:8.1f} {step[3]:8.1f}"
        )
        by_part = defaultdict(float)
        for (owner, part), n in rows.items():
            by_part[("draft " if owner.startswith("mtp.") else "") + part] += n
        by_part["head (target + draft reads)"] = by_part.pop("head") * 2
        print("bytes per step by part, MB/rank: " + ", ".join(
            f"{k} {v / 1e6:.1f}"
            for k, v in sorted(by_part.items(), key=lambda x: -x[1])
        ))


if __name__ == "__main__":
    main()
