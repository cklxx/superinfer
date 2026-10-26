"""Worker A's CPU-only DSpark arithmetic. No device discovery or native imports.

The report embeds tables() verbatim, so --check-report detects stale numbers.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H, I, E, Q, P, L, KMAX = 5120, 2304, 384, 6, 8, 40, 8
BW, ALPHA = 2_700_000, 34.68  # bytes/us, us; supplied by the brief
W13 = 2 * H * I * 17 // 32
EXPERT = 3 * H * I * 17 // 32
SHARED = 3 * H * I * 33 // 32  # runtime expands FP8 scales to row32
SHARED_DISK = 3 * H * I + 3 * H * I // 1024
ROUTER = E * H * 2 + E * 4
SLOT = 2 * (2 * H + 3 * I) + 8  # input, gate/up, activation, output, token+slot
SHAPES = ((64, 128), (64, 256), (128, 128), (128, 256))


def unique(k: int, *, replacement: bool = False) -> float:
    return E * (1 - ((1 - 1 / E) ** (Q * k) if replacement else (1 - Q / E) ** k))


def no_local(k: int) -> float:
    return (math.comb(E - E // P, Q) / math.comb(E, Q)) ** k


def packed_rows(n: int, tasks: int) -> int:
    want = max(8, math.ceil(n / tasks))
    return next(d for d in range(want, n + 1) if n % d == 0)


def default_grid(k: int, n: int) -> tuple[int, int, int]:
    stride = min(E, Q * k)
    return stride, n // packed_rows(n, max(1, 128 // stride)), 1


def tile_tasks(counts: dict[int, int], bm: int, bn: int, n: int = 2 * I) -> int:
    return sum(math.ceil(m / bm) * math.ceil(n / bn) for m in counts.values() if m)


def arithmetic(k: int) -> dict:
    u, pairs = unique(k), Q * k
    # Logical tensor-boundary traffic, one transfer per operand, no cache claims.
    routed_activation = pairs * (6 * H + 12 * I + 4)
    shared_activation = k * (10 * H + 12 * I)
    norm_activation = k * 4 * H
    router_activation = k * (2 * H + 16 * E + 4 * Q) + 12 * (E + 1)
    activation = routed_activation + shared_activation + router_activation + norm_activation
    grouped = u * EXPERT + SHARED + ROUTER + 2 * H + activation
    current = pairs * EXPERT + SHARED + ROUTER + 2 * H + activation
    s = k * H * 2
    return {
        "k": k, "pairs": pairs, "u": u, "iid_u": unique(k, replacement=True),
        "local_pairs": pairs / P, "local_u": u / P, "p_zero": no_local(k),
        "w13_union_local": u * W13 / P, "full_union_local": u * EXPERT / P,
        "activation": activation, "grouped_bytes": grouped, "current_bytes": current,
        "grouped_us": grouped / BW, "current_us": current / BW,
        "policy_tasks": pairs * (36 + 40) + 173 + 71 * k,
        "default_tasks": math.prod(default_grid(k, 2 * I)) + math.prod(default_grid(k, H)) + 353 + 71 * k,
        "payload": s, "ring_rank": 2 * (P - 1) * s // P,
        "ring_node": 2 * (P - 1) * s,
        "a2a_pairs": 2 * pairs * (P - 1) / P * (H * 2 + 8),
        # Dispatch per pair, but return one sum of routed+shared per remote rank.
        "a2a_fused": pairs * (P - 1) / P * (H * 2 + 8) + (P - 1) * k * (H * 2 + 4),
        "a2a_restore": pairs * (P - 1) / P * (H * 2 + 8) + (P - 1) * k * (H * 2 + 4) + (P - 1) * s,
        "remote_owners": (P - 1) * (1 - no_local(1)),
        "a2a_dedup": (P - 1) * (1 - no_local(1)) * k * (H * 2 + 4)
            + pairs * (P - 1) / P * 8 + (P - 1) * k * (H * 2 + 4),
        "active_block_waste": (KMAX * u - pairs) * SLOT / P,
        "fixed_block_waste": (E // P * KMAX - pairs / P) * SLOT,
    }


def plan_routes(routes: list[list[int]]) -> dict:
    """Proposed CSR plan: reuse each expert's weights over all its token rows."""
    if not 1 <= len(routes) <= KMAX:
        raise ValueError("verify length must be in 1..8")
    if any(len(row) != Q or len(set(row)) != Q or any(e < 0 or e >= E for e in row) for row in routes):
        raise ValueError("each token must select six distinct experts in range")
    counts = Counter(e for row in routes for e in row)
    blocks = []
    offset = 0
    for expert in sorted(counts):
        rows = [(t, slot) for t, row in enumerate(routes) for slot, e in enumerate(row) if e == expert]
        blocks.append({"expert": expert, "owner": expert // (E // P), "offset": offset, "rows": rows,
                       "row_offset": offset // SLOT, "weight_offset": expert * EXPERT, "weight_bytes": EXPERT})
        offset += len(rows) * SLOT
    return {"pairs": offset // SLOT, "bytes": len(counts) * EXPERT, "blocks": blocks,
            "w13_tasks": tile_tasks(counts, 64, 128), "w2_tasks": tile_tasks(counts, 64, 128, H)}


def sample(trials: int = 20000, seed: int = 20261026) -> list[dict]:
    """Independent continuous logits => uniform top-six subsets, not a model trace."""
    import numpy as np

    rng = np.random.default_rng(seed)
    totals = np.zeros((KMAX, 5), dtype=np.float64)
    for start in range(0, trials, 512):
        b = min(512, trials - start)
        scores = rng.random((b, KMAX, E))
        routes = np.argpartition(scores, -Q, axis=2)[:, :, -Q:]
        touched = np.zeros((b, E), dtype=bool)
        loads = np.zeros((b, P), dtype=np.int64)
        for t in range(KMAX):
            for q in range(Q):
                experts = routes[:, t, q]
                touched[np.arange(b), experts] = True
                loads[np.arange(b), experts // (E // P)] += 1
            owner_unique = touched.reshape(b, P, E // P).sum(axis=2)
            values = np.stack((touched.sum(axis=1), loads[:, 0], owner_unique[:, 0],
                               loads.max(axis=1), owner_unique.max(axis=1)), axis=1)
            totals[t] += values.sum(axis=0)
    return [dict(k=k + 1, unique=v[0], local_pairs=v[1], local_unique=v[2],
                 max_pairs=v[3], max_unique=v[4]) for k, v in enumerate(totals / trials)]


def fixed_target_weights() -> int:
    """Non-MoE immutable target operands, FP8 scales expanded as at runtime.

    Excludes embedding lookup tables (token-dependent), MTP, and all MoE weights
    already charged by arithmetic(). Includes attention, HC, Engram projections,
    norms, and the output head. This is an inventory model, not a runnable graph.
    """
    sizes = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "I8": 1, "F8_E8M0": 1}
    total = 0
    path = ROOT / "tests/server/models/checkpoints/deepseek_v4_1/tensors.tsv"
    for line in path.read_text().splitlines():
        name, dtype, shape, *multiplicity = line.split("\t")
        if not (name.startswith("layers.") or name in ("head.weight", "norm.weight")):
            continue
        if any(key in name for key in (".ffn.experts.", ".ffn.shared_experts.", ".ffn.gate.", ".engram.embed.", ".ffn_norm.")):
            continue
        n = math.prod(map(int, shape.split(",")))
        total += n * sizes[dtype] * (int(multiplicity[0]) if multiplicity else 1) * (32 if dtype == "F8_E8M0" else 1)
    return total


def table(headers: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
                     + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def smem_screen(bm: int, bn: int) -> int:
    buffers_and_barriers = 8 * 64 * (bm + bn) * 2 + 8 * 3 * 8
    return math.ceil(buffers_and_barriers / 128) * 128 + 127


def tables() -> str:
    rows = [arithmetic(k) for k in range(1, KMAX + 1)]
    sections = ["<!-- BEGIN WORKER A NUMBERS -->", "### Inputs and units", table(
        ["quantity", "value"], [["H / I / experts / top-k / cards / layers / maximum drafts", f"{H} / {I} / {E} / {Q} / {P} / {L} / {KMAX}"],
        ["HBM bytes/us; alpha us", f"{BW:,}; {ALPHA:.2f}"],
        ["gate/up bytes; down bytes; full expert bytes", f"{W13:,}; {EXPERT - W13:,}; {EXPERT:,}"],
        ["shared checkpoint bytes; expanded runtime bytes", f"{SHARED_DISK:,}; {SHARED:,}"],
        ["router weight+bias bytes; staging bytes per pair", f"{ROUTER:,}; {SLOT:,}"],
        ["target fixed non-MoE runtime-weight inventory B", f"{fixed_target_weights():,}"],
        ["48 expert blocks, one layer; forty layers (B/card)", f"{48 * EXPERT:,}; {L * 48 * EXPERT:,}"],
        ["48-slot CSR arena; 48x8-slot fixed arena (B/card)", f"{48 * SLOT:,}; {48 * 8 * SLOT:,}"],
        ["inactive bytes in one eight-row block at M=1", f"{7 * SLOT:,}"],
        ["offline / online dynamic shared budget (B)", f"{(207 - 3) * 1024:,} / {(220 - 3) * 1024:,}"],
        ["per-layer alpha; forty-layer alpha; two-alpha; three-alpha (us)", f"{ALPHA:.2f}; {L * ALPHA:.2f}; {2 * ALPHA:.2f}; {3 * ALPHA:.2f}"]]),
        "### Pairs, unique experts and local load", table(
        ["k", "pairs", "E[U] iid draws", "E[U] distinct top-six", "E[local pairs]", "E[local U]", "P(local pairs=0)"],
        [[r["k"], r["pairs"], f'{r["iid_u"]:.6f}', f'{r["u"]:.6f}', f'{r["local_pairs"]:.2f}',
          f'{r["local_u"]:.6f}', f'{r["p_zero"]:.6f}'] for r in rows]),
        "### Expected prefetch union per EP card per layer", table(
        ["k", "gate/up bytes", "complete expert bytes"],
        [[r["k"], f'{r["w13_union_local"]:.3f}', f'{r["full_union_local"]:.3f}'] for r in rows]),
        "### Candidate shapes (k=1 through 8 all have one M tile per active expert)", table(
        ["M x N", "W13 tiles/expert", "W2 tiles/expert", "M=1 row waste %", "eight-stage BF16 buffer+barrier+alignment B", "offline budget fits?"],
        [[f"{bm} x {bn}", math.ceil(2 * I / bn), math.ceil(H / bn), f"{100 * (1 - 1 / bm):.6f}",
          f"{smem_screen(bm, bn):,}",
          "yes" if smem_screen(bm, bn) <= (207 - 3) * 1024 else "no"] for bm, bn in SHAPES]),
        "### Shape work and actual default registration", table(
        ["k", "128-wide E[active W13 tiles]", "256-wide E[active W13 tiles]", "128-wide static W13 tasks", "256-wide static W13 tasks", "default W13 grid", "default W2 grid"],
        [[r["k"], f'{r["u"] * 36:.3f}', f'{r["u"] * 18:.3f}', r["pairs"] * 36, r["pairs"] * 18,
          str(default_grid(r["k"], 2 * I)), str(default_grid(r["k"], H))] for r in rows]),
        "### One-card MoE verification, shared expert + norm + routing + combine included", table(
        ["k", "logical activation+metadata B", "grouped union total B", "grouped us/layer", "current per-pair total B", "current us/layer", "128-wide policy tasks", "default tasks", "grouped us/40 layers"],
        [[r["k"], f'{r["activation"]:,}', f'{r["grouped_bytes"]:.3f}', f'{r["grouped_us"]:.3f}',
          f'{r["current_bytes"]:,}', f'{r["current_us"]:.3f}', r["policy_tasks"], r["default_tasks"],
          f'{L * r["grouped_us"]:.3f}'] for r in rows]),
        "### Whole target: conditional HBM accounting (not device latency)", table(
        ["k", "40 MoEs + fixed target weights B", "HBM us", "MoE policy tasks/40 layers", "MoE default tasks/40 layers", "saturated KV scenario extra B"],
        [[r["k"], f'{L * r["grouped_bytes"] + fixed_target_weights() + r["k"] * (2 * H + 2 * 24 * 264):.3f}',
          f'{(L * r["grouped_bytes"] + fixed_target_weights() + r["k"] * (2 * H + 2 * 24 * 264)) / BW:.3f}',
          L * r["policy_tasks"], L * r["default_tasks"], L * r["k"] * (128 + 512) * 528] for r in rows]),
        "### Communication per MoE layer (sent bytes, not send+receive)", table(
        ["k", "AR payload/rank B", "ring proxy/rank B", "ring proxy/node B", "A2A pair-only/node B", "A2A shared-fused/node B", "A2A dedup+shared/node B", "A2A shared+restore/node B", "AR us", "two A2A alpha proxy us", "A2A+restore alpha proxy us"],
        [[r["k"], r["payload"], r["ring_rank"], r["ring_node"], f'{r["a2a_pairs"]:.0f}',
          f'{r["a2a_fused"]:.0f}', f'{r["a2a_dedup"]:.3f}', f'{r["a2a_restore"]:.0f}', f'{ALPHA:.2f}', f'{2 * ALPHA:.2f}', f'{3 * ALPHA:.2f}']
         for r in rows if r["k"] in (1, 2, 4, 8)]),
        "### Variable-length activation reservation waste per EP card", table(
        ["k", "eight slots only for touched experts: E[waste B]", "eight slots for all 48: E[waste B]", "48-slot CSR arena: E[unused B]"],
        [[r["k"], f'{r["active_block_waste"]:.3f}', f'{r["fixed_block_waste"]:.0f}', f'{(48 - r["local_pairs"]) * SLOT:.0f}'] for r in rows]),
        "<!-- END WORKER A NUMBERS -->"]
    return "\n\n".join(sections)


def crosscheck_tables(snapshot: dict) -> str:
    """Reconcile the archived post-commit worker-B numbers against current A."""
    assert (snapshot["b_w13"], snapshot["b_w2"], snapshot["b_expert"], snapshot["b_shared"]) == (
        W13, EXPERT - W13, EXPERT, SHARED)
    rows = []
    for ref in snapshot["rows"]:
        k = ref["k"]
        current = arithmetic(k)
        metadata = 12 * E * k + 12 * (E + 1)
        assert math.isclose(current["u"], ref["b_u"], rel_tol=0, abs_tol=1e-11)
        assert math.isclose(current["grouped_bytes"], ref["b_bytes"] + metadata, rel_tol=0, abs_tol=1e-5)
        assert current["current_bytes"] == ref["b_pair_bytes"] + metadata
        assert current["activation"] == ref["b_payload"] + metadata
        assert current["default_tasks"] == ref["b_tasks"]
        assert current["a2a_pairs"] - ref["b_pair_network"] == 84 * k
        rows.append([k, f'{ref["initial_a_bytes"]:.3f}', f'{current["grouped_bytes"]:.3f}',
                     f'{ref["b_bytes"]:.3f}', metadata, ref["initial_a_tasks"], current["default_tasks"], ref["b_tasks"]])
    return table(["k", "initial A B/layer", "corrected A B/layer", "B B/layer", "A metadata B/layer", "initial A tasks", "corrected A tasks", "B tasks"], rows) + "\n\n" + table(
        ["quantity", "A", "B"], [
        ["stage metadata fields", "token, slot", "token, slot, route weight"],
        ["staging bytes per pair", SLOT, snapshot["b_row_bytes"]],
        ["maximum per-expert capacity B", KMAX * SLOT, snapshot["b_slab_bytes"]],
        ["per-rank worst-case arena capacity B", Q * KMAX * SLOT, snapshot["b_pool_bytes"]],
        ["pair A2A metadata beyond B, B per k", 84, 0]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crosscheck-snapshot", type=Path)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--trials", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--check-report", type=Path)
    args = parser.parse_args()
    if args.crosscheck_snapshot:
        print(crosscheck_tables(json.loads(args.crosscheck_snapshot.read_text())))
    elif args.check_report:
        if tables() not in args.check_report.read_text():
            sys.exit("worker A report tables are stale")
        print("worker A report tables match the arithmetic")
    elif args.sample:
        print(json.dumps(sample(args.trials, args.seed), indent=2))
    else:
        print(tables())


if __name__ == "__main__":
    main()
