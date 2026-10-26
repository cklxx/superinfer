"""Task 3 of docs/reports/8card-design.md: the builder's TP/EP cut, rank r of (8, 8, 8).

- per rank, the release's stored bytes (tensors.tsv, main stack) are M = 64.78 GB +- 0.1;
- every split checkpoint tensor is partitioned exactly by the 8 ranks' slices, and every replicated one is whole on
  all 8; every routed expert lives on exactly one rank;
- a rank plan of the release config has 8 heads, o_group r, a wo_b slice, experts [48r, 48r+48), 288 shared columns,
  1/8 of lm_head and of each Engram table, and 81 allreduce ops (40 + 40 + the slotted argmax), 2 Engram gathers;
- on a tiny checkpoint, every rank's weights fused from its own slices of the checkpoint concatenate back to the
  uncut plan's fused weights exactly, and replicated weights are bit-equal on every rank.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.shard import ShardError
from superinfer.mpk.builders.tp_shard import (ALLREDUCE_OPS, rank_bytes, rank_parameters, rank_slice, read_tensor_table,
                                              split_axis, tp_shards)

CHECKPOINT = Path(__file__).resolve().parents[1] / "server/models/checkpoints/deepseek_v4_1"
RELEASE = json.loads((CHECKPOINT / "config.json").read_text())
T = RELEASE["text_config"]
WORLD = 8
# tiny widths a world of 8 cuts: one head and one o_group per rank, 2 routed experts, 16 shared columns
CUT_WIDTHS = {"o_groups": 8}


@pytest.fixture(scope="module")
def table():
    return [row for row in read_tensor_table(CHECKPOINT / "tensors.tsv") if not row[0].startswith("mtp.")]


@pytest.fixture(scope="module")
def release_shards():
    plan = build_v41_graph(RELEASE, seq_len=2048, max_new=256)
    return plan, tp_shards(plan, WORLD, config=RELEASE)


@pytest.mark.portable
def test_every_rank_holds_64_78_gb(table):
    per = [rank_bytes(table, r, WORLD, T["n_routed_experts"]) for r in range(WORLD)]
    assert all(abs(m / 1e9 - 64.78) <= 0.1 for m in per), [m / 1e9 for m in per]
    assert max(per) - min(per) < 1e6  # Engram's uneven rows: 384016682 / 8 is not whole


@pytest.mark.portable
def test_split_tensors_are_partitioned_and_replicated_ones_are_whole(table):
    split = replicated = 0
    owners: dict[str, list[int]] = {}
    for name, _, shape in table:
        cuts = [rank_slice(name, shape, r, WORLD, T["n_routed_experts"]) for r in range(WORLD)]
        axis = split_axis(name)
        if axis == "expert":
            owners[name] = [r for r, c in enumerate(cuts) if c is not None]
            assert all(c is None or c == tuple(slice(0, d) for d in shape) for c in cuts)
        elif axis is None:
            replicated += 1
            assert cuts == [tuple(slice(0, d) for d in shape)] * WORLD, name
        else:
            split += 1
            spans = [(c[axis].start, c[axis].stop) for c in cuts]
            assert spans[0][0] == 0 and spans[-1][1] == shape[axis], name
            assert all(a[1] == b[0] for a, b in zip(spans, spans[1:])), name  # disjoint, no gap
            assert all(c[i] == slice(0, d) for c in cuts for i, d in enumerate(shape) if i != axis), name
    assert all(len(r) == 1 for r in owners.values())
    # each rank owns 48 of the 384 experts of every layer
    layer1 = [r[0] for n, r in owners.items() if n.startswith("layers.1.ffn.experts.") and n.endswith("w1.weight")]
    assert [layer1.count(r) for r in range(WORLD)] == [48] * WORLD
    assert split and replicated


@pytest.mark.portable
def test_rank_plans_of_the_release_config(release_shards):
    plan, shards = release_shards
    assert len(plan.ops) == 901
    for r, shard in enumerate(shards):
        ops = shard.plan.ops
        assert len(ops) == 901 + 81 + 2 and [op.index for op in ops] == list(range(984))  # + argmax pack, unpack
        assert len(shard.allreduces) == 81
        assert sum(op.name == "allreduce" for op in ops) == 80 and sum(op.name == "argmax_allreduce" for op in ops) == 1
        first = {op.name: op for op in reversed(ops) if op.layer == 2}
        assert first["q_b_proj"].weights["Wq.B"] == (8 * 512, 1280)  # 8 heads of 512
        assert first["attend_split"].inputs["q"] == (1, 8, 512)
        assert first["attend_merge"].weights["attn_sink"] == (8,)
        assert first["wv_group"].repeat == 1 and first["wv_group"].notes[0].endswith(f"[{r}, {r + 1})")
        assert first["o_proj"].weights["out_proj"] == (5120, 1024)
        assert ("residual" in first["o_proj"].inputs) == (r == 0) == ("residual" in first["shared_w2"].inputs)
        assert first["shared_w13"].weights["shared_experts.w13"] == (2 * 288, 5120)
        assert first["shared_w2"].weights["shared_experts.w2"] == (5120, 288)
        assert first["experts_w13"].weights["experts.w13"] == (48, 4608, 5120)
        assert shard.experts == (48 * r, 48 * r + 48)
        assert shard.vocab == (16160 * r, 16160 * (r + 1))
        assert next(op for op in ops if op.name == "lm_head").weights["lm_head"] == (16160, 5120)
        assert [layer for layer, _ in shard.gathers] == [1, 14]
    for i, n in enumerate(T["engram_num_embeddings"]):
        spans = [s.gathers[i][1] for s in shards]
        assert spans[0][0] == 0 and spans[-1][1] == n and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


@pytest.mark.portable
def test_an_uneven_cut_is_refused():
    cfg = weights.synthetic_config(2, 8, tiny=True)  # o_groups 2
    plan = build_v41_graph(cfg, seq_len=8, max_new=8)
    with pytest.raises(ShardError, match="o_groups=2 is not divisible by 8"):
        tp_shards(plan, WORLD)


def _tensors(root: Path) -> dict[str, torch.Tensor]:
    out = {}

    def keep(name, dtype, shape, data):
        kind = {"BF16": torch.bfloat16, "F32": torch.float32}[dtype]
        out[name] = torch.frombuffer(bytearray(data), dtype=kind).reshape(shape)

    load_checkpoint(str(root), keep)
    return out


def test_rank_weights_concatenate_to_the_uncut_weights(tmp_path):
    root = weights.write_synthetic(tmp_path / "tiny", layers=2, experts=16, tiny=True, widths=CUT_WIDTHS)
    index = weights.open_checkpoint(root)
    plan = build_v41_graph(index.config, seq_len=8, max_new=8)
    pmap = weights.map_parameters(index, plan)
    whole = weights.fuse_weights(plan, pmap, _tensors(root))
    shapes = {n: (t.dtype, t.shape) for n, t in index.tensors.items()}
    shards = tp_shards(plan, WORLD)
    n = index.config["text_config"]["n_routed_experts"]
    ranks = []
    for shard in shards:
        rmap = rank_parameters(pmap, plan, shard, shapes)
        tensors = {}
        for name, t in _tensors(root).items():
            cut = rank_slice(name, t.shape, shard.rank, WORLD, n)
            if name in rmap.entries and cut is not None:
                tensors[name] = t[cut].contiguous()
        assert set(tensors) == set(rmap.entries)
        assert sum(rmap.nbytes.values()) == sum(t.numel() * t.element_size() for t in tensors.values())
        fused = weights.fuse_weights(shard.plan, rmap, tensors)
        ranks.append({(shard.source[i], key): w for (i, key), w in fused.items()})
    cat = {"Wq.B": 0, "Wv.group": 0, "attn_sink": 0, "experts.w13": 0, "experts.w2": 0, "lm_head": 0,
           "out_proj": 1, "shared_experts.w2": 1}
    for (index_, key), w in whole.items():
        parts = [rank[(index_, key)] for rank in ranks]
        if key in cat:
            assert torch.equal(torch.cat(parts, dim=cat[key]), w), key
        elif key == "shared_experts.w13":  # each rank holds its rows of w1, then the same rows of w3
            halves = [p.chunk(2) for p in parts]
            assert torch.equal(torch.cat([h[0] for h in halves] + [h[1] for h in halves]), w)
        else:
            assert all(torch.equal(p, w) for p in parts), key
    assert sum(op.name in ALLREDUCE_OPS for op in shards[0].plan.ops) == 2 * 2 + 1
