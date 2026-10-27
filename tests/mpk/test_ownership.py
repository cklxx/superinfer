"""Strict ownership of the V4.1 checkpoint under the (8, 8, 8) cut (superinfer/mpk/builders/ownership.py).

Over every tensor of tensors.tsv (the main stack and mtp.*, `{e}` rows expanded to one tensor per expert):
(a) the owners' bytes add up to 100% of the checkpoint's bytes, tensor by tensor;
(b) no element has two owners: along the cut axis the owners' ranges tile [0, n) exactly once, and each routed
    expert has exactly one owner;
(c) every tensor deliberately replicated is listed by name in REPLICATED with the bytes it duplicates and why;
    strict ownership lists none;
and: every tensor the serving cut replicates is listed in SERVING_REPLICAS under the collective it avoids;
FP8 codes and their scales are cut on the same 32-row blocks; the committed map
(docs/reports/artifacts/v41-ownership-w8.tsv) is what the code produces; today's tp_shard cut, for the record,
holds 2,403,743,168 B per rank that every other rank also holds.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from superinfer.mpk.builders import ownership
from superinfer.mpk.builders.tp_shard import _WIDTH, rank_slice, read_tensor_table, split_axis

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "tests/server/models/checkpoints/deepseek_v4_1"
ARTIFACT = ROOT / "docs/reports/artifacts/v41-ownership-w8.tsv"
T = json.loads((CHECKPOINT / "config.json").read_text())["text_config"]
WORLD = 8
TOTAL = 509_315_486_040  # every tensor of tensors.tsv at its stored width


def _experts(name):
    return T["dspark_n_routed_experts"] if name.startswith("mtp.") else T["n_routed_experts"]


@pytest.fixture(scope="module")
def tensors():
    return read_tensor_table(CHECKPOINT / "tensors.tsv")


def _nbytes(dtype, cut):
    return math.prod(s.stop - s.start for s in cut) * _WIDTH[dtype]


@pytest.mark.portable
def test_owners_cover_every_byte_once(tensors):
    total = owned = 0
    per_rank = [0] * WORLD
    for name, dtype, shape in tensors:
        full = math.prod(shape) * _WIDTH[dtype]
        parts = ownership.owners(name, dtype, shape, WORLD, _experts(name))
        assert parts, name
        got = sum(_nbytes(dtype, cut) for _, cut in parts)
        assert got == full, (name, got, full)  # (a), tensor by tensor
        ranks = [r for r, _ in parts]
        assert len(ranks) == len(set(ranks)), name  # one contiguous range per owner
        axes = {i for _, cut in parts for i, (s, d) in enumerate(zip(cut, shape)) if (s.start, s.stop) != (0, d)}
        assert len(axes) <= 1, name
        if axes:  # (b): the ranges tile the cut axis once, in rank order
            (axis,) = axes
            spans = sorted((cut[axis].start, cut[axis].stop) for _, cut in parts)
            assert spans[0][0] == 0 and spans[-1][1] == shape[axis], name
            assert all(a[1] == b[0] for a, b in zip(spans, spans[1:])), name
        else:
            assert len(parts) == 1, name  # a tensor owned whole has exactly one owner (a routed expert)
        for r, cut in parts:
            per_rank[r] += _nbytes(dtype, cut)
        total += full
        owned += got
    assert total == owned == TOTAL
    # 63.664 GB each; the tensors with fewer rows than ranks (hc_*_scale, engram.{q,k}_weight, confidence_head) and the
    # Engram tables' uneven rows are the difference
    assert max(per_rank) - min(per_rank) < 64 << 10, per_rank
    assert all(abs(b / 1e9 - 63.664) < 0.001 for b in per_rank), per_rank


@pytest.mark.portable
def test_each_routed_expert_has_one_owner_holding_its_whole_codes_and_scales(tensors):
    owner_of = {}
    for name, dtype, shape in tensors:
        m = re.search(r"^(.*)\.experts\.(\d+)\.", name)
        if not m:
            continue
        (r, cut), = ownership.owners(name, dtype, shape, WORLD, _experts(name))
        assert cut == tuple(slice(0, d) for d in shape)
        assert owner_of.setdefault((m.group(1), int(m.group(2))), r) == r, name  # w1, w2, w3 and scales together
    main = [r for (p, e), r in owner_of.items() if p == "layers.0.ffn"]
    assert [main.count(r) for r in range(WORLD)] == [48] * WORLD
    draft = [r for (p, e), r in owner_of.items() if p == "mtp.0.ffn"]
    assert [draft.count(r) for r in range(WORLD)] == [16] * WORLD


@pytest.mark.portable
def test_fp8_codes_and_scales_are_cut_on_the_same_blocks(tensors):
    shapes = {name: (dtype, shape) for name, dtype, shape in tensors}
    checked = 0
    for name, (dtype, shape) in shapes.items():
        if dtype != "F8_E4M3" or not name.endswith(".weight") or ".experts." in name:
            continue
        sname = name[:-len(".weight")] + ".scale"
        sdtype, sshape = shapes[sname]
        codes = dict(ownership.owners(name, dtype, shape, WORLD))
        scales = dict(ownership.owners(sname, sdtype, sshape, WORLD))
        assert codes.keys() == scales.keys(), name
        per_row = sshape[0] == shape[0]  # the Engram tables: one exponent per row and 32 columns
        for r, cut in codes.items():
            c, sc = cut[0], scales[r][0]
            if per_row:
                assert (c.start, c.stop) == (sc.start, sc.stop), (name, r)
            else:  # 32 x 32 blocks: the rows a rank owns are whole blocks, and it owns those blocks' scales
                assert (c.start, min(c.stop, shape[0])) == (sc.start * 32, min(sc.stop * 32, shape[0])), (name, r)
            if len(shape) == 2:
                assert (cut[1].start, cut[1].stop) == (scales[r][1].start * 32, min(scales[r][1].stop * 32,
                                                                                    shape[1])), (name, r)
        checked += 1
    assert checked > 300


@pytest.mark.portable
def test_replication_is_listed_by_name_with_bytes_and_reason(tensors):
    # (c): strict ownership replicates nothing; an entry would have to name tensors, the bytes it duplicates
    # ((world - 1) copies) and the measured reason it cannot be owned
    assert ownership.REPLICATED == {}
    for pattern, reason in ownership.REPLICATED.items():
        hits = [(n, d, s) for n, d, s in tensors if re.search(pattern, n)]
        assert hits and reason.strip(), pattern
    assert all(len(ownership.owners(n, d, s, WORLD, _experts(n))) <= WORLD for n, d, s in tensors[:2000])


@pytest.mark.portable
@pytest.mark.parametrize("world", [4, 8])
def test_the_committed_map_is_what_the_code_produces(world):
    table = ownership.ownership_table(ownership.read_rows(str(CHECKPOINT / "tensors.tsv")), world,
                                      n_main=T["n_routed_experts"], n_mtp=T["dspark_n_routed_experts"])
    assert ARTIFACT.with_name(f"v41-ownership-w{world}.tsv").read_text() == ownership.format_table(table)
    assert sum(t.nbytes for t in table) == TOTAL
    per_rank = [sum(t.rank_bytes(r) for t in table) for r in range(world)]
    assert sum(per_rank) == TOTAL
    # strict ownership at world 4: 127.329 GB each, twice world 8's 63.664
    assert all(abs(b / 1e9 - {4: 127.329, 8: 63.664}[world]) < 0.001 for b in per_rank), per_rank


@pytest.mark.portable
def test_todays_cut_holds_2_404_gb_of_replicas_per_rank_and_no_mtp(tensors):
    main = [(n, d, s) for n, d, s in tensors if not n.startswith("mtp.")]
    replicated = sum(math.prod(s) * _WIDTH[d] for n, d, s in main if split_axis(n) is None)
    assert replicated == 2_403_743_168  # of the 64,776,101,632 B rank 0 holds today
    held = [sum(_nbytes(d, c) for n, d, s in main if (c := rank_slice(n, s, r, WORLD, 384)) is not None)
            for r in range(WORLD)]
    assert held[0] == 64_776_101_632
    once = sum(math.prod(s) * _WIDTH[d] for n, d, s in main)
    assert sum(held) - once == (WORLD - 1) * replicated  # 518.209 GB held for a 501.383 GB main stack


@pytest.mark.portable
def test_the_serving_replicas_are_listed_by_the_collective_each_avoids(tensors):
    # every tensor tp_shard keeps whole on all ranks falls under one SERVING_REPLICAS entry (the first that matches);
    # the per-entry bytes are the 8card-design.md section 7.7 table
    got = {pattern: 0 for pattern in ownership.SERVING_REPLICAS}
    for n, d, s in tensors:
        if n.startswith("mtp.") or split_axis(n) is not None:
            continue
        pattern = next(p for p in ownership.SERVING_REPLICAS if re.search(p, n))
        got[pattern] += math.prod(s) * _WIDTH[d]
    assert [(why.split(",")[0].split(":")[0], b) for why, b in zip(ownership.SERVING_REPLICAS.values(), got.values())] \
        == [("G_E", 1_323_841_024), ("none", 964_096), ("G_A", 406_681_600), ("G_I", 42_508_288),
            ("G_R", 157_409_280), ("G_H", 157_295_040), ("G_X", 315_043_840)]
    assert sum(got.values()) == 2_403_743_168
