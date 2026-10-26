"""The release's real headers and TP row cuts conserve every dropped byte, rank by rank."""

import copy
import json
from dataclasses import replace

import pytest

from superinfer.mpk.adapters.mirage import run_preflight
from superinfer.mpk.adapters.mirage.engram_budget import audit_budget, format_budget, validate_budget
from superinfer.mpk.adapters.mirage.single_card import release_cut
from superinfer.mpk.builders import deepseek_v4_1 as b41
from superinfer.mpk.builders.engram_subset import tables_from_config
from superinfer.mpk.builders.tp_shard import rank_slice, tp_shards
from superinfer.mpk.builders.weights import FIXTURE_CONFIG

WORLD = 8


@pytest.fixture(scope="module")
def release_budget():
    cfg = json.loads(FIXTURE_CONFIG.read_text())
    plan = b41.build_v41_graph(cfg, seq_len=4095, max_new=1, drop_engram_layers=(1, 14))
    original = copy.deepcopy(cfg)
    report = audit_budget(plan, cfg, WORLD)
    assert cfg == original
    return cfg, plan, report


def test_subset_plus_dropped_equals_wired_on_every_release_rank(release_budget):
    cfg, plan, report = release_budget
    cut = release_cut(WORLD)
    for rank, (wired, subset) in enumerate(zip(report["wired"]["ranks"], report["subset"]["ranks"], strict=True)):
        dropped_bytes = 0
        for layer, rows in zip(cfg["text_config"]["engram_layer_ids"], cfg["text_config"]["engram_num_embeddings"], strict=True):
            dim = cfg["text_config"]["engram_head_dim"]
            cut_rows = rank_slice(f"layers.{layer}.engram.embed.weight", (rows, dim), rank, WORLD, 384)[0]
            dropped_bytes += (cut_rows.stop - cut_rows.start) * dim * 2
        wired_bytes, subset_bytes = wired["total_bytes"], subset["total_bytes"]
        assert subset_bytes + dropped_bytes == wired_bytes, rank
        assert subset_bytes == cut["rank_bytes"][rank]
        assert wired["engram_table_bytes"] == dropped_bytes
        assert subset["engram_table_bytes"] == 0
    for shard in tp_shards(plan, WORLD, config=cfg):
        assert not shard.gathers


def test_each_dropped_table_names_every_actual_tp_owner(release_budget):
    cfg, plan, report = release_budget
    shards = tp_shards(b41.build_v41_graph(cfg, seq_len=4095, max_new=1), WORLD, config=cfg)
    assert len(report["tables"]) == len(plan.dropped_engram_tables) == 2
    for table in report["tables"]:
        assert table["table_bytes"] == table["rows"] * cfg["text_config"]["engram_head_dim"] * 2
        assert sum(owner["table_bytes"] for owner in table["owners"]) == table["table_bytes"]
        for rank, owner in enumerate(table["owners"]):
            assert owner["rank"] == rank
            assert (owner["row_start"], owner["row_end"]) == dict(shards[rank].gathers)[table["layer"]]
    # Uneven row counts must survive the printout instead of being rounded to equal shares.
    assert len({owner["table_bytes"] for owner in report["tables"][1]["owners"]}) == 2


@pytest.mark.parametrize("rank", range(WORLD))
def test_mismatched_subset_is_refused_even_when_its_components_and_total_agree(release_budget, rank):
    report = copy.deepcopy(release_budget[2])
    row = report["subset"]["ranks"][rank]
    row["wired_task_bytes"] += 1
    row["total_bytes"] += 1
    row["headroom_bytes"] -= 1
    report["subset"]["total_bytes"] += 1
    with pytest.raises(ValueError, match=rf"rank {rank} subset_bytes \+ dropped_bytes != wired_bytes"):
        validate_budget(report)


@pytest.mark.parametrize("name", ["wired", "subset"])
def test_incorrect_printed_total_is_refused(release_budget, name):
    _, plan, original = release_budget
    report = copy.deepcopy(original)
    report[name]["total_bytes"] += 1
    with pytest.raises(ValueError, match=f"{name} rank bytes do not sum to stated total"):
        format_budget(plan, report)


def test_incorrect_table_owner_bytes_are_refused(release_budget):
    report = copy.deepcopy(release_budget[2])
    report["tables"][0]["owners"][0]["table_bytes"] += 512
    with pytest.raises(ValueError, match="owner bytes do not sum"):
        validate_budget(report)


def test_cross_rank_byte_transfer_is_refused_despite_unchanged_global_total(release_budget):
    report = copy.deepcopy(release_budget[2])
    for rank, delta in ((0, 512), (1, -512)):
        row = report["subset"]["ranks"][rank]
        row["wired_task_bytes"] += delta
        row["total_bytes"] += delta
        row["headroom_bytes"] -= delta
    assert sum(row["total_bytes"] for row in report["subset"]["ranks"]) == report["subset"]["total_bytes"]
    with pytest.raises(ValueError, match="rank 0 subset_bytes"):
        validate_budget(report)


def test_dropped_layers_cannot_print_without_a_table_record(release_budget):
    _, plan, _ = release_budget
    plan = replace(plan, dropped_engram_tables=())
    with pytest.raises(ValueError, match="lack matching table byte records"):
        b41.format_plan(plan)
    with pytest.raises(ValueError, match="lack matching table byte records"):
        plan.as_json()


def test_capacity_audit_cannot_print_another_plans_omissions(release_budget):
    cfg, _, report = release_budget
    plan = b41.build_v41_graph(cfg, seq_len=4095, max_new=1, drop_engram_layers=(1,))
    with pytest.raises(ValueError, match="printed omissions disagree"):
        format_budget(plan, report)


@pytest.mark.parametrize("missing", ["engram_num_embeddings", "engram_head_dim"])
def test_omission_without_table_dimensions_fails_loudly(missing):
    cfg = json.loads(FIXTURE_CONFIG.read_text())
    del cfg["text_config"][missing]
    with pytest.raises(ValueError, match="Engram table audit needs"):
        b41.build_v41_graph(cfg, seq_len=8, max_new=1, drop_engram_layers=(1, 14))


def test_preflight_prints_two_tables_with_exact_totals_and_records_the_same_audit(tmp_path, capsys, release_budget):
    _, plan, report = release_budget
    record = tmp_path / "plan.json"
    assert run_preflight.main(["--drop-engram-layers", "1,14", "--ranks", "8", "--record", str(record)]) == 0
    lines = capsys.readouterr().out.splitlines()
    saved = json.loads(record.read_text())
    assert saved["engram_budget"] == report
    assert saved["dropped_engram_layers"] == [1, 14]
    assert lines[1:] == format_budget(plan, report).splitlines()
    drops = [line for line in lines if line.startswith("DROP Engram")]
    assert len(drops) == 2
    for table, line in zip(report["tables"], drops, strict=True):
        assert f"layer={table['layer']}" in line and f"table_bytes={table['table_bytes']}" in line
        assert all(f"rank={owner['rank']}:" in line for owner in table["owners"])
    for name in ("wired", "subset"):
        start = lines.index(f"{name} plan (8 ranks):") + 2
        rows = [[int(cell) for cell in line.split()] for line in lines[start:start + WORLD]]
        stated = int(lines[start + WORLD].split()[1])
        assert [row[0] for row in rows] == list(range(WORLD))
        assert all(tasks + tables == total for _, tasks, tables, total, _ in rows)
        assert sum(row[3] for row in rows) == stated == report[name]["total_bytes"]


def test_builder_prints_each_drop_and_serializes_its_exact_table_bytes(capsys):
    args = ["--config", str(FIXTURE_CONFIG), "--seq-len", "4095", "--max-new", "1",
            "--drop-engram-layers", "1,14", "--ranks", "8"]
    assert b41.main([*args, "--print-plan"]) == 0
    printed = capsys.readouterr().out
    tables = tables_from_config(json.loads(FIXTURE_CONFIG.read_text()))
    for table in tables:
        assert f"DROP Engram layer={table.layer}" in printed
        assert f"table_bytes={table.table_bytes}" in printed
    assert b41.main([*args, "--json"]) == 0
    saved = json.loads(capsys.readouterr().out)
    assert [table["table_bytes"] for table in saved["dropped_engram_tables"]] == [table.table_bytes for table in tables]
