"""The session refuses Engram before reading any checkpoint payload or touching a device."""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
from pathlib import Path

from superinfer.mpk.adapters.mirage import run_preflight, wire
from superinfer.mpk.adapters.mirage.engram_budget import format_budget
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.tp_shard import tp_shards
from superinfer.mpk.builders.weights import FIXTURE_CONFIG

ROOT = Path(__file__).resolve().parents[2]


def test_release_preflight_refuses_in_one_line_without_loading(monkeypatch, capsys):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert name != "torch" and ".runtime" not in name, name
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    assert run_preflight.main([]) == 3
    line = capsys.readouterr().out.strip()
    assert line.startswith("REFUSED: Engram layers 1,14 lookups not run;")
    assert "\n" not in line
    for fact in ("366.22 GiB", "45.78 GiB per rank over 8", "82.10 GiB", "111.62 GiB budget", "29.52 GiB headroom"):
        assert fact in line


def test_preflight_dry_rehearsal_audits_the_default_device_refusal(capsys):
    assert run_preflight.main(["--dry-run"]) == 0
    assert "REFUSED: Engram layers 1,14" in capsys.readouterr().out


def test_run_script_books_early_engram_refusal_with_zero_spend(tmp_path):
    # Only config.json exists: no tokenizer, shard header or checkpoint payload can have been loaded.
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_bytes(FIXTURE_CONFIG.read_bytes())
    result = subprocess.run(["bash", str(ROOT / "scripts/run-v41-mpk.sh"), str(model)], cwd=ROOT,
                            env={**os.environ, "PY": sys.executable, "RUNS": str(tmp_path / "runs")},
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 3, result.stdout + result.stderr
    assert "STEP preflight exit=3" in result.stdout and "s REFUSED" in result.stdout
    assert "FAIL" not in result.stdout and "=== deepinfer" not in result.stdout
    row = json.loads((tmp_path / "runs/ledger.jsonl").read_text().splitlines()[-1])
    assert (row["verdict"], row["step_reached"], row["gpu_min"]) == ("REFUSED", "preflight", 0)


def test_explicit_subset_keeps_omissions_visible_and_drops_every_rank_gather(tmp_path, capsys):
    cfg = json.loads(FIXTURE_CONFIG.read_text())
    original = json.dumps(cfg, sort_keys=True)
    whole = build_v41_graph(cfg, seq_len=8, max_new=1)
    subset = build_v41_graph(cfg, seq_len=8, max_new=1, drop_engram_layers=True)
    assert whole.dropped_engram_layers == ()
    assert subset.dropped_engram_layers == (1, 14)
    line = "ENGRAM-FREE SUBSET: layers 1,14 lookups not run"
    assert subset.unmodeled["engram_layer_ids"] == line
    wire.require_engram_support(subset)
    for shard in tp_shards(subset, world=8, config=cfg):
        assert not shard.gathers
        assert shard.plan.unmodeled["engram_layer_ids"] == line
        wire.require_engram_support(shard.plan)
    assert json.dumps(cfg, sort_keys=True) == original
    record = tmp_path / "plan.json"
    assert run_preflight.main(["--drop-engram-layers", "--record", str(record)]) == 0
    output = capsys.readouterr().out.strip()
    saved = json.loads(record.read_text())
    assert saved["dropped_engram_layers"] == [1, 14] and saved["unmodeled"]["engram_layer_ids"] == line
    assert output == line + "\n" + format_budget(subset, saved["engram_budget"])


def test_cpu_rehearsal_records_its_wall_cap_without_changing_the_measurement_load(tmp_path):
    import yaml

    from lab.config import load
    from lab.run import _load

    script = (ROOT / "scripts/run-v41-mpk.sh").read_text()
    start = script.index("cpu_lab_config() {")
    end = script.index("\n}\n", start) + 3
    function = script[start:end]
    source = ROOT / "lab/configs/s3_mpk.yaml"
    original = source.read_bytes()
    destination = tmp_path / "cpu.yaml"
    result = subprocess.run(["bash", "-c", function + '\ncpu_lab_config "$1" "$2"', "cpu-config", str(source), str(destination)],
                            env={**os.environ, "PY": sys.executable, "LAB_TIMEOUT_S": "720"},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert load(destination).abort.max_minutes == 12
    assert _load(load(destination)) == _load(load(source))
    copied = yaml.safe_load(destination.read_text())
    copied["abort"].pop("max_minutes")
    assert copied == yaml.safe_load(original)
    assert source.read_bytes() == original
