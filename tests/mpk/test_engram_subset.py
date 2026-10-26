"""The subset flag reaches the executable plan and survives collection without a device adapter."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest

from lab import compare
from superinfer.engine import _mpk_v41, mpk
from superinfer.logs.run_log import collect, read_run
from superinfer.mpk.builders import deepseek_v4_1, weights
from superinfer.server.args import parse_args
from superinfer.server.launch import build_runtime

pytestmark = pytest.mark.portable
LINE = "ENGRAM-FREE SUBSET: layers 1,14 lookups not run"


def test_subset_cli_choice_reaches_the_checkpoint_plan(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_bytes(weights.FIXTURE_CONFIG.read_bytes())
    observed = []

    def mapped(index, plan, **kwargs):
        return SimpleNamespace(unmapped_ops=[])

    class ReachedPlan(Exception):
        pass

    def preflight(config):
        plan, _ = _mpk_v41.map_checkpoint(config, deepseek_v4_1)
        observed.append(plan)
        raise ReachedPlan

    monkeypatch.setattr(weights, "open_checkpoint", lambda root: object())
    monkeypatch.setattr(weights, "map_parameters", mapped)
    monkeypatch.setattr(mpk, "_preflight", preflight)
    for flag in ([], ["--drop-engram-layers"]):
        args = parse_args(["--engine", "mpk", "--model", str(tmp_path), "--max-model-len", "4096", *flag])
        with pytest.raises(ReachedPlan):
            build_runtime(args)
        assert observed[-1].dropped_engram_layers == ((1, 14) if flag else ())
    assert observed[-1].unmodeled["engram_layer_ids"] == LINE
    assert observed[0].unmodeled["engram_layer_ids"] != LINE


def test_subset_run_record_summary_and_standalone_comparison_name_excluded_layers(tmp_path):
    server = tmp_path / "server.log"
    server.write_text(json.dumps({"event": "mpk_runtime_bound", "runtime": "cpu", "excluded_engram_layers": [1, 14]}) + "\n")
    directory = collect(tmp_path / "mpk", engine="mpk", runtime="cpu", model_dir=None, gpus=1, server_log=server)
    run = read_run(directory)["run"]
    assert run["excluded_engram_layers"] == [1, 14] and run["subset"] == LINE
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["excluded_engram_layers"] == [1, 14] and summary["subset"] == LINE
    # Only this CPU row is present. The standalone reader must keep its omissions visible.
    # Supply a clean fixture commit so comparison is independent of the developer's checkout state.
    record = directory / "run.jsonl"
    rows = [json.loads(line) for line in record.read_text().splitlines()]
    rows[0]["commit"]["dirty"] = False
    record.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = io.StringIO()
    assert compare.main(["--rows", "deepinfer,mpk,ref", "pending", str(directory), "pending"], stdout=output) == 0
    assert output.getvalue().splitlines().count(LINE) == 1
