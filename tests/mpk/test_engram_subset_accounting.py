"""Excluded table capacity remains auditable without loading a checkpoint or device."""

import json

import pytest

from superinfer.logs.run_log import collect, read_run
from superinfer.mpk.builders.engram_subset import table_bytes_per_rank
from superinfer.mpk.builders.weights import FIXTURE_CONFIG

pytestmark = pytest.mark.portable
RELEASE_BYTES = [49153462272, 49153462272, 49153462272, 49153462784,
                 49153462272, 49153462272, 49153462272, 49153462784]


def test_release_excluded_capacity_preserves_uneven_rows_and_total():
    config = json.loads(FIXTURE_CONFIG.read_text())
    assert table_bytes_per_rank(config, [1, 14], 8) == RELEASE_BYTES
    assert table_bytes_per_rank(config, [1, 14], 1) == [393227699200]
    assert sum(RELEASE_BYTES) == 393227699200
    # Only layer 14 is excluded: the first table must contribute no bytes.
    assert table_bytes_per_rank(config, [14], 8) == [24577067520, 24577067520, 24577067520, 24577068032,
                                                  24577067520, 24577067520, 24577067520, 24577068032]


def test_collection_names_eight_rank_capacity_and_keeps_config_hash(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_bytes(FIXTURE_CONFIG.read_bytes())
    directory = collect(tmp_path / "run", engine="mpk", runtime="cpu", model_dir=model, gpus=8,
                        not_run=True, excluded_engram_layers=[1, 14])
    run = read_run(directory)["run"]
    assert run["excluded_engram_layers"] == [1, 14]
    assert run["excluded_engram_table_bytes_per_rank"] == RELEASE_BYTES
    assert run["device"] == "cpu"
    assert (model / "config.json").read_bytes() == FIXTURE_CONFIG.read_bytes()
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["excluded_engram_table_bytes_per_rank"] == RELEASE_BYTES
