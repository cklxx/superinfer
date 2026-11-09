# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the synthetic tool-use builder: shape, determinism, shipped-data parity."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

BUILDER = Path(__file__).parent / "build/build_tool_use.py"
_spec = importlib.util.spec_from_file_location("build_tool_use", BUILDER)
bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bt)
rs = bt.rs


def test_builder_produces_fifty_unique_valid_tasks():
    tasks = bt.build_tasks()
    assert len(tasks) == 50
    assert len({task["id"] for task in tasks}) == 50
    assert {task["environment"]["kind"] for task in tasks} == {
        "inventory",
        "calendar",
        "filetree",
        "tickets",
    }
    for task in tasks:
        assert task["license"] == "Apache-2.0"
        assert task["source"].startswith("synthetic")
        assert task["prompt"]
        assert 3 <= task["reference_calls"] <= 8
        assert task["max_turns"] >= task["reference_calls"] + 1
        initial = task["environment"]["state"]
        assert not rs.score_state_match(json.dumps(initial), task["expected_state"])
        names = {tool["function"]["name"] for tool in task["tools"]}
        expected = {
            tool["function"]["name"]
            for tool in rs.TOOL_SCHEMAS[task["environment"]["kind"]]
        }
        assert names == expected


def test_builder_is_deterministic():
    assert bt.serialise(bt.build_tasks()) == bt.serialise(bt.build_tasks())


def test_committed_dataset_and_manifest_match_the_builder():
    payload = bt.serialise(bt.build_tasks())
    assert bt.DEFAULT_OUTPUT.read_text() == payload
    manifest = json.loads(
        bt.DEFAULT_OUTPUT.with_name("tool-use.manifest.json").read_text()
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    assert manifest["dataset_sha256"] == digest
    assert manifest["tasks"] == 50
    assert manifest["license"] == "Apache-2.0"
    assert manifest["by_environment"] == {
        "calendar": 13,
        "filetree": 12,
        "inventory": 13,
        "tickets": 12,
    }
