# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only checks for deterministic task building and actual hidden-test validation.

The builder turns pinned upstream functions and assertions into suite rows. Its
contract is to retain only tasks whose canonical answer passes and wrong answer
fails. Small offline source fixtures exercise that contract through real pytest
subprocesses, without an endpoint, model, or the full vLLM test environment.
"""

from __future__ import annotations

import ast
import gzip
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "build_code", ROOT / "build/build_code.py"
)
bc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bc)


def _record(task_id=1, *, code="def increment(x):\n    return x + 1\n", test=None):
    return {
        "task_id": task_id,
        "code": code,
        "prompt": "Return the input integer plus one.",
        "test_list": ["assert increment(1) == 2"],
        "contract": 'assert isinstance(x, int), "invalid inputs"',
        "test": (
            "inputs = [[1], [-1]]\nresults = [2, 0]\n"
            "for inp, exp in zip(inputs, results):\n"
            + "\n".join(
                "    " + line
                for line in (test or "assert increment(*inp) == exp").splitlines()
            )
            + "\n"
        ),
    }


def test_builder_deterministically_keeps_only_discriminating_valid_tests(monkeypatch):
    records = [
        _record(16),
        _record(3, test="assert True\n"),
        _record(2, code="def increment(x):\n    return -100\n"),
        _record(1),
    ]
    source = gzip.compress("\n".join(map(json.dumps, records)).encode(), mtime=0)
    monkeypatch.setattr(bc, "SOURCE_SHA256", bc.sha256(source))
    monkeypatch.setattr(bc, "LICENSE_SHA256", bc.sha256(b"fixture license"))
    contracts = gzip.compress(
        "\n".join(
            json.dumps({"task_id": f"Mbpp/{r['task_id']}", "contract": r["contract"]})
            for r in records
        ).encode(),
        mtime=0,
    )
    monkeypatch.setattr(bc, "CONTRACT_SHA256", bc.sha256(contracts))
    tasks, report = bc.build(source, "fixture license", contract_bytes=contracts)
    again, again_report = bc.build(source, "fixture license", contract_bytes=contracts)
    assert tasks == again
    assert report == again_report
    assert [task["id"] for task in tasks] == ["mbppplus-1"]
    assert report["candidates"] == 4 and report["kept"] == 1
    assert [(row["id"], row["reason"]) for row in report["dropped"]] == [
        (2, "canonical-failed"),
        (3, "wrong-answer-not-rejected-by-tests"),
        (16, "unspecified-or-incorrect-oracle-behavior"),
    ]
    assert "def increment(x):" in tasks[0]["prompt"]
    assert "Return only the code" in tasks[0]["prompt"]
    assert tasks[0]["license_notice"] == "data/NOTICE-code-edit"
    assert "max_tokens" not in tasks[0]


def test_every_hidden_input_must_satisfy_the_visible_preconditions():
    record = _record()
    record["contract"] += '\nassert x >= 0, "invalid inputs"'
    task, canonical, _ = bc.make_task(record)
    assert "assert x >= 0" in task["prompt"]
    code, detail = bc.run_check(task, canonical)
    assert code == 1
    assert "_ContractViolation: invalid input" in detail


def test_functions_named_test_are_not_collected_as_pytest_tests():
    record = _record()
    record["code"] = record["code"].replace("increment", "test_increment")
    record["test_list"] = ["assert test_increment(1) == 2"]
    record["test"] = record["test"].replace("increment", "test_increment")
    task, canonical, wrong = bc.make_task(record)
    canonical_code, detail = bc.run_check(task, canonical)
    assert canonical_code == 0, detail
    assert "1 passed" in detail
    assert bc.run_check(task, wrong)[0] == 1


@pytest.mark.parametrize(
    "answer, error",
    [
        ("def wrong_name(*args):\n    return None\n", "ImportError"),
        ("", "ImportError"),
        ("def broken(:\n    pass\n", "SyntaxError"),
    ],
)
def test_missing_or_malformed_solution_is_a_test_failure_not_collection_error(
    answer, error
):
    task, _, _ = bc.make_task(_record())
    code, detail = bc.run_check(task, answer)
    assert code == 1, detail
    assert error in detail


def test_modified_upstream_bytes_are_rejected_before_any_execution():
    with pytest.raises(ValueError, match="SHA-256"):
        bc.build(b"not the pinned source", "license", contract_bytes=b"")


def test_validator_terminates_code_hanging_during_import():
    task, _, _ = bc.make_task(_record())
    code, detail = bc.run_check(task, "while True:\n    pass\n", timeout_s=2)
    assert code == 124
    assert detail == "timeout"


def test_validator_has_an_inner_deadline_for_test_execution():
    task, canonical, _ = bc.make_task(_record(test="while True:\n    pass\n"))
    task["files"]["conftest.py"] = bc.GUARDS.replace(
        "signal.ITIMER_REAL, 30", "signal.ITIMER_REAL, 0.1"
    )
    code, detail = bc.run_check(task, canonical)
    assert code == 1
    assert "TimeoutError" in detail


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("import socket\nsocket.socket()\n", "operations are disabled"),
        (
            (
                "from pathlib import Path\n"
                "Path('/tmp/benchsuite-escape').write_text('x')\n"
            ),
            "outside the task workspace",
        ),
    ],
)
def test_test_payload_denies_network_and_outside_writes(answer, expected):
    task, _, _ = bc.make_task(_record())
    code, detail = bc.run_check(task, answer)
    assert code != 0 and code != 124
    assert expected in detail


def test_validator_rejects_files_escaping_the_workspace():
    task, canonical, _ = bc.make_task(_record())
    task["files"]["../escaped.py"] = ""
    with pytest.raises(ValueError, match="escapes task workspace"):
        bc.run_check(task, canonical)


def test_committed_dataset_matches_manifest_and_runner_contract():
    dataset = ROOT / "data/code-edit.jsonl"
    manifest = json.loads(dataset.with_suffix(".manifest.json").read_text())
    license_bytes = (ROOT / "data/LICENSE-code-edit").read_bytes()
    assert bc.sha256(dataset.read_bytes()) == manifest["dataset_sha256"]
    assert bc.sha256(license_bytes) == manifest["license_sha256"]
    tasks = [json.loads(line) for line in dataset.read_text().splitlines()]
    suite = json.loads((ROOT / "suite.json").read_text())
    workload = next(row for row in suite["workloads"] if row["name"] == "code-edit")
    assert 40 <= len(tasks) <= 100
    assert len(tasks) == manifest["kept"]
    assert len(tasks) + len(manifest["dropped"]) == manifest["candidates"]
    assert len({task["id"] for task in tasks}) == len(tasks)
    shipped_ids = {int(task["id"].split("-")[-1]) for task in tasks}
    assert shipped_ids.isdisjoint(bc.SEMANTIC_EXCLUSIONS)
    assert {74, 92, 102, 109, 113, 119} <= {row["id"] for row in manifest["dropped"]}
    assert manifest["contract_checked_tasks"] == manifest["candidates"]
    for task in tasks:
        assert task["source_revision"] == bc.REVISION
        assert task["license"] == "Apache-2.0"
        assert task["license_file"] == "data/LICENSE-code-edit"
        assert task["license_notice"] == "data/NOTICE-code-edit"
        assert task["requires"] == bc.REQUIRES
        assert task["category"] == "coding"
        assert task["check"] == "pytest"
        assert task["reference"] == "test_solution.py"
        assert "max_tokens" not in task
        assert task.get("max_tokens", workload["max_tokens"]) >= workload["max_tokens"]
        test = ast.parse(task["files"][task["reference"]])
        assert len(test.body) == 1 and isinstance(test.body[0], ast.FunctionDef)
        assert isinstance(test.body[0].body[0], ast.ImportFrom)
        assert test.body[0].body[0].module == "solution"
        assert task["files"]["conftest.py"] == bc.GUARDS
        assert "canonical" not in task
