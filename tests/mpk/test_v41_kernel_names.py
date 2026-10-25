"""The public V4.1 plans resolve task resources in the owned runtime package."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

from superinfer.mpk.builders import deepseek_v4_1 as b41

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json"


def test_every_emitted_op_resolves_an_owned_runtime_resource() -> None:
    raw = json.loads(CONFIG.read_text())
    runtime = files("superinfer.mpk.adapters.mirage.runtime")
    for mtp in (False, True):
        plan = b41.build_v41_graph(raw, seq_len=2048, max_new=256, include_mtp=mtp)
        assert plan.tasks, "the plan must resolve device tasks"
        assert plan.missing, "the plan must report incomplete SM90 coverage"
        for op in plan.ops:
            if op.task is None:
                assert op.kernel is None and op.blockers
                continue
            assert op.kernel == op.task.register_name
            assert runtime.joinpath("tasks", op.task.header).is_file(), op.task
        assert set(plan.kernels) == {task.register_name for task in plan.tasks}
