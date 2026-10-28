"""scripts/node-dspark.sh DSPARK_PROMPTS=agent: the newest accept-agent-* run's prompts and reference when there is one
(never the six's accept-<time> run), else the agent set tokenized here by PY, no reference; an unknown set refused.
The launch is a stand-in PY that prints its arguments; node_reference.py runs for real on test_think_prompts' stand-in
tokenizer."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tests.mpk.test_think_prompts import tokenizer

ROOT = Path(__file__).resolve().parents[2]


def node(tmp: Path) -> dict[str, str]:
    for r in range(4):
        (tmp / "rank-cache" / f"rank-{r}").mkdir(parents=True)
    tokenizer(tmp / "rel")
    (tmp / "ref" / "runs").mkdir(parents=True)
    py = tmp / "py"  # dspark_launch prints its arguments; anything else is the real interpreter
    py.write_text(f'#!/bin/bash\nif [[ $1 == -m ]]; then echo "LAUNCH $*"; echo "DSPARK-STEP: PASS tau=2"; exit 0; fi\n'
                  f'exec {sys.executable} "$@"\n')
    py.chmod(0o755)
    return {"MODEL_DIR": str(tmp), "REL": str(tmp / "rel"), "REF_HOME": str(tmp / "ref"), "PY": str(py),
            "NODE_RUNS": str(tmp / "runs"), "DSPARK_BASE": "0"}


def dspark(env: dict[str, str]) -> list[str]:
    done = subprocess.run(["bash", "scripts/node-dspark.sh"], cwd=ROOT, capture_output=True, text=True, timeout=120,
                          env={**os.environ, **env})
    return done.stdout.splitlines()


def accept_run(ref: Path, name: str, ids: list[int]) -> Path:
    run = ref / "runs" / name
    run.mkdir()
    (run / "prompts.json").write_text(json.dumps([{"name": "p", "ids": ids}]))
    (run / "accept.json").write_text("{}")
    return run


def test_the_agent_set_is_tokenized_here_without_a_reference(tmp_path):
    env = node(tmp_path)
    think = [0, 3, 8, 4, 5]  # BOS <｜User｜> a <｜Assistant｜><think>, the stand-in's ids
    accept_run(tmp_path / "ref", "accept-20261028T000000Z", think)  # the six's run: not the agent set's
    lines = dspark({**env, "DSPARK_PROMPTS": "agent"})
    said = next(line for line in lines if line.startswith("DSPARK-STEP prompts: "))
    assert said.startswith("DSPARK-STEP prompts: no agent accept run with <think> under ")
    launch = next(line for line in lines if line.startswith("LAUNCH "))
    prompts = Path(launch.split("--prompts ")[1].split()[0])
    assert "--reference" not in launch and prompts.parent.parent == tmp_path / "runs"
    names = [p["name"] for p in json.loads(prompts.read_text())]
    assert names and all(name.startswith("agent-") for name in names)
    assert lines[-1].startswith("DSPARK-STEP: PASS")


def test_the_newest_agent_accept_run_is_taken_with_its_reference(tmp_path):
    env = node(tmp_path)
    think = [0, 3, 8, 4, 5]
    accept_run(tmp_path / "ref", "accept-agent-20261028T000000Z", think)
    newest = accept_run(tmp_path / "ref", "accept-agent-20261028T010000Z", think)
    accept_run(tmp_path / "ref", "accept-20261029T000000Z", think)
    lines = dspark({**env, "DSPARK_PROMPTS": "agent"})
    assert f"DSPARK-STEP prompts: {newest}" in lines
    assert f"--prompts {newest}/prompts.json --reference {newest}/accept.json" in \
        next(line for line in lines if line.startswith("LAUNCH "))
    lines = dspark(env)  # the default set: the six's run, not the newer-sorting agent one
    assert "DSPARK-STEP prompts: " + str(tmp_path / "ref/runs/accept-20261029T000000Z") in lines


def test_an_unknown_set_is_refused(tmp_path):
    assert dspark({**node(tmp_path), "DSPARK_PROMPTS": "agents"})[-1] == \
        "DSPARK-STEP: FAIL DSPARK_PROMPTS=agents: accept, agent or all"
