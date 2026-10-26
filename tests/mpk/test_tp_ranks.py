"""Task 10 of docs/reports/8card-design.md: `--mpk-ranks N` is the (N, N, N) cut, not N pipeline stages.

- `--mpk-ranks 8` binds the CPU adapter's CPUGroupRuntime (8 rank runtimes of `builders.tp_shard`'s cut, in-process)
  and no pipeline RankGroup, and the HTTP path returns exactly the single-runtime greedy ids;
- a device adapter refuses world 8 by name, before its availability is checked (its ranks are one process each);
- a world the plan does not divide fails start with the shard's reason; `--mpk-ranks` and `--mpk-pipeline-ranks`
  together are refused at parse time.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from superinfer.engine.mpk import _MPKUnavailable
from superinfer.mpk.adapters.cpu.runtime import CPUGroupRuntime
from superinfer.mpk.builders.bind import RUNTIME_ENV, bind_runtime
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders import weights
from superinfer.server.app import create_app
from superinfer.server.args import parse_args
from tests.mpk.test_serve_path import runtime

CUT = {"o_groups": 8}  # tiny: one head and one o_group per rank, 1 of 8 experts


@pytest.mark.portable
def test_mpk_ranks_8_serves_the_tp_cut_with_the_single_runtime_ids(tmp_path, monkeypatch):
    built, config, greedy = runtime(tmp_path, monkeypatch, "--mpk-ranks", "8", widths=CUT)
    assert built.engine._config.ranks == 8 and built.engine._config.pipeline_ranks == 1
    app = create_app(built.engine, built.tokenizer, built.spec)
    with TestClient(app) as client:
        group = built.engine._backend._runner
        assert type(group) is CPUGroupRuntime and group.world == 8 and len(group.ranks) == 8
        assert built.engine._backend.metrics()["world"] == 8
        eos = config["eos_token_id"]
        for prompt in ([7, 8], [20], [5]):  # [5] reaches eos first (test_serve_path.EOS_PROMPT)
            want = greedy.ids(prompt, 4)
            if eos in want:
                want = want[:want.index(eos) + 1]
            response = client.post("/generate", json={"input_ids": prompt, "sampling": {"max_new_tokens": 4}})
            assert response.status_code == 200, response.text
            assert response.json()["output_ids"] == want


def test_a_device_adapter_refuses_world_8_by_name(tmp_path, monkeypatch):  # not portable: names the mirage adapter
    monkeypatch.delenv(RUNTIME_ENV, raising=False)  # a forced adapter would override the name
    root = weights.write_synthetic(tmp_path / "v41", layers=2, tiny=True, widths=CUT)
    index = weights.open_checkpoint(root)
    plan = build_v41_graph(index.config, seq_len=8, max_new=8)
    with pytest.raises(RuntimeError, match=r"the mirage adapter cannot run the \(8, 8, 8\) cut in one process"):
        bind_runtime(plan, device="mirage", max_batch_size=1, max_model_len=16, world=8)


@pytest.mark.portable
def test_an_uneven_world_fails_start_with_the_shard_reason(tmp_path, monkeypatch):
    built, _, _ = runtime(tmp_path, monkeypatch, "--mpk-ranks", "8")  # o_groups 2
    with pytest.raises(_MPKUnavailable, match="o_groups=2 is not divisible by 8"):
        asyncio.run(built.engine.start())
    assert "o_groups=2 is not divisible by 8" in built.engine.health().detail


@pytest.mark.portable
def test_tp_ranks_and_pipeline_ranks_are_exclusive(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--engine", "mpk", "--model", "x", "--mpk-ranks", "2", "--mpk-pipeline-ranks", "2"])
    assert "--mpk-ranks and --mpk-pipeline-ranks are exclusive" in capsys.readouterr().err
