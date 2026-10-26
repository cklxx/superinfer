"""--mpk-pipeline-ranks N (CPU only): the V4.1 plan cut into N pipeline shards, one spawned process per rank.

Against the tiny 4-layer synthetic checkpoint, with 2 and 8 ranks:
- the shards, concatenated, are the single-rank plan op for op (equal PlanOps, indices unchanged);
- rank 0's logits rows are bit-identical to one CPU runtime holding the whole plan, prefill and decode;
- the HTTP path returns exactly the single-rank greedy ids;
- a rank killed with SIGKILL, mid-serving or before the rendezvous, raises RankFailure naming that rank.
Every rank is a real process running the real CPU adapter on its shard; nothing stands in for one.
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import signal
import threading
import time
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from superinfer.engine._mpk_ranks import RankFailure, RankGroup
from superinfer.engine._mpk_v41 import map_checkpoint, require_builder
from superinfer.engine._safetensors import load_checkpoint
from superinfer.engine.mpk import MPKEngineConfig
from superinfer.engine.types import EngineRequest, HealthStatus, SamplingSpec
from superinfer.mpk import port
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.bind import RUNTIME_ENV, bind_runtime
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.shard import RESULT, ShardError, check_concatenation, shard_plan
from superinfer.server.app import create_app
from tests.mpk.test_serve_path import runtime

MAX_LEN = 64
FULL_CONFIG = Path(__file__).resolve().parents[1] / "server/models/checkpoints/deepseek_v4_1/config.json"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    model = weights.write_synthetic(tmp_path_factory.mktemp("ranks") / "DeepSeek-V4.1-Flash", layers=4, tiny=True)
    config = MPKEngineConfig(model_path=str(model), served_model_name="v41", model_family="deepseek_v4_1",
                             max_model_len=MAX_LEN, rank_start_timeout_s=120.0)
    plan, pmap = map_checkpoint(config, require_builder())
    return config, plan, pmap


@pytest.fixture(scope="module")
def single(tiny):
    """The whole plan on one CPU runtime: what every rank count must reproduce."""
    config, plan, pmap = tiny
    os.environ[RUNTIME_ENV] = "cpu"
    rt = bind_runtime(plan, device="cpu", max_batch_size=1, max_model_len=MAX_LEN, weights=pmap,
                      config=json.loads((Path(config.model_path) / "config.json").read_text()))
    load_checkpoint(config.model_path, rt.load_weight)
    return rt


@pytest.fixture(autouse=True)
def cpu_runtime(monkeypatch):
    monkeypatch.setenv(RUNTIME_ENV, "cpu")


def _rows(runner, prompt, steps):
    """Logits rows of a prefill then `steps` greedy decodes on slot 0, then the slot freed."""
    rows = [runner.prefill(0, list(prompt))]
    for i in range(steps):
        rows.append(runner.decode([0], [int(rows[-1].argmax())], [len(prompt) + i])[0])
    runner.free(0)
    return rows


@pytest.mark.portable
@pytest.mark.parametrize("ranks", [1, 2, 8])
def test_shards_are_the_single_rank_plan_op_for_op(tiny, ranks):
    _, plan, _ = tiny
    shards = shard_plan(plan, ranks)
    assert len(shards) == ranks
    ops = [op for shard in shards for op in shard.plan.ops]
    assert len(ops) == len(plan.ops) == 89
    assert all(mine == theirs for mine, theirs in zip(ops, plan.ops, strict=True))
    assert [op.index for op in ops] == list(range(len(plan.ops)))
    assert sum(shard.param_bytes for shard in shards) == plan.param_bytes
    assert shards[0].receives == ("tokens",) and shards[-1].sends == RESULT
    for before, after in zip(shards, shards[1:]):  # only the residual stream crosses a cut of the tiny plan
        assert before.stop == after.start and before.sends == after.receives == ("x",)
    for shard in shards:  # a layer's attention sublayer, and so its KV cache, stays on one rank
        kv = {op.layer for op in shard.plan.ops if op.name in ("swa_kv_store", "kv_gather", "attend_split")}
        assert all(any(o.layer == layer and o.name == "attn_norm" for o in shard.plan.ops) for layer in kv)


@pytest.mark.portable
def test_shard_refusals(tiny):
    _, plan, _ = tiny
    with pytest.raises(ShardError, match="ranks=11: the plan has 10 sublayer segments"):
        shard_plan(plan, 11)
    shards = shard_plan(plan, 2)
    with pytest.raises(ShardError, match="shard op 0 is"):
        check_concatenation(plan, shards[::-1])


@pytest.mark.parametrize("runs_shards", [False, True])
@pytest.mark.parametrize("forced", [False, True])
def test_device_adapter_refuses_pipeline_even_with_shard_support(tiny, monkeypatch, runs_shards, forced):
    """CPU-only policy also holds when the environment overrides the pipeline worker's device='cpu'."""
    _, plan, pmap = tiny
    monkeypatch.delenv(RUNTIME_ENV)
    if forced:
        monkeypatch.setenv(RUNTIME_ENV, "mirage")
    binder = port.adapters()["mirage"]
    monkeypatch.setattr(binder, "runs_shards", runs_shards, raising=False)
    monkeypatch.setattr(binder, "unavailable", lambda **_: pytest.fail("checked device availability for a CPU pipeline"))
    shard = shard_plan(plan, 8)[3]
    with pytest.raises(RuntimeError) as refused:
        bind_runtime(shard.plan, device="cpu" if forced else "mirage", max_batch_size=1,
                     max_model_len=MAX_LEN, weights=pmap, shard=shard)
    message = str(refused.value)
    assert type(refused.value) is RuntimeError and "\n" not in message, message
    assert "--mpk-pipeline-ranks is a CPU-only pipeline tool" in message, message
    assert "device path (mirage, rank 3 of 8)" in message, message


@pytest.mark.portable
def test_full_v41_plan_cuts_into_eight(tiny):
    """The 1103 GB V4.1 plan (weights widened to BF16) in 8 shards: op for op the plan, every rank within 1% of an
    eighth."""
    plan = build_v41_graph(json.loads(FULL_CONFIG.read_text()), seq_len=4095, max_new=1, device="cuda",
                           weights="bf16")
    shards = shard_plan(plan, 8)
    assert [op for shard in shards for op in shard.plan.ops] == plan.ops
    eighth = plan.param_bytes / 8
    assert all(abs(shard.param_bytes - eighth) < 0.01 * eighth for shard in shards)
    assert [shard.layers for shard in shards] == [tuple(range(5 * r, 5 * r + 5)) for r in range(8)]


@pytest.mark.portable
@pytest.mark.parametrize("ranks", [2, 8])
def test_rank_zero_logits_equal_single_rank(tiny, single, ranks):
    config, plan, _ = tiny
    group = RankGroup(config, plan, shard_plan(plan, ranks))
    try:
        assert [info["rank"] for info in group.ready] == list(range(ranks))
        assert len({info["pid"] for info in group.ready} | {os.getpid()}) == ranks + 1  # one process per rank
        for prompt in ((7, 8, 9), (1,)):
            got, want = _rows(group, prompt, 3), _rows(single, prompt, 3)
            assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
        metrics = group.metrics()
        assert metrics["ranks"] == ranks and metrics["plan_ops"] == len(plan.ops)
    finally:
        group.close()
    assert [proc.exitcode for proc in group._procs] == [0] * ranks


@pytest.mark.portable
@pytest.mark.parametrize(("ranks", "victim"), [(2, 1), (8, 0), (8, 5), (8, 7)])
def test_rank_kill_raises(tiny, ranks, victim):
    config, plan, _ = tiny
    group = RankGroup(config, plan, shard_plan(plan, ranks))
    group.prefill(0, [1, 2])
    os.kill(group.pids()[victim], signal.SIGKILL)
    with pytest.raises(RankFailure, match=rf"^MPK rank {victim} of {ranks} \(pid \d+\) died during decode "
                                          r"\(killed by SIGKILL\)"):
        group.decode([0], [3], [2])
    assert not any(proc.is_alive() for proc in group._procs)
    with pytest.raises(RankFailure, match=f"rank {victim} of {ranks}"):  # the group stays dead
        group.prefill(0, [4])
    group.free(0)
    group.close()


@pytest.mark.portable
def test_rank_kill_before_rendezvous_raises(tiny):
    config, plan, _ = tiny
    victim, outcome = 3, {}

    def start():
        try:
            outcome["group"] = RankGroup(config, plan, shard_plan(plan, 8))
        except RankFailure as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=start)
    thread.start()
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        procs = [p for p in multiprocessing.active_children() if p.name == f"mpk-rank-{victim}"]
        if procs and procs[0].pid:
            os.kill(procs[0].pid, signal.SIGKILL)
            break
        time.sleep(0.005)
    thread.join(120)
    assert "group" not in outcome, "the group started with a killed rank"
    assert str(outcome["error"]).startswith(f"MPK rank {victim} of 8 ")
    assert "died during the rendezvous (killed by SIGKILL)" in str(outcome["error"])


@pytest.mark.portable
@pytest.mark.parametrize("ranks", [2, 8])
def test_http_path_returns_rank_zero_tokens(tmp_path, monkeypatch, ranks):
    built, config, greedy = runtime(tmp_path, monkeypatch, "--mpk-pipeline-ranks", str(ranks))
    assert built.engine._config.pipeline_ranks == ranks and built.engine._config.ranks == 1
    app = create_app(built.engine, built.tokenizer, built.spec)
    with TestClient(app) as client:
        group = built.engine._backend._runner
        assert isinstance(group, RankGroup) and group.ranks == ranks
        eos = config["eos_token_id"]
        for prompt in ([7, 8], [20], [5]):  # [5] reaches eos first (test_serve_path.EOS_PROMPT)
            want = greedy.ids(prompt, 4)
            if eos in want:
                want = want[:want.index(eos) + 1]
            response = client.post("/generate", json={"input_ids": prompt, "sampling": {"max_new_tokens": 4}})
            assert response.status_code == 200, response.text
            assert response.json()["output_ids"] == want
            assert response.json()["finish_reason"] == ("stop" if want[-1] == eos else "length")
        os.kill(group.pids()[ranks - 1], signal.SIGKILL)
        response = client.post("/generate", json={"input_ids": [7, 8], "sampling": {"max_new_tokens": 2}})
        assert response.status_code == 500
        health = built.engine.health()
        assert health.status == HealthStatus.FAILED
        assert f"MPK rank {ranks - 1} of {ranks}" in health.detail and "SIGKILL" in health.detail


@pytest.mark.portable
def test_engine_batch_of_two_on_two_ranks(tmp_path, monkeypatch):
    built, _, greedy = runtime(tmp_path, monkeypatch, "--mpk-pipeline-ranks", "2", "--mpk-max-batch-size", "2")

    async def scenario():
        engine = built.engine
        await engine.start()
        try:
            async def collect(rid, ids):
                deltas = [d async for d in engine.generate(EngineRequest(rid, ids, SamplingSpec(3, ignore_eos=True)))]
                return [t for d in deltas for t in d.token_ids]

            a, b = await asyncio.gather(collect("a", (1,)), collect("b", (50, 60)))
            assert a == greedy.ids((1,), 3) and b == greedy.ids((50, 60), 3)
        finally:
            await engine.shutdown()

    asyncio.run(scenario())
