"""The CPU adapter, black box: a 4-layer synthetic V4.1 checkpoint through bind_runtime and through MPKEngine."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from superinfer.engine._safetensors import load_checkpoint
from superinfer.engine.mpk import MPKEngine, MPKEngineConfig, _MPKUnavailable
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.bind import bind_runtime
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

MAX_LEN = 64
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return weights.write_synthetic(tmp_path_factory.mktemp("v41") / "DeepSeek-V4.1-Flash", layers=4, tiny=True)


def greedy(model, prompt, n):
    """`n` greedy ids for `prompt` from a fresh CPU runtime over the checkpoint, and its metrics."""
    config = json.loads((model / "config.json").read_text())
    plan = build_v41_graph(config, seq_len=MAX_LEN - 1, max_new=1, device="cuda")
    pmap = weights.map_parameters(weights.open_checkpoint(model), plan)
    runtime = bind_runtime(plan, device="cpu", max_batch_size=1, max_model_len=MAX_LEN, weights=pmap, config=config)
    load_checkpoint(model, runtime.load_weight)
    ids = [int(runtime.prefill(0, prompt).argmax())]
    while len(ids) < n:
        ids.append(int(runtime.decode([0], [ids[-1]], [len(prompt) + len(ids) - 1])[0].argmax()))
    return ids, runtime.metrics()


@pytest.mark.portable
def test_cpu_ids_follow_the_prompt_and_repeat_across_runs(model):
    long_prompt = list(range(3, 40))  # longer than the 16-row sliding window, so the window really slides
    first, metrics = greedy(model, [5, 6, 7], 6)
    assert greedy(model, [5, 6, 7], 6)[0] == first
    assert len({tuple(first), tuple(greedy(model, [9], 6)[0]), tuple(greedy(model, long_prompt, 6)[0])}) == 3
    # the same last token after different context: only attention over the KV pages can tell these apart
    assert len({tuple(greedy(model, prompt, 6)[0]) for prompt in ([9], [7, 8, 9], [1000, 2000, 9])}) == 3
    assert len(set(first)) > 1, first
    assert (metrics["runtime"], metrics["device"], metrics["steps"]) == ("cpu", "cpu", 6)


@pytest.mark.portable
def test_a_plan_op_without_cpu_maths_is_refused_by_name():
    # release widths, 3 layers: layers 0-1 are window-only and run; layer 2 is a compressed layer whose compressor
    # and indexer glue (kv_compress, index_k_store, index_q_prep, index_logits, index_topk) and top-k gather have no
    # CPU maths
    plan = build_v41_graph(weights.synthetic_config(3, 8), seq_len=MAX_LEN - 1, max_new=1, device="cuda")
    with pytest.raises(RuntimeError) as refused:
        bind_runtime(plan, device="cpu", max_batch_size=1, max_model_len=MAX_LEN)
    message = str(refused.value)
    assert "\n" not in message and "op kv_compress#" in message and "(layer 2)" in message, message
    assert "(6 of " in message, message


@pytest.mark.portable
def test_engine_refuses_in_one_line_when_no_runtime_can_run(model, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` raises: neither adapter can run
    engine = MPKEngine(MPKEngineConfig(str(model), "v41", "deepseek_v4_1", MAX_LEN))
    with pytest.raises(_MPKUnavailable) as refused:
        asyncio.run(engine.start())
    message = str(refused.value)
    assert "\n" not in message and "torch is not installed" in message, message


def test_no_python_file_mentions_the_deleted_runtime():
    needle = "".join(map(chr, (102, 97, 107, 101)))  # spelled by code point so this file passes its own check
    hits = [f"{path.relative_to(REPO)}:{n}" for root in ("superinfer", "tests") for path in (REPO / root).rglob("*.py")
            for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1) if needle in line.lower()]
    assert hits == [], hits
