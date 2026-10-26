"""The CPU adapter, black box: a 4-layer synthetic V4.1 checkpoint through bind_runtime and through MPKEngine."""

from __future__ import annotations

import asyncio
import json
import subprocess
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
    """Every tracked or untracked .py under superinfer/ and tests/; gitignored build artefacts (the Mirage runtime's
    deps/, whose cutlass tests are not ours) are not the repo's code."""
    needle = "".join(map(chr, (102, 97, 107, 101)))  # spelled by code point so this file passes its own check
    listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "superinfer",
                             "tests"], cwd=REPO, capture_output=True, check=True).stdout.decode().split("\0")
    paths = [REPO / name for name in listed if name.endswith(".py") and (REPO / name).is_file()]
    assert len(paths) > 100, len(paths)
    hits = [f"{path.relative_to(REPO)}:{n}" for path in paths
            for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1) if needle in line.lower()]
    assert hits == [], hits


def _base_freq(theta, dim):
    import numpy as np

    return theta ** (-np.arange(0, dim, 2, dtype=np.float64) / dim)


def _yarn_freq(theta, dim, scaling):
    import math

    import numpy as np

    def correction(rotations):
        return dim * math.log(scaling["original_max_position_embeddings"] / (rotations * 2 * math.pi)) / (
            2 * math.log(theta))

    low = max(math.floor(correction(scaling["beta_fast"])), 0)
    high = min(math.ceil(correction(scaling["beta_slow"])), dim - 1)
    ramp = np.clip((np.arange(dim // 2) - low) / (high - low), 0, 1)
    base = _base_freq(theta, dim)
    return base / scaling["factor"] * ramp + base * (1 - ramp)


@pytest.mark.portable
def test_window_and_compressed_layers_rotate_at_deepinfers_two_different_frequencies():
    """DeepInfer: a window-only layer is base RoPE at rope_theta, a compressed layer YaRN at compress_rope_theta.
    The CPU runtime's per-layer frequencies are those (tests/mpk/test_wire.py checks the device tables share them)."""
    import numpy as np

    from superinfer.mpk.adapters.cpu.runtime import layer_inv_freq

    full = json.loads(weights.FIXTURE_CONFIG.read_text())
    t = full["text_config"]
    plan = build_v41_graph(full, seq_len=MAX_LEN - 1, max_new=1, device="cuda")
    window = next(layer for layer, ratio in enumerate(t["compress_ratios"]) if not ratio)
    compressed = next(op.layer for op in plan.ops if op.name == "kv_compress")
    dim = t["qk_rope_head_dim"]
    w, c = layer_inv_freq(plan, window).numpy(), layer_inv_freq(plan, compressed).numpy()
    np.testing.assert_allclose(w, _base_freq(t["rope_theta"], dim), rtol=1e-12)
    np.testing.assert_allclose(c, _yarn_freq(t["compress_rope_theta"], dim, t["rope_scaling"]), rtol=1e-12)
    # the two classes really differ: past pair 0 every compressed pair is slower (a 16x larger theta, then YaRN)
    assert w[0] == c[0] == 1 and (c[1:] < w[1:]).all() and w[-1] / c[-1] > 100
    # a window layer is not YaRN: YaRN at rope_theta would slow its low-frequency pairs
    assert not np.allclose(w, _yarn_freq(t["rope_theta"], dim, t["rope_scaling"]))


@pytest.mark.portable
def test_a_bound_runtime_rotates_its_window_layers_at_plain_rope_theta(model):
    import numpy as np

    config = json.loads((model / "config.json").read_text())
    t = config["text_config"]
    assert t["rope_scaling"]["rope_type"] == "yarn"  # the tiny config has YaRN scaling: window layers ignore it
    plan = build_v41_graph(config, seq_len=MAX_LEN - 1, max_new=1, device="cuda")
    pmap = weights.map_parameters(weights.open_checkpoint(model), plan)
    runtime = bind_runtime(plan, device="cpu", max_batch_size=1, max_model_len=MAX_LEN, weights=pmap, config=config)
    assert sorted(runtime._inv_freqs) == [0, 1, 2, 3]
    for freq in runtime._inv_freqs.values():
        np.testing.assert_allclose(freq.numpy(), _base_freq(t["rope_theta"], t["qk_rope_head_dim"]), rtol=1e-12)


@pytest.mark.portable
def test_a_layer_without_its_rope_theta_is_refused_by_name(model):
    from dataclasses import replace

    config = json.loads((model / "config.json").read_text())
    plan = build_v41_graph(config, seq_len=MAX_LEN - 1, max_new=1, device="cuda")
    plan = replace(plan, derived={k: v for k, v in plan.derived.items() if k != "rope_theta"})
    store = next(op for op in plan.ops if op.name == "swa_kv_store")
    with pytest.raises(RuntimeError, match=rf"^CPU runtime: op swa_kv_store#{store.index} \(layer 0\) cannot execute: "
                                           r"glue op swa_kv_store: the plan carries no rope_theta for layer 0's RoPE"):
        bind_runtime(plan, device="cpu", max_batch_size=1, max_model_len=MAX_LEN,
                     weights=weights.map_parameters(weights.open_checkpoint(model), plan), config=config)
