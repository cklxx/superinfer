"""MPK startup and CLI name missing checkpoints/builders without falling back."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pytest

from superinfer.server.args import parse_args
from superinfer.server.launch import build_runtime
from tests.mpk._checkpoint import SHARDS, write_checkpoint

_REPO = Path(__file__).resolve().parents[2]
BUILDER_MODULE = "superinfer.mpk.builders.deepseek_v4_1"
SECOND = list(SHARDS)[1]


def build(model):
    return build_runtime(parse_args(["--engine", "mpk", "--model", str(model), "--max-model-len", "64"]))


def test_startup_names_missing_checkpoint_and_builder(tmp_path, monkeypatch):
    shard = write_checkpoint(tmp_path / "shard", skip=(SECOND,))
    directory = tmp_path / "DeepSeek-V4.1-Flash"
    bare = write_checkpoint(tmp_path / "bare")
    for path in bare.glob("*.safetensors*"):
        path.unlink()
    for case, model, expected in (
        ("missing shard", shard, (f"checkpoint shard missing: {shard / SECOND}", "1 of 2 shards")),
        ("missing directory", directory, (f"checkpoint missing: {directory / 'config.json'}",)),
        ("missing index and shards", bare, (f"checkpoint missing: {bare / 'model.safetensors.index.json'}",)),
    ):
        try:
            with pytest.raises(RuntimeError) as failure:
                build(model)
            message = str(failure.value)
            assert "\n" not in message
            assert all(part in message for part in expected), message
        except BaseException as exc:
            exc.add_note(f"startup case: {case}")
            raise

    # No tokenizer files are supplied: preflight must fail before attempting to load one.
    model = write_checkpoint(tmp_path / "builder")
    without_runtime = types.ModuleType(BUILDER_MODULE)
    without_runtime.build_v41_graph = lambda cfg, **kw: None
    for case, module, expected in (
        ("absent builder", None, ("V41BUILD builder absent", "refusing to fall back")),
        ("unbound GraphPlan", without_runtime, ("no bind_runtime()", "no runtime executes its GraphPlan", "CR-V41SERVE-1")),
    ):
        try:
            with monkeypatch.context() as patch:
                patch.setitem(sys.modules, BUILDER_MODULE, module)
                with pytest.raises(RuntimeError) as failure:
                    build(model)
            message = str(failure.value)
            assert "\n" not in message
            assert all(part in message for part in expected), message
        except BaseException as exc:
            exc.add_note(f"startup case: {case}")
            raise


def test_cli_exits_nonzero_with_one_line(tmp_path):
    for case in ("shard", "directory"):
        if case == "shard":
            model = write_checkpoint(tmp_path / case, skip=(SECOND,))
            expected = f"superinfer: checkpoint shard missing: {model / SECOND}"
        else:
            model = tmp_path / "DeepSeek-V4.1-Flash"
            expected = f"superinfer: checkpoint missing: {model / 'config.json'}"
        result = subprocess.run(
            [sys.executable, "-m", "superinfer.server", "--engine", "mpk", "--model", str(model), "--port", "0"],
            cwd=_REPO, capture_output=True, text=True, timeout=120,
        )
        assert result.returncode == 1, f"{case}: {result.stderr}"
        lines = result.stderr.strip().splitlines()
        assert len(lines) == 1 and lines[0].startswith(expected), f"{case}: {result.stderr}"
        assert "Traceback" not in result.stderr, case
