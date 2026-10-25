"""MPK startup and CLI name missing checkpoints/builders without falling back."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from superinfer.server.args import parse_args
from superinfer.server.launch import build_runtime
from tests.mpk._checkpoint import SHARDS, write_checkpoint, write_shard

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
    for case, module, expected in (
        ("absent builder", None, ("V41BUILD builder absent", "refusing to fall back")),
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


FP8_TENSOR = "layers.0.attn.wq_a.weight"


def fp8_checkpoint(root: Path) -> Path:
    """The I-2 synthetic checkpoint with FP8_TENSOR stored as F8_E4M3 (one byte per element), as V4.1 ships it."""
    subprocess.run([sys.executable, "-m", "superinfer.mpk.builders.weights", "--synthetic", str(root)],
                   cwd=_REPO, check=True, capture_output=True, timeout=120)
    shard = root / json.loads((root / "model.safetensors.index.json").read_text())["weight_map"][FP8_TENSOR]
    raw = shard.read_bytes()
    (size,) = struct.unpack("<Q", raw[:8])
    header, body = json.loads(raw[8:8 + size]), raw[8 + size:]
    header.pop("__metadata__", None)
    tensors = {}
    for name, info in header.items():
        start, end = info["data_offsets"]
        dtype, payload = info["dtype"], body[start:end]
        if name == FP8_TENSOR:
            dtype, payload = "F8_E4M3", payload[: len(payload) // 2]
        tensors[name] = (dtype, tuple(info["shape"]), payload)
    write_shard(shard, tensors)
    return root


def test_cli_exits_nonzero_with_one_line(tmp_path):
    for case in ("shard", "directory", "fp8"):
        if case == "shard":
            model = write_checkpoint(tmp_path / case, skip=(SECOND,))
            expected = f"superinfer: checkpoint shard missing: {model / SECOND}"
        elif case == "fp8":  # a weights.CheckpointError at start is a refusal line too, not a Traceback
            model = fp8_checkpoint(tmp_path / case)
            # packed loading keeps F8_E4M3 packed, so a code tensor without its .scale sibling is refused by name
            expected = "superinfer: MPK V4.1: op q_a_kv_proj#"
            assert_also = f"checkpoint tensor {FP8_TENSOR} is F8_E4M3 with no layers.0.attn.wq_a.scale sibling"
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
        assert case != "fp8" or assert_also in lines[0], result.stderr
        assert "Traceback" not in result.stderr, case
