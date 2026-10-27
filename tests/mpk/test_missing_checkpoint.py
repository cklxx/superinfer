"""`python -m superinfer.server --engine mpk` names a missing checkpoint or shard in one stderr line and exits 1."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path


from tests.mpk._checkpoint import SHARDS, write_checkpoint, write_shard

_REPO = Path(__file__).resolve().parents[2]
SECOND = list(SHARDS)[1]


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
