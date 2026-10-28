"""Public node-probe preflight rejects invalid staged tables without CUDA or allocating the payload."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path


def test_staged_probe_preflight(tmp_path: Path) -> None:
    rows = 384006168
    path = tmp_path / "engram-tables.safetensors"
    for case in ("valid", "dtype", "shape", "overlap", "truncated", "missing"):
        header = {
            "layers.1.engram.embed.weight": {"dtype": "F8_E4M3", "shape": [rows, 256], "data_offsets": [0, rows * 256]},
            "layers.1.engram.embed.scale": {"dtype": "F8_E8M0", "shape": [rows, 8], "data_offsets": [rows * 256, rows * 264]},
        }
        if case == "dtype":
            header["layers.1.engram.embed.weight"]["dtype"] = "BF16"
        if case == "shape":
            header["layers.1.engram.embed.scale"]["shape"] = [rows, 4]
        if case == "overlap":
            header["layers.1.engram.embed.scale"]["data_offsets"] = [0, rows * 8]
        if case == "missing":
            del header["layers.1.engram.embed.scale"]
        raw = json.dumps(header).encode()
        with path.open("wb") as f:
            f.write(struct.pack("<Q", len(raw)) + raw)
            f.truncate(8 + len(raw) + rows * 264 - (case == "truncated"))
        done = subprocess.run(
            [sys.executable, "-m", "superinfer.mpk.adapters.mirage.engram_node_probe", "--staged", str(tmp_path), "--inspect-only"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        output = done.stdout + done.stderr
        if case == "valid":
            assert done.returncode == 0 and "ENGRAM-NODE-INSPECT: PASS" in output, output
            assert "samples=[0, 268435455, 268435457, 384006167]" in output, output
            assert "NO GPU check" in output and "ENGRAM-NODE-PROBE: PASS" not in output, output
        else:
            assert done.returncode != 0 and "ENGRAM-NODE-PROBE: FAIL" in output, (case, output)
