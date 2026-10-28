"""Public host-table mapping with real CPU tensors/files and a CUDA API boundary double; no GPU."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_host_registration_covers_each_table_page_once(tmp_path: Path) -> None:
    done = subprocess.run([sys.executable, "-c", CHECK, str(tmp_path)], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "ENGRAM-REGISTER: PASS 12 cases" in done.stdout


CHECK = r"""
import json
import mmap
import struct
import sys
import types
from pathlib import Path
from superinfer.mpk.adapters.mirage.engram_host import map_host_tables

page = mmap.PAGESIZE
root = Path(sys.argv[1])
cuda = types.ModuleType("cuda")
bindings = types.ModuleType("cuda.bindings")
runtime = types.ModuleType("cuda.bindings.runtime")
cuda.bindings = bindings
bindings.runtime = runtime
sys.modules.update({"cuda": cuda, "cuda.bindings": bindings, "cuda.bindings.runtime": runtime})
runtime.cudaError_t = types.SimpleNamespace(cudaSuccess=0)
runtime.cudaDeviceAttr = types.SimpleNamespace(cudaDevAttrHostRegisterReadOnlySupported=1,
                                              cudaDevAttrCanUseHostPointerForRegisteredMem=2,
                                              cudaDevAttrPageableMemoryAccessUsesHostPageTables=3)
runtime.cudaHostRegisterMapped = 1
runtime.cudaHostRegisterPortable = 2
runtime.cudaHostRegisterReadOnly = 4

cases = [
    ("packed", True, False, False, False, None),
    ("reversed", True, False, True, False, None),
    ("gapped", True, False, False, True, None),
    ("readonly", False, False, False, False, None),
    ("bf16", True, True, False, False, None),
    ("no-pointer", True, False, False, False, "pointer"),
    ("cuda-failure", True, False, False, False, "register"),
    ("no-register", True, False, False, False, "disabled"),
    ("different-alias", True, False, False, True, "different"),
    ("alias-error", True, False, False, False, "alias"),
    ("attribute-error", True, False, False, False, "attribute"),
    ("current-device-error", True, False, False, False, "device"),
]
for label, staged, bf16, reverse, gap, failure in cases:
    directory = root / label
    directory.mkdir()
    # Two layers share the same staged file, including their boundary page. Scales span >1 page:
    # a mutant that just skips overlapping scales must fail the complete-coverage assertion.
    rows, dim = 5003, 32
    config = {"engram_layer_ids": [1, 14], "engram_num_embeddings": [rows, rows], "engram_head_dim": dim}
    (directory / "config.json").write_text(json.dumps(config))
    header, payload = {}, bytearray()
    for layer in [14, 1]:  # config order differs from file order
        entries = [("weight", "BF16" if bf16 else "F8_E4M3", [rows, dim], rows * dim * (2 if bf16 else 1))]
        if not bf16:
            entries.append(("scale", "F8_E8M0", [rows, 1], rows))
        for suffix, dtype, shape, size in entries[::-1] if reverse else entries:
            if gap:
                payload.extend(bytes(3 * page))
            start = len(payload)
            payload.extend(bytes(size))
            header[f"layers.{layer}.engram.embed.{suffix}"] = {
                "dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    filename = "engram-tables.safetensors" if staged else "original.safetensors"
    (directory / filename).write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    calls, covered = [], set()

    def attribute(attr, device):
        assert device == 2, "queried device zero instead of the active rank's device"
        if failure == "attribute":
            return 999, 0
        if attr == 1:
            return 0, int(not staged)
        if attr == 3:
            return 0, 0
        assert attr == 2
        return 0, int(failure != "pointer")

    delta = 2**36 if failure in ("pointer", "different") else 0
    def alias(address, flags):
        assert flags == 0 and any(address == lo for lo, size in calls)
        return (999, 0) if failure == "alias" else (0, address + delta)

    def register(address, size, flags):
        assert address % page == 0 and size > 0 and size % page == 0
        assert flags == (3 if staged else 7)
        pages = set(range(address // page, (address + size) // page))
        assert not covered.intersection(pages), "duplicate page registration (CUDA error 712)"
        covered.update(pages)
        calls.append((address, size))
        return (999 if failure == "register" else 0,)

    runtime.cudaGetDevice = lambda: (999, 0) if failure == "device" else (0, 2)
    runtime.cudaDeviceGetAttribute = attribute
    runtime.cudaHostRegister = register
    runtime.cudaHostGetDevicePointer = alias
    logs = []
    try:
        tables = map_host_tables(directory, register=failure != "disabled", log=logs.append, world=4)
    except RuntimeError as exc:
        assert failure in ("register", "alias", "attribute", "device"), str(exc)
        assert "failed: 999" in str(exc)
        assert len(calls) == (0 if failure in ("attribute", "device") else 1)
        continue
    assert failure not in ("register", "alias", "attribute", "device"), "CUDA failure was swallowed"
    assert set(tables) == {1, 14}
    expected = set()
    for table in tables.values():
        assert table.registered == (failure != "disabled")
        for name in ("codes", "scales"):
            tensor = getattr(table, name)
            attached = getattr(table, f"device_{name}")
            if tensor is not None:
                if failure != "disabled":
                    assert attached.data_ptr() == tensor.data_ptr() + delta
                    assert attached.shape == tensor.shape and attached.stride() == tensor.stride()
                    assert attached.dtype == tensor.dtype and not attached.is_meta
                else:
                    assert attached is None
                first = tensor.data_ptr() // page
                last = (tensor.data_ptr() + tensor.numel() * tensor.element_size() - 1) // page
                expected.update(range(first, last + 1))
    if failure == "disabled":
        assert not calls
    else:
        assert covered == expected, "missing table pages or pinned holes"
        components = sum(p - 1 not in expected for p in expected)
        assert len(calls) == components, "adjacent ranges were not coalesced"
        assert any("device 2:" in line and "PageableMemoryAccessUsesHostPageTables=0" in line for line in logs)
        assert sum("ENGRAM-REGISTER range:" in line for line in logs) == components
        assert f"ENGRAM-REGISTER total: {len(expected)*page} bytes in {components} ranges" in logs
print(f"ENGRAM-REGISTER: PASS {len(cases)} cases")
"""
