"""Black-box manifest/copy equivalence, including all eight CPU ranks."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from superinfer.engine._manifest import read_tensor
from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.tp_shard import rank_tensor

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    root = weights.write_synthetic(tmp_path_factory.mktemp("manifest") / "source", layers=2,
                                   experts=8, tiny=True, quant="packed", widths={"o_groups": 8, "vocab_size": 64, "hidden_size": 32,
                                           "moe_intermediate_size": 256, "head_dim": 32,
                                           "qk_rope_head_dim": 8, "q_lora_rank": 32, "o_lora_rank": 32})
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (root / name).write_text("{}")
    return root


def invoke(snapshot, cache, *args):
    env = dict(os.environ, W4A8_LOCAL_DIR=str(snapshot), TMPDIR="/data/tmp", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    done = subprocess.run([sys.executable, "-m", "scripts.bench_eight_w4a8", "--model", str(cache), *args],
                          cwd=ROOT, env=env, text=True, capture_output=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines()[-1].startswith("BENCH-eight-W4A8: PASS ")
    return done.stdout


def test_manifest_matches_copy_and_original_tensors(snapshot, tmp_path):
    from scripts.bench_eight_w4a8 import REV

    invoke(snapshot, tmp_path / "view", "--fetch-only")  # no-copy is the default
    invoke(snapshot, tmp_path / "copy", "--fetch-only", "--copy")
    original = {}
    load_checkpoint(snapshot, lambda n, d, s, b: original.update({n: (d, s, bytes(b))}))
    for rank in range(8):
        root = tmp_path / "view" / REV
        manifest_path = root / f"rank-{rank}.manifest.json"
        manifest = json.loads(manifest_path.read_text())
        assert not list((root / f"rank-{rank}").glob("*.safetensors"))
        assert weights.open_checkpoint(root / f"rank-{rank}").tensors == weights.open_checkpoint(snapshot).tensors
        copied = {}
        load_checkpoint(tmp_path / "copy" / REV / f"rank-{rank}",
                        lambda n, d, s, b: copied.update({n: (d, s, bytes(b))}))
        loaded = {}
        report = load_checkpoint(root / f"rank-{rank}",
                                 lambda n, d, s, b: loaded.update({n: (d, s, bytes(b))}))
        total = 0
        for name, entry in manifest["tensors"].items():
            dtype, shape, payload = original[name]
            expected = rank_tensor(name, dtype, shape, memoryview(payload), rank, 8, 8)
            expected_bytes = expected.view(torch.uint8).numpy().tobytes()
            actual = read_tensor(manifest_path, name)
            assert actual == expected_bytes
            cd, cs, cb = copied[name]
            from_copy = rank_tensor(name, cd, cs, memoryview(cb), rank, 8, 8)
            assert from_copy.view(torch.uint8).numpy().tobytes() == actual
            assert loaded[name] == (dtype, tuple(expected.shape), actual)
            total += len(actual)
        assert report.bytes_read == total and report.tensors == len(manifest["tensors"])
        expert_names = [n for n in loaded if ".experts." in n]
        assert expert_names and all(f".experts.{rank}." in n for n in expert_names)


def test_cpu_bench_reports_identical(snapshot, tmp_path):
    reports = []
    for mode in ("--no-copy", "--copy"):
        stdout = invoke(snapshot, tmp_path / mode[2:], "--cpu-fixture", mode)
        reports.append(json.loads(next(line[7:] for line in stdout.splitlines() if line.startswith("REPORT "))))
    assert reports[0] == reports[1]
    assert reports[0]["deterministic"] and reports[0]["out_lengths"] == [2, 2]
    assert reports[0]["world"] == 8 and reports[0]["first_ids"]
    assert reports[0]["ttft_ms"] is None  # untimed CPU equivalence, never fabricated device timing


def test_noncontiguous_expert_slice_and_short_read(tmp_path):
    source = tmp_path / "expert"
    source.write_bytes(bytes(range(24)))
    manifest = {"tensors": {"expert": dict(source=str(source), dtype="U8", shape=[2, 3, 4],
                                          data_start=0, data_offsets=[0, 24], slice=[[1, 2], [0, 3], [1, 3]])}}
    assert read_tensor(manifest, "expert") == bytes([13, 14, 17, 18, 21, 22])
    source.write_bytes(b"")
    with pytest.raises(ValueError, match="short manifest read"):
        read_tensor(manifest, "expert")


@pytest.mark.parametrize("dtype", ["I8", "U8", "F8_E4M3", "F8_E8M0"])
def test_packed_storage_is_not_converted(tmp_path, dtype):
    source = tmp_path / "packed"
    source.write_bytes(b"header" + bytes(range(32)))
    manifest = {"tensors": {"codes": dict(source=str(source), dtype=dtype, shape=[4, 8],
                                         data_start=6, data_offsets=[0, 32], slice=[[0, 4], [2, 4]])}}
    assert read_tensor(manifest, "codes") == bytes([2, 3, 10, 11, 18, 19, 26, 27])


def test_fetch_reads_metadata_only(snapshot, tmp_path):
    import shutil
    import struct
    from scripts.bench_eight_w4a8 import REV

    header_only = tmp_path / "header-only"
    shutil.copytree(snapshot, header_only)
    for path in header_only.glob("*.safetensors"):
        with path.open("r+b") as file:
            length = struct.unpack("<Q", file.read(8))[0]
            file.truncate(8 + length)
    cache = tmp_path / "cache"
    invoke(header_only, cache, "--fetch-only", "--rank", "0", "--no-copy")
    manifest = cache / REV / "rank-0.manifest.json"
    name = next(iter(json.loads(manifest.read_text())["tensors"]))
    with pytest.raises(ValueError, match="short manifest read"):
        read_tensor(manifest, name)


def test_modes_can_share_a_cache(snapshot, tmp_path):
    from scripts.bench_eight_w4a8 import REV

    for mode in ("--copy", "--no-copy", "--copy"):
        invoke(snapshot, tmp_path, "--fetch-only", "--rank", "0", mode)
        assert (tmp_path / REV / "rank-0" / "manifest.json").exists() == (mode == "--no-copy")
