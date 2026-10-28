"""Black-box manifest/copy equivalence through scripts.bench_eight_w4a8: the rank manifests and copies it writes, and
the eight-rank CPU REPORT, identical in both modes (the end-to-end proof that both routes serve the same bytes)."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from superinfer.mpk.builders import weights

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


def _rev(cache: Path) -> Path:
    (root,) = [p for p in cache.iterdir() if p.is_dir()]  # the pinned release revision
    return root


def test_manifest_and_copy_describe_the_same_rank_cut(snapshot, tmp_path):
    invoke(snapshot, tmp_path / "view", "--fetch-only")  # no-copy is the default
    invoke(snapshot, tmp_path / "copy", "--fetch-only", "--copy")
    view, copy = _rev(tmp_path / "view"), _rev(tmp_path / "copy")
    for rank in range(8):
        manifest = json.loads((view / f"rank-{rank}.manifest.json").read_text())
        assert (manifest["rank"], manifest["world"]) == (rank, 8)
        assert not list((view / f"rank-{rank}").glob("*.safetensors"))  # the view copies no payload
        assert (view / f"rank-{rank}" / "manifest.json").resolve() == (view / f"rank-{rank}.manifest.json").resolve()
        assert list((copy / f"rank-{rank}").glob("*.safetensors"))
        experts = [n for n in manifest["tensors"] if ".experts." in n]
        # the default layout is tp: every rank holds a column slice of every expert (8 experts x 2 layers, each w1,
        # w2, w3 and its scale). w1/w3 are cut by rows, 32 of the 256 each, and w2 by its stored columns, 16 each
        assert len(experts) == 6 * 2 * 8
        assert all(e["slice"] == [[rank * 32, (rank + 1) * 32], [0, 16]] for n, e in manifest["tensors"].items()
                   if ".experts." in n and ".w1.weight" in n)
        assert all(e["slice"][1] == [rank * 16, (rank + 1) * 16] for n, e in manifest["tensors"].items()
                   if ".experts." in n and ".w2.weight" in n)
        for entry in manifest["tensors"].values():
            assert Path(entry["source"]).parent == snapshot.resolve()
            assert len(entry["slice"]) == len(entry["shape"])
            assert all(0 <= lo < hi <= d for (lo, hi), d in zip(entry["slice"], entry["shape"]))


def test_cpu_bench_reports_identical(snapshot, tmp_path):
    reports = []
    for mode in ("--no-copy", "--copy"):
        stdout = invoke(snapshot, tmp_path / mode[2:], "--cpu-fixture", mode)
        reports.append(json.loads(next(line[7:] for line in stdout.splitlines() if line.startswith("REPORT "))))
    assert reports[0] == reports[1]
    assert reports[0]["deterministic"] and reports[0]["out_lengths"] == [2, 2]
    assert reports[0]["world"] == 8 and reports[0]["first_ids"]
    assert reports[0]["ttft_ms"] is None  # untimed CPU equivalence, never fabricated device timing


def test_fetch_reads_metadata_only(snapshot, tmp_path):
    import shutil
    import struct

    header_only = tmp_path / "header-only"
    shutil.copytree(snapshot, header_only)
    for path in header_only.glob("*.safetensors"):
        with path.open("r+b") as file:
            length = struct.unpack("<Q", file.read(8))[0]
            file.truncate(8 + length)
    cache = tmp_path / "cache"
    invoke(header_only, cache, "--fetch-only", "--rank", "0", "--no-copy")  # PASS with no payload bytes at all
    assert json.loads((_rev(cache) / "rank-0.manifest.json").read_text())["tensors"]


def test_modes_can_share_a_cache(snapshot, tmp_path):
    for mode in ("--copy", "--no-copy", "--copy"):
        invoke(snapshot, tmp_path, "--fetch-only", "--rank", "0", mode)
        assert (_rev(tmp_path) / "rank-0" / "manifest.json").exists() == (mode == "--no-copy")
