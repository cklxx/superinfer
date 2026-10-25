from __future__ import annotations

import builtins
import importlib.abc
import importlib.machinery
import importlib.util
import io
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from superinfer.models.ports.h200 import native_precision
from superinfer.server import dryrun

CHECKPOINTS = Path(__file__).parent / "models" / "checkpoints"
BLOCKED = ("torch", "triton", "cuda", "deep_gemm", "flash_mla", "deep_ep", "tile_kernels", "tilelang", "deep_select",
           "flashinfer", "vllm", "pynvml")


def _config(family: str) -> dict:
    return json.loads((CHECKPOINTS / family / "config.json").read_text())


def _run(argv: list[str]) -> tuple[int, list[str]]:
    lines: list[str] = []
    code = dryrun.main(["--engine", "deepinfer", "--dry-run", *argv], out=lines.append)
    return code, lines


def _line(lines: list[str], prefix: str) -> str:
    return next(line for line in lines if line.startswith(prefix))


def test_v41_memory_matches_hand_computation_at_ep8():
    """Every term written out from the real config.json numbers (h=5120, I=2304, 384 experts, ...)."""
    precision = native_precision("sm90", None)[0]  # fp8 experts, 128x128 FP32 scales
    memory = dryrun.v41_memory(_config("deepseek_v4_1"), precision, "fp8", dryrun.Layout(8, 8, 1), max_num_seqs=256,
                               max_model_len=None, gpu_memory_utilization=0.85, hbm_gb=141.0, env={})
    got = {c.name: c.bytes_per_gpu for c in memory.components}
    fp8 = 1 + 4 / (128 * 128)  # one FP32 scale per 128x128 block
    expert = 3 * 5120 * 2304
    hand = {
        "routed experts": 40 * (384 // 8) * expert * fp8,
        "MTP/dspark routed experts": 3 * (128 // 8) * expert * fp8,
        "shared experts": 43 * expert * fp8,
        "router gates": 40 * (384 * 5120 * 2 + 2 * 384 * 4) + 3 * (128 * 5120 * 2 + 2 * 128 * 4),
        # wq_a + wq_b + wkv + wo_a (8 groups of 4096 -> 1024) + wo_b, then q/kv norms and FP32 sink
        "attention": 43 * ((5120 * 1280 + 1280 * 64 * 512 + 5120 * 512 + 4096 * 8192 + 8192 * 5120) * fp8
                           + (1280 + 512) * 2 + 64 * 4)
        + 3 * (2 * 5120 * 512 + 512) * 2 + (5120 * 512 + 512) * 2  # compressors: layers 2, 8, 14 (ratio 2) and 20
        + 8 * (1280 * 32 * 128 * fp8 + 5120 * 32 * 2)  # indexers on the 8 index-source layers
        + 4 * (512 * 128 + 128) * 2,  # indexer k_proj/k_norm on the 4 index-K owners
        "norms + mHC": 43 * (2 * 5120 * 2 + (2 * 24 * 4 * 5120 + 2 * 24 + 6) * 4),
        "embeddings + heads": (2 * 129280 * 5120 + 4 * 5120) * 2 + 3 * 5120 * 5120 * fp8 + 5120 * 2
        + (2 * 129280 * 256 + 5120 + 256 + 5120) * 2,
        "Engram tables": (384006400 + 384016896) // 8 * 256,  # rows padded to 256, split over 8 ranks
        "Engram scales": (384006400 + 384016896) // 8 * (256 // 128) * 4,
        "Engram projections": 2 * (3 * 8 * 256 * 5120 * 5 * fp8 + 2 * 4 * 5120 * 2),
        "vision tower + projector": (32 * (1024 * 3072 + 3072 + 1024 * 1024 + 1024 + 1024 * 5632 + 2816 * 1024 + 2048)
                                     + 3 * 14 * 14 * 1024 + 2048 + 9216 * 5120 + 5120 + 5120 * 5120 + 5120) * 2,
    }
    assert got.keys() == hand.keys()
    for name, value in hand.items():
        assert got[name] == pytest.approx(value, rel=1e-12), name
    assert not next(c for c in memory.components if c.name == "Engram tables").in_hbm  # host RDMA storage by default
    # Paged KV: (528 main + 132 index) bytes on layers 2/8/14 at ratio 2 and 20 at ratio 1; state ring per slot:
    # 43 SWA layers x (128 + 6 backtrack) x 528 bytes + 3 compression rings of (2 + 5) x 2 x 512 fp32.
    per_token = 3 * (528 + 132) / 2 + (528 + 132)
    state = 43 * 134 * 528 + 3 * 7 * 2 * 512 * 4
    assert memory.kv_bytes_per_gpu == 256 * 4096 * per_token + (int(256 * 1.2) + 1) * state
    assert memory.budget_bytes == pytest.approx(0.85 * 141e9)
    assert memory.weight_bytes_per_gpu == pytest.approx(sum(v for k, v in hand.items() if k != "Engram tables"))
    assert memory.fits


def test_engram_tables_count_in_hbm_only_when_forced_onto_the_gpu():
    precision = native_precision("sm90", None)[0]
    kwargs = dict(max_num_seqs=256, max_model_len=None, gpu_memory_utilization=0.85, hbm_gb=141.0)
    host = dryrun.v41_memory(_config("deepseek_v4_1"), precision, "fp8", dryrun.Layout(8, 8, 1), env={}, **kwargs)
    forced = dryrun.v41_memory(_config("deepseek_v4_1"), precision, "fp8", dryrun.Layout(8, 8, 1),
                               env={"DEEPINFER_ENGRAM_FORCE_GPU_STORAGE": "1"}, **kwargs)
    table = (384006400 + 384016896) // 8 * 256
    assert forced.weight_bytes_per_gpu - host.weight_bytes_per_gpu == table


def test_sm90_fp4_experts_take_twice_the_sm100_bytes():
    hf = _config("deepseek_v4_1")
    kwargs = dict(max_num_seqs=1, max_model_len=None, gpu_memory_utilization=0.85, hbm_gb=None, env={})
    sm90 = dryrun.v41_memory(hf, native_precision("sm90", None)[0], "fp8",
                             dryrun.Layout(8, 8, 1), **kwargs)
    sm100 = dryrun.v41_memory(hf, native_precision("sm100", None)[0], "fp4",
                              dryrun.Layout(8, 8, 1), **kwargs)
    routed = {m: next(c.bytes_per_gpu for c in e.components if c.name == "routed experts") for m, e in (("90", sm90), ("100", sm100))}
    elements = 40 * 48 * 3 * 5120 * 2304
    assert routed["90"] == pytest.approx(elements * (1 + 4 / 128**2))  # FP4 -> FP8 on load
    assert routed["100"] == pytest.approx(elements * (0.5 + 1 / 32))  # packed FP4 + UE8M0/32
    assert sm100.fits is None


@pytest.mark.parametrize("family", ["deepseek_v4_1", "glm_5_3", "kimi_k3"])
def test_real_configs_are_config_ok_with_prerequisites_missing(family):
    code, lines = _run(["--model", str(CHECKPOINTS / family), "--platform", "sm90"])
    assert code == 2, "\n".join(lines)
    assert lines[-1] == "DRY-RUN: CONFIG OK"
    for check in ("config", "family", "precision", "kernels", "memory"):
        assert _line(lines, f"OK {check}:")
    assert _line(lines, "MEMORY: exceeds")  # one GPU never holds these checkpoints
    missing = lines[-2]
    assert missing.startswith("MISSING: ") and "tokenizer.json" in missing and "model.safetensors.index.json" in missing
    if importlib.util.find_spec("torch") is None:
        assert "python package torch" in missing
    assert ("runtime factory" in missing) == (family != "deepseek_v4_1")


def test_v41_fits_on_8xh200_and_names_the_dequant_expansion():
    code, lines = _run(["--model", str(CHECKPOINTS / "deepseek_v4_1"), "--ep", "8"])
    assert code == 2
    assert _line(lines, "MEMORY: fits — ").endswith("budget 119.85 GB/GPU (0.85 × 141 GB, 8 GPUs)")
    assert "dequant-on-load from fp4" in _line(lines, "  routed experts: 67.96 GB/GPU")
    assert "GPUs:" not in lines[-2] and "HBM:" not in lines[-2]
    kernels = _line(lines, "OK kernels: 11 roles: ")
    assert "moe=m_grouped_fp8_fp4_gemm_nt_contiguous" in kernels


def test_kimi_needs_more_than_the_8_gpu_layout():
    code, lines = _run(["--model", str(CHECKPOINTS / "kimi_k3"), "--ep", "8"])
    assert code == 2
    assert "GPUs: layout has 8, kimi_k3 needs ≥ 16" in lines[-2]
    assert "marlin_mxfp4_w4a16" in _line(lines, "OK kernels: 13 roles:")


class _Blocker(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Pretends the kernel packages exist so find_spec succeeds, but fails any real import."""

    def __init__(self) -> None:
        self.imported: list[str] = []

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            return importlib.machinery.ModuleSpec(name, self)
        return None

    def create_module(self, spec):
        self.imported.append(spec.name)
        raise ImportError(f"dry-run imported {spec.name}")

    def exec_module(self, module):  # pragma: no cover - create_module always raises
        raise ImportError(module.__name__)


@pytest.fixture
def fake_checkpoint(tmp_path):
    def make(family: str) -> Path:
        directory = tmp_path / family
        directory.mkdir()
        shutil.copy(CHECKPOINTS / family / "config.json", directory / "config.json")
        for name in ("model-00001-of-00001.safetensors", "model.safetensors.index.json", "tokenizer.json"):
            (directory / name).write_bytes(b"\0")
        return directory

    return make


def test_dry_run_imports_no_kernel_package_and_opens_no_weight(fake_checkpoint, monkeypatch):
    directory = fake_checkpoint("deepseek_v4_1")
    opened: list[str] = []
    real_open, real_io_open, real_os_open = builtins.open, io.open, os.open

    def guard(path) -> None:
        if str(path).endswith(".safetensors"):
            opened.append(str(path))
            raise AssertionError(f"dry-run opened {path}")

    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (guard(f), real_open(f, *a, **k))[1])
    monkeypatch.setattr(io, "open", lambda f, *a, **k: (guard(f), real_io_open(f, *a, **k))[1])
    monkeypatch.setattr(os, "open", lambda f, *a, **k: (guard(f), real_os_open(f, *a, **k))[1])
    before = {name for name in sys.modules if name.split(".")[0] in BLOCKED}
    blocker = _Blocker()
    sys.meta_path.insert(0, blocker)
    try:
        code, lines = _run(["--model", str(directory), "--ep", "8"])
    finally:
        sys.meta_path.remove(blocker)
    assert blocker.imported == [] and opened == []
    assert {name for name in sys.modules if name.split(".")[0] in BLOCKED} == before
    # With weights listed and every package findable, nothing is missing: exit 0.
    assert (code, lines[-2], lines[-1]) == (0, "MISSING: none", "DRY-RUN: CONFIG OK"), "\n".join(lines)


def test_bad_config_is_config_fail(tmp_path):
    (tmp_path / "config.json").write_text("{not json")
    code, lines = _run(["--model", str(tmp_path)])
    assert code == 1
    assert lines[0].startswith("FAIL config:")
    assert lines[-1] == "DRY-RUN: CONFIG FAIL — config"


def test_family_override_must_match_the_config_architecture():
    code, lines = _run(["--model", str(CHECKPOINTS / "glm_5_3"), "--model-family", "kimi_k3"])
    assert code == 1
    assert "Glm5NextForConditionalGeneration" in _line(lines, "FAIL family:")
    assert lines[-1] == "DRY-RUN: CONFIG FAIL — family"


def test_unknown_quantization_metadata_fails_precision(fake_checkpoint):
    directory = fake_checkpoint("glm_5_3")
    hf = json.loads((directory / "config.json").read_text())
    hf["quantization_config"]["fmt"] = "e5m2"
    (directory / "config.json").write_text(json.dumps(hf))
    code, lines = _run(["--model", str(directory)])
    assert code == 1
    assert "quantization_config.fmt='e5m2'" in _line(lines, "FAIL precision:")
    assert lines[-1] == "DRY-RUN: CONFIG FAIL — precision"


def test_dry_run_requires_the_deepinfer_engine():
    with pytest.raises(SystemExit) as exc:
        dryrun.main(["--engine", "stub", "--dry-run"])
    assert exc.value.code == 2
