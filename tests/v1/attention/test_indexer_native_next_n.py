# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which next_n the DSA indexer decode path may hand to DeepGEMM unflattened.

Getting this wrong is not a slow path but a crash: `fp8_fp4_paged_mqa_logits`
asserts both that the architecture implements the requested `next_n` and that
the schedule metadata was sized for the matching slot count.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.deep_gemm import _paged_mqa_logits_schedule_slots
from vllm.v1.attention.backends.mla import indexer

NUM_SMS = 114  # H100 PCIe


def _set_arch(monkeypatch, family: int, *, cuda: bool = True, deep_gemm: bool = True):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: cuda)
    monkeypatch.setattr(
        current_platform,
        "is_device_capability_family",
        lambda capability, device_id=0: capability // 10 == family,
    )
    monkeypatch.setattr(indexer, "has_deep_gemm", lambda: deep_gemm)


@pytest.mark.parametrize(
    "family,expected_native",
    [
        # SM90 gained next_n=4 (MTP=3) via 2-CTA multicast, but never 3.
        (9, {1, 2, 4}),
        # SM100 schedules any next_n with multi-atom tiles.
        (10, {1, 2, 3, 4, 5, 8}),
        # SM120 advertises multi-atom too but is unvalidated on hardware, so
        # it stays on the conservative gate. Loosen it only with measurements.
        (12, {1, 2}),
    ],
)
def test_native_decode_gate_per_architecture(monkeypatch, family, expected_native):
    _set_arch(monkeypatch, family)
    for next_n in (1, 2, 3, 4, 5, 8):
        assert indexer._supports_native_decode(next_n) == (next_n in expected_native), (
            f"family={family} next_n={next_n}"
        )


@pytest.mark.parametrize(
    "cuda,deep_gemm", [(False, True), (True, False), (False, False)]
)
def test_native_decode_gate_without_deepgemm(monkeypatch, cuda, deep_gemm):
    """Without the DeepGEMM kernels only the shapes every backend handles."""
    _set_arch(monkeypatch, 9, cuda=cuda, deep_gemm=deep_gemm)
    assert [indexer._supports_native_decode(n) for n in (1, 2, 3, 4)] == [
        True,
        True,
        False,
        False,
    ]


def test_sm90_next_n_4_halves_the_schedule_slots(monkeypatch):
    """SM90 next_n=4 runs one scheduler task per 2-CTA cluster, not per SM."""
    _set_arch(monkeypatch, 9)
    assert _paged_mqa_logits_schedule_slots(NUM_SMS, 4) == NUM_SMS // 2
    for next_n in (1, 2, 3):
        assert _paged_mqa_logits_schedule_slots(NUM_SMS, next_n) == NUM_SMS


@pytest.mark.parametrize("family", [10, 12])
def test_multicast_is_sm90_only(monkeypatch, family):
    _set_arch(monkeypatch, family)
    for next_n in (1, 2, 3, 4):
        assert _paged_mqa_logits_schedule_slots(NUM_SMS, next_n) == NUM_SMS


def test_next_n6_eligibility(monkeypatch):
    """The one-call next_n=6 index logits arm may only see batches whose
    flattened rows group into whole 6-token requests; anything else keeps the
    flattened call."""
    next_n6 = pytest.importorskip("superinfer.kernels.index_logits.next_n6")
    monkeypatch.setattr(next_n6, "available", lambda: True)

    def ok(next_n, tokens, lens, **kw):
        flags = dict(fp4_cache=False, varlen=False, dcp=False) | kw
        return next_n6.eligible(next_n, tokens, torch.tensor(lens), **flags)

    assert ok(6, 6, [6])
    assert ok(6, 18, [6, 0, 6])
    assert not ok(6, 6, [5])
    assert not ok(6, 12, [6, 3, 3])
    assert not ok(6, 9, [6, 3])
    assert not ok(4, 4, [4])
    assert not ok(6, 0, [0])
    assert not ok(6, 6, [6], fp4_cache=True)
    assert not ok(6, 6, [6], varlen=True)
    assert not ok(6, 6, [6], dcp=True)
    monkeypatch.setattr(next_n6, "available", lambda: False)
    assert not ok(6, 6, [6])


@pytest.mark.parametrize("env,family", [("0", 9), (None, 10)])
def test_next_n6_off_switch_and_off_sm90(monkeypatch, env, family):
    """Default-on only on SM90; SUPERINFER_INDEX_LOGITS_NEXT_N6=0 turns it off."""
    if env is None:
        monkeypatch.delenv("SUPERINFER_INDEX_LOGITS_NEXT_N6", raising=False)
    else:
        monkeypatch.setenv("SUPERINFER_INDEX_LOGITS_NEXT_N6", env)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda cap: cap // 10 == family
    )
    assert indexer._next_n6_module(SimpleNamespace(additional_config={})) is None


def test_next_n6_header_pin(tmp_path):
    """The launcher instantiates DeepGEMM's kernel headers as pinned; a changed
    byte must refuse the arm."""
    next_n6 = pytest.importorskip("superinfer.kernels.index_logits.next_n6")
    root = Path(__file__).parents[3] / "third_party/git/DeepGEMM/deep_gemm/include"
    if not root.is_dir():
        pytest.skip("third_party DeepGEMM sources not checked out")
    assert next_n6.header_mismatches(root) == []
    for rel in next_n6.PINNED:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((root / rel).read_bytes())
    assert next_n6.header_mismatches(tmp_path) == []
    first = tmp_path / next(iter(next_n6.PINNED))
    first.write_bytes(first.read_bytes() + b"\n")
    assert len(next_n6.header_mismatches(tmp_path)) == 1
