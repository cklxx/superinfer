"""Device probing must use the same indexer build capabilities as the runtime resolver."""

from __future__ import annotations

import importlib
import json
import sys
from types import ModuleType

import pytest

probe_module = importlib.import_module("superinfer.kernels.probe")
CANDIDATE = "triton_candidate_mqa_logits"
DECODE = "triton_paged_mqa_logits"
FALLBACK = "torch_candidate_mqa_logits"


def _indexer_exports(monkeypatch: pytest.MonkeyPatch, exports: tuple[str, ...] | None) -> None:
    package = None if exports is None else ModuleType("superinfer.kernels.indexer")
    if package is not None:
        for name in exports:
            setattr(package, name, object())
    monkeypatch.setitem(sys.modules, "superinfer.kernels.indexer", package)
    monkeypatch.setitem(sys.modules, "flashinfer.mla", None)


@pytest.mark.parametrize(
    "exports",
    [None, (CANDIDATE,), (DECODE,), (CANDIDATE, DECODE)],
    ids=["absent", "candidate-only", "decode-only", "both-kernels"],
)
def test_device_probe_matches_runtime_capabilities(
    monkeypatch: pytest.MonkeyPatch,
    exports: tuple[str, ...] | None,
) -> None:
    from deepinfer.platform import build_profile, detect_capabilities, platform_facts

    _indexer_exports(monkeypatch, exports)
    capabilities = detect_capabilities(platform_facts("sm90"))
    ready = exports == (CANDIDATE, DECODE)
    assert ("triton_indexer" in capabilities) is ready
    runtime = build_profile("sm90", capabilities=capabilities).kernels

    candidate_options = [option.kernel for option in runtime.options("candidate_index")]
    assert candidate_options == ([CANDIDATE, FALLBACK] if ready else [FALLBACK])
    for candidates in (False, True):
        decode_options = [option.kernel for option in runtime.options("decode_index", page_size=128, candidates=candidates)]
        assert decode_options == ([DECODE, FALLBACK] if ready else [FALLBACK])

    rows = [row for row in probe_module.probe_roles(("sm90",), statuses={}) if row.model_family == "deepseek_v4_1"]
    (candidate,) = [row for row in rows if row.role == "candidate_index"]
    assert candidate.kernel == runtime.select("candidate_index")
    assert candidate.last_resort_torch is not ready
    assert candidate.alternatives == ((CANDIDATE,) if ready else ())
    assert candidate.usable is True
    for row in rows:
        assert row.kernel == runtime.select(row.role, **row.facts), runtime.reason(row.role, **row.facts)
        assert row.alternatives == tuple(
            option.kernel for option in runtime.options(row.role, **row.facts) if not option.kernel.startswith("torch_")
        )


def test_static_probe_does_not_detect_build_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    import deepinfer.platform as platform_module

    _indexer_exports(monkeypatch, (CANDIDATE, DECODE))

    def unexpected_detection(_platform: object) -> None:
        pytest.fail("a static no-device probe must not detect installed build capabilities")

    monkeypatch.setattr(platform_module, "detect_capabilities", unexpected_detection)
    rows = probe_module.probe_roles(("sm90",))
    (candidate,) = [row for row in rows if row.model_family == "deepseek_v4_1" and row.role == "candidate_index"]
    assert candidate.kernel == FALLBACK
    assert candidate.last_resort_torch is True
    assert candidate.usable is None
    assert candidate.detail == "static table resolution; no device"


def test_sm90_probe_cli_reports_available_candidate_kernel(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _indexer_exports(monkeypatch, (CANDIDATE, DECODE))
    row = probe_module.KernelProbe(
        "deepseek_v4_1",
        "deep_gemm.fp8_fp4_mqa_logits",
        probe_module.ProbeStatus.NOT_BUILT,
        (9, 0),
        "simulated SM90 device",
    )
    monkeypatch.setattr(probe_module, "probe", lambda: [row])

    probe_module.main()

    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (candidate,) = [item for item in rows if item.get("model_family") == "deepseek_v4_1" and item.get("role") == "candidate_index"]
    assert candidate["platform"] == "sm90"
    assert candidate["kernel"] == CANDIDATE
    assert candidate["last_resort_torch"] is False
    assert candidate["alternatives"] == [CANDIDATE]
    assert candidate["usable"] is True
