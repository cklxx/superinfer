from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from superinfer.kernels.table import ProbeRow, probe_rows

ROOT = Path(__file__).resolve().parents[3]
# Every document that quotes the probe's size; each must carry the `--summary` line verbatim.
SUMMARY_DOCS = ("docs/kernels.md", "docs/okr.md", "docs/readiness-to-boot.md", "docs/reports/arch-page.md")

probe_module = importlib.import_module("superinfer.kernels.probe")
ENTRY = ProbeRow("test", "entry", "pkg", "entry", (90,), "", "", "", "")


def test_no_device_does_not_import_kernel_packages(monkeypatch):
    def import_module(name):
        assert name == "torch"
        raise ModuleNotFoundError("no CPU torch installed")

    monkeypatch.setattr(probe_module.importlib, "import_module", import_module)
    assert all(row.status == "no_device" for row in probe_module.probe())


@pytest.mark.parametrize("cuda", [
    SimpleNamespace(is_available=lambda: False),
    SimpleNamespace(is_available=lambda: True, get_device_capability=lambda: (9, 0)),
])
def test_device_detection(monkeypatch, cuda):
    monkeypatch.setattr(probe_module.importlib, "import_module", lambda name: SimpleNamespace(cuda=cuda))
    capability, _ = probe_module._device_capability()
    assert capability == ((9, 0) if cuda.is_available() else None)


@pytest.mark.parametrize("architectures,status", [((90,), "ok"), ((100,), "unsupported_arch"), ((), "unsupported_arch")])
def test_architecture_status(monkeypatch, architectures, status):
    monkeypatch.setattr(probe_module, "_device_capability", lambda: ((9, 0), ""))
    monkeypatch.setattr(probe_module, "probe_rows", lambda: (replace(ENTRY, architectures=architectures),))
    monkeypatch.setattr(probe_module.importlib, "import_module", lambda name: SimpleNamespace(entry=object()))
    row, = probe_module.probe()
    assert row.status == status
    assert row.device_capability == (9, 0)


@pytest.mark.parametrize("failure", [ModuleNotFoundError("missing"), OSError("extension ABI"), RuntimeError("build failed")])
def test_broken_package_is_one_not_built_row(monkeypatch, failure):
    monkeypatch.setattr(probe_module, "_device_capability", lambda: ((9, 0), ""))
    monkeypatch.setattr(probe_module, "probe_rows", lambda: (
        replace(ENTRY, key="broken", module="broken"),
        replace(ENTRY, key="good", module="good"),
    ))

    def import_module(name):
        if name == "broken":
            raise failure
        return SimpleNamespace(entry=object())

    monkeypatch.setattr(probe_module.importlib, "import_module", import_module)
    rows = probe_module.probe()
    assert [row.status for row in rows] == ["not_built", "ok"]
    assert str(failure) in rows[0].detail


def test_missing_symbol_is_not_built(monkeypatch):
    monkeypatch.setattr(probe_module, "_device_capability", lambda: ((9, 0), ""))
    monkeypatch.setattr(probe_module, "probe_rows", lambda: (ENTRY,))
    monkeypatch.setattr(probe_module.importlib, "import_module", lambda name: SimpleNamespace())
    assert probe_module.probe()[0].status == "not_built"


@pytest.mark.parametrize("arguments", [[], ["--json"]])
def test_json_lines_without_torch(arguments):
    # Force a deterministic CPU-only subprocess even on a developer's GPU machine.
    code = """
import runpy
import sys
sys.modules['torch'] = None
runpy.run_module('superinfer.kernels.probe', run_name='__main__')
"""
    result = subprocess.run([sys.executable, "-c", code, *arguments], text=True, capture_output=True, check=True)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    kernels = [row for row in rows if "role" not in row]
    roles = [row for row in rows if "role" in row]
    assert len(kernels) == 58
    assert all(row["status"] == "no_device" and row["device_capability"] is None for row in kernels)
    assert {row["platform"] for row in roles} == {"sm90", "sm100", "ascend"}
    assert all(row["usable"] is None for row in roles)
    assert result.stderr == ""


def test_no_role_resolves_to_torch_while_a_non_torch_option_matches():
    rows = probe_module.probe_roles()
    shadowed = [f"{r.model_family}/{r.platform}/{r.role}{r.facts}: {r.kernel} over {r.alternatives}"
                for r in rows if r.last_resort_torch and r.alternatives]
    assert shadowed == []
    assert all(r.last_resort_torch == r.kernel.startswith("torch_") for r in rows if r.kernel)


def test_torch_ordered_before_a_real_kernel_is_reported(tmp_path):
    path = tmp_path / "kernels.toml"
    path.write_text("""schema = 1
[capabilities]
cuda_runtime = "x"
[platforms.sm90]
capabilities = ["cuda_runtime"]
[families.port.roles.einsum]
facts = []
[[families.port.roles.einsum.options]]
kernel = "torch_einsum"
platforms = ["sm90"]
[[families.port.roles.einsum.options]]
kernel = "real_einsum"
platforms = ["sm90"]
""")
    row, = probe_module.probe_roles(table_path=path)
    assert (row.kernel, row.last_resort_torch, row.alternatives) == ("torch_einsum", True, ("real_einsum",))


def test_sm90_roles_settled_by_the_pinned_sources():
    rows = {(r.model_family, r.role, tuple(r.facts.items())): r for r in probe_module.probe_roles(("sm90",))}
    native = {(role, facts): r.kernel for (family, role, facts), r in rows.items() if family == "deepseek_v4_1"}
    assert native[("absorb_einsum", ())] == "fp8_einsum_bf16_out"
    assert native[("index", ())] == "fp8_fp4_mqa_logits(non-MX)"
    assert native[("candidate_index", ())] == "torch_candidate_mqa_logits"
    assert native[("decode_index", (("page_size", 64), ("candidates", False)))] == "fp8_fp4_paged_mqa_logits"
    assert native[("decode_index", (("page_size", 64), ("candidates", True)))] == "fp8_paged_mqa_logits+candidate_gather"


def test_device_roles_report_the_selected_probe(monkeypatch, capsys):
    statuses = {("deepseek_v4_1", "deep_gemm.fp8_einsum"): "not_built"}
    rows = {r.role: r for r in probe_module.probe_roles(("sm90",), statuses) if r.model_family == "deepseek_v4_1"}
    assert (rows["absorb_einsum"].kernel, rows["absorb_einsum"].usable) == ("fp8_einsum_bf16_out", False)
    assert rows["absorb_einsum"].detail == "deep_gemm.fp8_einsum: not_built"
    assert (rows["gate"].usable, rows["gate"].detail) == (True, "in-tree implementation")

    monkeypatch.setattr(probe_module, "_device_capability", lambda: ((9, 0), ""))
    monkeypatch.setattr(probe_module, "probe_rows", lambda: (replace(ENTRY, family="deepseek_v4_1", key="deep_gemm.fp8_einsum"),))
    monkeypatch.setattr(probe_module.importlib, "import_module", lambda name: SimpleNamespace(entry=object()))
    monkeypatch.setattr(sys, "argv", ["probe"])
    probe_module.main()
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    roles = [line for line in lines if "role" in line]
    assert {line["platform"] for line in roles} == {"sm90"}
    einsum, = [line for line in roles if line["role"] == "absorb_einsum"]
    assert (einsum["kernel"], einsum["last_resort_torch"], einsum["usable"]) == ("fp8_einsum_bf16_out", False, True)


def _probe_cli_device(monkeypatch, capability, builds=()):
    import deepinfer.platform as platform_module

    detected = []

    def detect(platform):
        detected.append(platform.name)
        return platform.capabilities | (frozenset(builds) if platform.has("cuda_runtime") else frozenset())

    monkeypatch.setattr(platform_module, "detect_capabilities", detect)
    monkeypatch.setattr(probe_module, "_device_capability", lambda: (capability, "simulated device"))
    # An actual stdlib entry point keeps these CLI tests independent of installed kernel packages.
    monkeypatch.setattr(probe_module, "probe_rows", lambda: (
        replace(ENTRY, family="deepseek_v4_1", key="deep_gemm.fp8_einsum", module="json", symbol="loads"),
    ))
    return detected


@pytest.mark.parametrize("platform", ["sm90", "sm100", "ascend"])
@pytest.mark.parametrize("capability", [None, (8, 9), (9, 0), (10, 0)])
def test_probe_cli_platform_overrides_device_with_build_capabilities(monkeypatch, capsys, platform, capability):
    detected = _probe_cli_device(monkeypatch, capability, builds=("triton_indexer", "flashinfer_mla_sparse"))
    probe_module._main(["--platform", platform])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    kernel, *roles = rows
    assert kernel["device_capability"] == (list(capability) if capability else None)
    expected_status = "no_device" if capability is None else "ok" if capability == (9, 0) else "unsupported_arch"
    assert kernel["status"] == expected_status
    assert {role["platform"] for role in roles} == {platform}
    assert detected == ([] if capability is None else [platform])
    if capability is None:
        assert all(role["usable"] is None for role in roles)
    if platform == "sm90":
        native = {role["role"]: role for role in roles if role["model_family"] == "deepseek_v4_1"}
        assert native["candidate_index"]["kernel"] == (
            "torch_candidate_mqa_logits" if capability is None else "triton_candidate_mqa_logits"
        )
        assert native["attention"]["kernel"] == (
            "torch_sparse_attention" if capability is None else "flashinfer_mla_sparse_sm90"
        )
        assert native["absorb_einsum"]["usable"] == (None if capability is None else capability == (9, 0))


@pytest.mark.parametrize("capability,platforms", [
    (None, {"sm90", "sm100", "ascend"}), ((8, 9), set()), ((9, 0), {"sm90"}), ((10, 0), {"sm100"}),
])
def test_probe_cli_default_and_explicit_json_are_identical(monkeypatch, capsys, capability, platforms):
    detected = _probe_cli_device(monkeypatch, capability)
    probe_module._main([])
    default = capsys.readouterr().out
    probe_module._main(["--json"])
    explicit = capsys.readouterr().out
    assert default == explicit
    rows = [json.loads(line) for line in explicit.splitlines()]
    assert {row["platform"] for row in rows if "role" in row} == platforms
    assert detected == ([] if capability is None or capability == (8, 9) else list(platforms) * 2)


@pytest.mark.parametrize("native_torch,port_torch", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("json_flag", [[], ["--json"]])
def test_probe_cli_required_summary_gates_only_native_fallbacks(monkeypatch, capsys, native_torch, port_torch, json_flag):
    _probe_cli_device(monkeypatch, (8, 9))
    native = probe_module.RoleProbe(
        "deepseek_v4_1", "decode_index", "sm90", {"page_size": 128, "candidates": True},
        "torch_candidate_mqa_logits" if native_torch else "triton_paged_mqa_logits", native_torch, (), False, "test",
    )
    roles = [
        native,
        replace(native, facts={"page_size": 128, "candidates": False}),
        replace(native, model_family="kimi_k3", role="low_latency_proj", facts={},
                kernel="torch_mm" if port_torch else "linear", last_resort_torch=port_torch),
        replace(native, role="unmatched", facts={}, kernel=None, last_resort_torch=False),
    ]
    monkeypatch.setattr(probe_module, "probe_roles", lambda *args: roles)
    if native_torch:
        with pytest.raises(SystemExit) as exc:
            probe_module._main(["--platform", "sm90", "--require-role-table", *json_flag])
        assert exc.value.code == 1
    else:
        assert probe_module._main(["--platform", "sm90", "--require-role-table", *json_flag]) is None
    *lines, summary = capsys.readouterr().out.splitlines()
    assert len(lines) == 5
    assert [json.loads(line)["kernel"] for line in lines[1:]] == [role.kernel for role in roles]
    labels = []
    if native_torch:
        labels.extend([
            "deepseek_v4_1/decode_index[candidates=True,page_size=128]",
            "deepseek_v4_1/decode_index[candidates=False,page_size=128]",
        ])
    if port_torch:
        labels.append("kimi_k3/low_latency_proj[]")
    assert summary == f"roles: 3 resolved, {len(labels)} torch fallbacks: {' '.join(labels) or 'none'}"


@pytest.mark.parametrize("arguments,exit_code", [(["--help"], 0), (["--platform", "sm89"], 2), (["--unknown"], 2)])
def test_probe_cli_parser_exits_before_device_probe(monkeypatch, capsys, arguments, exit_code):
    def unexpected_probe():
        pytest.fail("argument validation must precede device probing")

    monkeypatch.setattr(probe_module, "probe", unexpected_probe)
    with pytest.raises(SystemExit) as exc:
        probe_module._main(arguments)
    assert exc.value.code == exit_code
    output = capsys.readouterr()
    if exit_code == 0:
        assert all(flag in output.out for flag in ("--platform", "--require-role-table", "--json"))
    else:
        assert "error:" in output.err


def test_probe_cli_module_entry_enforces_static_native_fallbacks():
    code = """
import runpy
import sys
sys.modules['torch'] = None
runpy.run_module('superinfer.kernels.probe', run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-c", code, "--platform", "sm90", "--require-role-table", "--json"],
        text=True, capture_output=True,
    )
    assert result.returncode == 1
    *lines, summary = result.stdout.splitlines()
    roles = [row for line in lines if "role" in (row := json.loads(line))]
    assert {row["platform"] for row in roles} == {"sm90"}
    assert all(row["usable"] is None for row in roles)
    assert summary.startswith("roles: ")
    assert "deepseek_v4_1/attention[]" in summary
    assert "deepseek_v4_1/candidate_index[]" in summary
    assert result.stderr == ""


def _probe_without_torch(*args: str) -> subprocess.CompletedProcess:
    # Force a deterministic CPU-only subprocess even on a developer's GPU machine. The module entry
    # reads the command line; main() keeps its no-argument contract.
    code = """
import runpy
import sys
sys.modules['torch'] = None
runpy.run_module('superinfer.kernels.probe', run_name='__main__')
"""
    return subprocess.run([sys.executable, "-c", code, *args], text=True, capture_output=True, check=True)


def test_docs_quote_the_probe_summary():
    rows = [json.loads(line) for line in _probe_without_torch().stdout.splitlines()]
    kernels = sum("role" not in row for row in rows)
    roles = len(rows) - kernels
    assert kernels == len(probe_rows())  # one kernel row per [[probe]] entry in deepinfer/kernels.toml
    assert roles == len(probe_module.probe_roles())
    summary = probe_module._summary(kernels, roles)
    assert _probe_without_torch("--summary").stdout == summary + "\n"

    split = Counter(row.family for row in probe_rows())
    for doc in SUMMARY_DOCS:
        text = (ROOT / doc).read_text()
        assert summary in text, f"{doc} does not quote `{summary}`"
        assert not re.search(r"\b\d+ probe rows\b", text), f"{doc}: write `{summary}`, not a bare probe-row count"
        for number, kind in re.findall(r"\b(\d+) (kernel|role) rows\b", text):
            assert int(number) == (kernels if kind == "kernel" else roles), (
                f"{doc}: `{number} {kind} rows`, probe --summary says `{summary}`")
        for quoted in re.findall(r"kernel rows (\d+(?: \+ \d+)+)", text):
            assert [int(n) for n in quoted.split(" + ")] == list(split.values()), f"{doc}: split {quoted} != {dict(split)}"
