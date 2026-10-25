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


def _probe_without_torch(*args: str) -> subprocess.CompletedProcess:
    # Force a deterministic CPU-only subprocess even on a developer's GPU machine.
    code = f"""
import sys
sys.modules['torch'] = None
sys.argv = ['probe', *{list(args)!r}]
from superinfer.kernels.probe import main
main()
"""
    return subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, check=True)


def test_json_lines_without_torch():
    result = _probe_without_torch()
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
