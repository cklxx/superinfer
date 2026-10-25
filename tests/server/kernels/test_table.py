from __future__ import annotations

import ast
import importlib
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from superinfer.kernels.render import render
from superinfer.kernels.table import TABLE_PATH, docs_sections, probe_rows
from superinfer.models.ports.h200 import profile_for
from superinfer.models.registry import ModelFamily

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs" / "kernels.md"
probe_module = importlib.import_module("superinfer.kernels.probe")


def code_kernel_names(root: Path = ROOT / "deepinfer") -> list[tuple[str, str, str]]:
    """Return (module, symbol, file:line) for engine kernel references."""
    names = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text())
        relative_path = path.relative_to(root.parent)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == "deep_gemm"):
                names.append(("deep_gemm", node.attr, f"{relative_path}:{node.lineno}"))
            elif (isinstance(node, ast.ImportFrom) and node.level == 0
                    and node.module in {"deep_gemm", "flash_mla"}):
                names.extend((node.module, alias.name, f"{relative_path}:{node.lineno}") for alias in node.names)
    return names


def profile_references(tree: ast.AST):
    """Yield table roles, capability names, and compared kernel literals.

    A local name assigned from a role read (`kernel = self.profile.kernels.select("role", ...)`)
    counts as that role read when compared.
    """
    def direct_role_read(node):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "kernels":
            return node.slice
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "select"
                and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "kernels" and node.args):
            return node.args[0]
        return None

    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            role = direct_role_read(node.value)
            if role is not None:
                assert aliases.setdefault(node.targets[0].id, role.value) == role.value, node.targets[0].id

    def role_read(node):
        if isinstance(node, ast.Name) and node.id in aliases:
            return ast.Constant(aliases[node.id])
        return direct_role_read(node)

    def strings(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value
        elif isinstance(node, (ast.Tuple, ast.List)):
            for element in node.elts:
                yield from strings(element)

    for node in ast.walk(tree):
        role = role_read(node)
        if role is not None and not isinstance(node, ast.Name):
            yield "role", role.value, None, node.lineno
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "has"
                and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "platform" and node.args):
            yield "capability", node.args[0].value, None, node.lineno
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            for left, operator, right in zip(operands, node.ops, operands[1:]):
                if isinstance(operator, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)):
                    for read, other in ((left, right), (right, left)):
                        role = role_read(read)
                        if role is not None:
                            for literal in strings(other):
                                yield "kernel", role.value, literal, node.lineno
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "endswith"):
            role = role_read(node.func.value)
            if role is not None and node.args:
                for literal in strings(node.args[0]):
                    yield "suffix", role.value, literal, node.lineno


def test_code_names():
    with TABLE_PATH.open("rb") as stream:
        table = tomllib.load(stream)
    known = {(row.module, row.symbol) for row in probe_rows() if row.family == "deepseek_v4_1"}
    utilities = set(table["families"]["deepseek_v4_1"]["utilities"])
    missing = [
        f"{location}: {module}.{symbol}"
        for module, symbol, location in code_kernel_names()
        if (module, symbol) not in known and symbol not in utilities
    ]
    assert missing == []

    # Load the engine API during execution so collection keeps its import boundary.
    from deepinfer.platform import NATIVE_FAMILY, load_kernel_table

    kernel_table = load_kernel_table()
    roles = kernel_table.families[NATIVE_FAMILY].roles
    for path in sorted((ROOT / "deepinfer").rglob("*.py")):
        for kind, name, literal, line in profile_references(ast.parse(path.read_text())):
            location = f"{path.relative_to(ROOT)}:{line}"
            if kind == "capability":
                assert name in kernel_table.capabilities, f"{location}: unknown capability {name!r}"
                continue
            assert name in roles, f"{location}: unknown role {name!r}"
            options = {option.kernel for option in roles[name].options}
            if kind == "kernel":
                assert literal in options, f"{location}: {literal!r} is not an option for {name!r}"
            elif kind == "suffix":
                assert any(kernel.endswith(literal) for kernel in options), f"{location}: unknown suffix {literal!r} for {name!r}"

    all_kernels = {option.kernel for family in kernel_table.families.values()
                   for role in family.roles.values() for option in role.options}
    port = ROOT / "superinfer/models/ports/h200.py"
    literals = {node.value for node in ast.walk(ast.parse(port.read_text()))
                if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    assert literals.isdisjoint(all_kernels), f"H200 kernel literals duplicate the table: {literals & all_kernels}"


def test_family_and_probe_references():
    with TABLE_PATH.open("rb") as stream:
        table = tomllib.load(stream)
    families = {family.value for family in ModelFamily}
    keys = {(row.family, row.key) for row in probe_rows()}
    assert {family for family, key in keys} <= families | {"mpk"}
    assert set(table["families"]) <= families
    assert set(docs_sections()) == {family for family, key in keys}
    for family, config in table["families"].items():
        for role in config["roles"].values():
            for option in role["options"]:
                if "probe" in option:
                    assert (family, option["probe"]) in keys


def test_matrix_parity(monkeypatch):
    monkeypatch.setattr(probe_module, "_device_capability", lambda: (None, "test: no device"))
    expected = []
    family = None
    for line in DOCS.read_text().splitlines():
        if line.startswith("## MPK engine"):
            family = "mpk"
        elif line.startswith("## "):
            match = re.search(r"\(`([^`]+)`\)", line)
            family = match[1] if match else None
        if line.startswith("| `"):
            assert family is not None
            expected.append((family, line.split("`")[1]))
    table = [(row.family, row.key) for row in probe_rows()]
    rows = probe_module.probe()
    actual = [(row.model_family, row.kernel) for row in rows]
    assert actual == table == expected
    assert len(actual) == len(set(actual)) == 58
    assert all(row.status == "no_device" and row.device_capability is None for row in rows)


def test_docs_are_rendered():
    markdown = DOCS.read_text()
    assert render(markdown) == markdown


def test_render_check_and_repair(tmp_path):
    command = [sys.executable, "-m", "superinfer.kernels.render"]
    result = subprocess.run([*command, "--check"], cwd=ROOT, text=True, capture_output=True)
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")

    # Both headers and data belong to the renderer; surrounding prose belongs to the author.
    original = DOCS.read_text()
    mutated = original.replace("# H200 (SM90) kernel matrix", "# Preserved custom prose", 1)
    mutated = mutated.replace("Source repo + path (call site)", "stale source header", 1)
    mutated = mutated.replace("sparse MQA prefill over top-k indexed latent KV", "stale computation", 1)
    path = tmp_path / "kernels.md"
    path.write_text(mutated)
    result = subprocess.run([*command, "--check", str(path)], cwd=ROOT, text=True, capture_output=True)
    assert result.returncode == 1
    assert result.stderr == ""
    assert result.stdout.startswith(f"--- {path}\n+++ {path} (rendered)\n@@")
    assert "stale source header" in result.stdout and "stale computation" in result.stdout
    assert path.read_text() == mutated

    subprocess.run([*command, str(path)], cwd=ROOT, check=True)
    expected = original.replace("# H200 (SM90) kernel matrix", "# Preserved custom prose", 1)
    assert path.read_text() == expected


@pytest.mark.parametrize("family,ep", [
    (ModelFamily.GLM_5_3, False),
    (ModelFamily.GLM_5_3, True),
    (ModelFamily.KIMI_K3, False),
])
def test_h200_parity(family, ep):
    with TABLE_PATH.open("rb") as stream:
        table = tomllib.load(stream)
    config = table["families"][family.value]
    assert "utilities" not in config
    choices = []
    for role, spec in config["roles"].items():
        options = []
        for index, option in enumerate(spec["options"]):
            assert option["platforms"] == ["sm90"]
            assert option.get("probe") == (role if index == 0 else None)
            when = option.get("when", {})
            assert set(when) <= {"expert_parallel"}
            if "expert_parallel" not in when or ep in when["expert_parallel"]:
                options.append(option["kernel"])
        if options:
            assert 1 <= len(options) <= 2
            choices.append((role, options[0], options[1] if len(options) == 2 else None))
        expected_facts = (["expert_parallel"] if family == ModelFamily.GLM_5_3 and role in {
            "moe.triton_cutlass_fp8", "moe.flashinfer_cutlass_fp8", "moe.ep_dispatch",
        } else [])
        assert spec["facts"] == expected_facts
    assert choices == [
        (choice.probe_key, choice.implementation, choice.fallback)
        for choice in profile_for(family, expert_parallel=ep).kernels
    ]


def test_table_readers_do_not_import_deepinfer():
    code = """
import sys
from superinfer.kernels.table import TABLE_PATH, docs_sections, probe_rows
from superinfer.kernels.render import render
assert TABLE_PATH.name == 'kernels.toml'
assert len(probe_rows()) == 58
assert len(docs_sections()) == 4
assert not any(name.split('.')[0] in {'deepinfer', 'torch', 'mirage'} for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_table_readers_accept_an_alternate_path(tmp_path):
    path = tmp_path / "kernels.toml"
    path.write_text('''
[docs.example]
key = "Custom header"
[[probe]]
family = "example"
key = "pkg.entry"
module = "pkg"
symbol = "entry"
architectures = [90, 100]
source = "`source.py:1`"
computes = "custom computation"
status = "`native`"
fallback = "none"
''')
    row, = probe_rows(path)
    assert (row.family, row.key, row.architectures) == ("example", "pkg.entry", (90, 100))
    assert (row.source, row.computes, row.status, row.fallback) == (
        "`source.py:1`", "custom computation", "`native`", "none",
    )
    assert docs_sections(path) == {"example": {"key": "Custom header"}}
