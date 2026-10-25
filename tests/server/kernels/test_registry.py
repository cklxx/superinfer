"""CPU-only regression tests for the source-based kernel coverage registry."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "check_test_uniqueness.py"
A_FILE = "tests/server/kernels/numerics/test_alpha_ops.py"
B_FILE = "tests/server/kernels/numerics/test_beta_ops.py"
A_ROW = ("family", "role", "alpha", A_FILE, "test_synthetic_alpha", "OPT-A", "covered")
B_ROW = ("family", "role", "beta", B_FILE, "test_synthetic_beta", "OPT-B", "covered")


@pytest.fixture(scope="module")
def registry():
    spec = importlib.util.spec_from_file_location("kernel_registry_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _function(row=A_ROW, *, decorators=None, asynchronous=False):
    if decorators is None:
        decorators = f"@pytest.mark.kernel_role({', '.join(repr(part) for part in row[:3])})"
    definition = "async def" if asynchronous else "def"
    return f"{decorators}\n{definition} {row[4]}():\n    pass\n"


def _tree(tmp_path, *, rows=(A_ROW,), sources=None, options=None, extras=(), padded=False):
    """Write a tiny registry; the checker must parse, never import, its Python files."""
    def markdown_row(values):
        values = [f"`  {value}  `" if padded else str(value) for value in values]
        return "| " + " | ".join(values) + " |"

    buckets = [("OPT-A", "test_alpha_*.py", "alpha"), ("OPT-B", "test_beta_*.py", "beta")]
    tables = [
        ("Buckets", ("owner", "file glob", "scope"), buckets),
        ("Role rows", ("family", "role", "kernel", "test file", "test function", "owner", "status"), rows),
        ("Other test functions in `numerics/`", ("test file", "test function", "reason"), extras),
    ]
    document = "# Kernel test map\n\n"
    for heading, header, values in tables:
        separator = "|" + "|".join(["---"] * len(header)) + "|"
        document += f"## {heading}\n\n{markdown_row(header)}\n{separator}\n"
        document += "\n".join(markdown_row(row) for row in values) + "\n\n"
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/kernel-test-map.md").write_text(document)

    options = [row[:3] for row in rows] if options is None else options
    config = "[families]\n"
    for family, role, kernel in options:
        config += (
            f"[[families.{json.dumps(family)}.roles.{json.dumps(role)}.options]]\n"
            f"kernel = {json.dumps(kernel)}\n"
        )
    (tmp_path / "deepinfer").mkdir()
    (tmp_path / "deepinfer/kernels.toml").write_text(config)
    for relative, source in ({A_FILE: _function()} if sources is None else sources).items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    return tmp_path


def _refuses(registry, root, diagnostic, **kwargs):
    errors, _, counts = registry.check(root=root, **kwargs)
    assert any(diagnostic in error for error in errors), errors
    return errors, counts


def test_registry_real_tree_has_no_errors(registry):
    errors, _, counts = registry.check()
    assert errors == []
    assert counts["rows"] > 0


def test_registry_real_map_matches_distinct_toml_options_and_cli_count():
    config = tomllib.loads((ROOT / "deepinfer/kernels.toml").read_text())
    options = {
        (family, role, option["kernel"])
        for family, body in config["families"].items()
        for role, spec in body.get("roles", {}).items()
        for option in spec.get("options", [])
    }
    # This oracle does not use the checker's table or TOML readers.
    section = (ROOT / "docs/kernel-test-map.md").read_text().split("## Role rows\n", 1)[1].split("\n## ", 1)[0]
    lines = [line for line in section.splitlines() if line.startswith("|")][2:]
    rows = [tuple(cell.strip().strip("`").strip() for cell in line.strip("|").split("|")[:3]) for line in lines]
    assert len(rows) == len(set(rows))
    assert set(rows) == options
    result = subprocess.run([sys.executable, str(SCRIPT)], cwd=ROOT, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    summary = result.stdout.splitlines()[-1]
    assert re.fullmatch(
        rf"kernel test map: {len(options)} option rows, \d+ covered, \d+ pending, \d+ gap; "
        r"\d+ numerics test functions; 0 errors",
        summary,
    ), summary


@pytest.mark.parametrize("same_file", [False, True], ids=["two-files", "one-file"])
def test_registry_duplicate_function_names_are_refused(registry, tmp_path, same_file):
    sources = {A_FILE: _function()}
    if same_file:
        sources[A_FILE] += _function()
    else:
        sources["tests/server/kernels/test_outside_numerics.py"] = _function()
    root = _tree(tmp_path, sources=sources)
    _refuses(registry, root, "(a) duplicate test function test_synthetic_alpha")


@pytest.mark.parametrize(
    ("status", "exists", "final", "worker", "diagnostic"),
    [
        ("covered", False, False, None, "which does not exist"),
        ("gap: package unavailable", True, False, None, "marked 'gap: package unavailable'"),
        ("pending", True, False, None, "still pending"),
        ("pending", False, True, None, "pending"),
        ("pending", True, True, "OPT-A", "pending"),
        ("pending", False, True, "OPT-A", "pending"),
    ],
)
def test_registry_status_conflicts_are_refused(registry, tmp_path, status, exists, final, worker, diagnostic):
    root = _tree(tmp_path, rows=[(*A_ROW[:-1], status)], sources={A_FILE: _function()} if exists else {})
    _refuses(registry, root, diagnostic, final=final, worker=worker)


@pytest.mark.parametrize("status", ["pending", "gap: no callable implementation"])
def test_registry_absent_pending_or_gap_rows_are_allowed_by_default(registry, tmp_path, status):
    root = _tree(tmp_path, rows=[(*A_ROW[:-1], status)], sources={})
    errors, _, counts = registry.check(root=root)
    assert errors == []
    assert counts["pending" if status == "pending" else "gap"] == 1


@pytest.mark.parametrize("status", ["gap:", "unknown", ""])
def test_registry_invalid_status_is_refused(registry, tmp_path, status):
    root = _tree(tmp_path, rows=[(*A_ROW[:-1], status)], sources={})
    _refuses(registry, root, "status must be")


@pytest.mark.parametrize("worker", [None, "OPT-A", "OPT-B", "OPT-X"])
def test_registry_worker_covers_only_its_own_existing_pending_rows(registry, tmp_path, worker):
    rows = [(*row[:-1], "pending") for row in [A_ROW, B_ROW]]
    root = _tree(tmp_path, rows=rows, sources={A_FILE: _function(), B_FILE: _function(B_ROW)})
    errors, _, counts = registry.check(root=root, worker=worker)
    expected_covered = int(worker in {"OPT-A", "OPT-B"})
    assert counts["covered"] == expected_covered
    assert counts["pending"] == 2 - expected_covered
    assert len(errors) == 2 - expected_covered
    for row in rows:
        assert any(row[4] in error for error in errors) == (row[5] != worker)


def test_registry_worker_pending_without_function_stays_pending(registry, tmp_path):
    root = _tree(tmp_path, rows=[(*A_ROW[:-1], "pending")], sources={})
    errors, _, counts = registry.check(root=root, worker="OPT-A")
    assert errors == []
    assert counts["covered"] == 0
    assert counts["pending"] == 1


def test_registry_missing_kernel_role_marker_is_refused(registry, tmp_path):
    root = _tree(tmp_path, sources={A_FILE: _function(decorators="")})
    _refuses(registry, root, "(c)")


def test_registry_marker_for_another_bucket_is_refused(registry, tmp_path):
    rows = [A_ROW, (*B_ROW[:-1], "pending")]
    root = _tree(tmp_path, rows=rows, sources={A_FILE: _function(decorators="@pytest.mark.kernel_role('family', 'role', 'beta')")})
    _refuses(registry, root, "not the OPT-A row naming this test")


def test_registry_marker_for_another_function_in_own_bucket_is_refused(registry, tmp_path):
    other = ("family", "other_role", "alpha", A_FILE, "test_synthetic_other", "OPT-A", "pending")
    root = _tree(tmp_path, rows=[A_ROW, other], sources={A_FILE: _function(decorators="@pytest.mark.kernel_role('family', 'other_role', 'alpha')")})
    _refuses(registry, root, "not the OPT-A row naming this test")


@pytest.mark.parametrize(
    "decorators",
    [
        "@pytest.mark.kernel_role(family, role, alpha)",
        "@pytest.mark.kernel_role('family', 'role', 7)",
        "@pytest.mark.kernel_role('family', 'role')",
        "@pytest.mark.kernel_role('family', 'role', 'alpha', 'extra')",
        "@pytest.mark.kernel_role(family='family', role='role', kernel='alpha')",
        "@pytest.mark.kernel_role('family', 'role', 'alpha', **{})",
        "@pytest.mark.kernel_role(*('family', 'role', 'alpha'))",
        "@pytest.mark.kernel_role(f'family', 'role', 'alpha')",
        "@pytest.mark.kernel_role('family', 'role', 'alpha')\n@pytest.mark.kernel_role('family', 'role', 'alpha')",
        "@other.mark.kernel_role('family', 'role', 'alpha')",
        "@pytest.kernel_role('family', 'role', 'alpha')",
        "@pytest.mark.kernel_role",
        "@marker_variable",
    ],
    ids=["variables-match-map", "non-string", "too-few", "too-many", "keywords", "keyword-unpack", "arg-unpack", "f-string", "duplicate", "wrong-root", "wrong-namespace", "not-called", "marker-variable"],
)
def test_registry_nonliteral_or_malformed_markers_are_refused(registry, tmp_path, decorators):
    root = _tree(tmp_path, sources={A_FILE: _function(decorators=decorators)})
    _refuses(registry, root, "(c)")


@pytest.mark.parametrize("source", ["", "def test_synthetic_unlisted():\n    pass\n"], ids=["empty", "with-test"])
def test_registry_unlisted_numerics_file_is_refused(registry, tmp_path, source):
    root = _tree(tmp_path, sources={A_FILE: _function(), "tests/server/kernels/numerics/test_unlisted.py": source})
    _refuses(registry, root, "(d) tests/server/kernels/numerics/test_unlisted.py is not listed")


@pytest.mark.parametrize("scope", ["module", "class", "nested-class", "async"])
def test_registry_unlisted_collected_function_is_refused(registry, tmp_path, scope):
    extra = _function(("family", "role", "alpha", A_FILE, "test_synthetic_unlisted"), asynchronous=scope == "async")
    if scope == "class":
        extra = "class TestExtra:\n" + textwrap.indent(extra, "    ")
    elif scope == "nested-class":
        extra = "class TestOuter:\n    class TestExtra:\n" + textwrap.indent(extra, "        ")
    root = _tree(tmp_path, sources={A_FILE: _function() + "\n" + extra})
    _refuses(registry, root, f"(d) {A_FILE}::test_synthetic_unlisted is not listed")


def test_registry_row_outside_owner_glob_is_refused(registry, tmp_path):
    row = (*A_ROW[:3], B_FILE, *A_ROW[4:])
    root = _tree(tmp_path, rows=[row], sources={B_FILE: _function(row)})
    _refuses(registry, root, "outside OPT-A's glob")


@pytest.mark.parametrize("scope", ["module", "class", "nested-class", "async"])
def test_registry_collected_test_scopes_are_recognized_without_import(registry, tmp_path, scope):
    source = _function(asynchronous=scope == "async")
    if scope == "class":
        source = "class TestBucket:\n" + textwrap.indent(source, "    ")
    elif scope == "nested-class":
        source = "class TestOuter:\n    class TestBucket:\n" + textwrap.indent(source, "        ")
    source = "raise RuntimeError('The checker must not import test files')\n" + source
    root = _tree(tmp_path, sources={A_FILE: source})
    errors, _, counts = registry.check(root=root)
    assert errors == []
    assert counts["covered"] == counts["test_functions"] == 1


@pytest.mark.parametrize("scope", ["class", "two-classes", "nested-class", "async"])
def test_registry_duplicate_methods_and_async_definitions_are_refused(registry, tmp_path, scope):
    source = _function(asynchronous=scope == "async")
    if scope == "class":
        source = "class TestBucket:\n" + textwrap.indent(source + source, "    ")
    elif scope == "two-classes":
        source = "class TestOne:\n" + textwrap.indent(source, "    ") + "class TestTwo:\n" + textwrap.indent(source, "    ")
    elif scope == "nested-class":
        source = "class TestOuter:\n    class TestBucket:\n" + textwrap.indent(source + source, "        ")
    else:
        source += source
    root = _tree(tmp_path, sources={A_FILE: source})
    _refuses(registry, root, "(a) duplicate test function test_synthetic_alpha")


def test_registry_parametrized_function_is_one_definition(registry, tmp_path):
    source = "@pytest.mark.parametrize('case', [0, 1, 2])\n" + _function()
    root = _tree(tmp_path, sources={A_FILE: source})
    errors, _, counts = registry.check(root=root)
    assert errors == []
    assert counts["covered"] == counts["test_functions"] == 1


def test_registry_duplicate_parametrized_definitions_are_refused(registry, tmp_path):
    source = "@pytest.mark.parametrize('case', [0, 1, 2])\n" + _function()
    root = _tree(tmp_path, sources={A_FILE: source + source})
    _refuses(registry, root, "(a) duplicate test function test_synthetic_alpha")


def test_registry_spaces_inside_backticks_are_normalized(registry, tmp_path):
    root = _tree(tmp_path, padded=True)
    errors, _, counts = registry.check(root=root)
    assert errors == []
    assert counts["covered"] == 1


def test_registry_cell_trimming_preserves_inline_code_in_prose(registry):
    assert registry.cells("| `  family  ` | decode half of `family/role/kernel` |") == [
        "family",
        "decode half of `family/role/kernel`",
    ]
    prose = "`moe_topk_gate` stage of `deepseek_v4_1/gate/bf16_gemm_nt+moe_topk_gate`"
    assert registry.cells(f"| {prose} |") == [prose]


def test_registry_indented_map_tables_are_recognized(registry, tmp_path):
    root = _tree(tmp_path)
    path = root / "docs/kernel-test-map.md"
    path.write_text(textwrap.indent(path.read_text(), "  "))
    errors, _, counts = registry.check(root=root)
    assert errors == []
    assert counts["covered"] == 1


@pytest.mark.parametrize("defect", ["duplicate", "missing", "extra"])
def test_registry_map_must_equal_distinct_toml_options(registry, tmp_path, defect):
    rows, options = [A_ROW], [A_ROW[:3]]
    if defect == "duplicate":
        rows.append(A_ROW)
        diagnostic = "option listed twice"
    elif defect == "missing":
        options.append(B_ROW[:3])
        diagnostic = "kernels.toml option has no row"
    else:
        rows.append((*B_ROW[:-1], "pending"))
        diagnostic = "row is not a kernels.toml option"
    root = _tree(tmp_path, rows=rows, options=options)
    _refuses(registry, root, diagnostic)


def test_registry_repeated_toml_option_counts_once(registry, tmp_path):
    root = _tree(tmp_path, options=[A_ROW[:3], A_ROW[:3]])
    errors, _, counts = registry.check(root=root)
    assert errors == []
    assert registry.toml_options(root / "deepinfer/kernels.toml") == {A_ROW[:3]}
    assert counts["rows"] == 1


def test_registry_listed_extra_function_is_accepted(registry, tmp_path):
    relative = "tests/server/kernels/numerics/test_legacy.py"
    extra = (relative, "test_synthetic_legacy", "legacy helper")
    root = _tree(tmp_path, extras=[extra], sources={A_FILE: _function(), relative: "def test_synthetic_legacy():\n    pass\n"})
    errors, _, counts = registry.check(root=root)
    assert errors == []
    assert counts["test_functions"] == 2


def test_registry_missing_listed_extra_function_is_refused(registry, tmp_path):
    extra = ("tests/server/kernels/numerics/test_legacy.py", "test_synthetic_legacy", "legacy helper")
    root = _tree(tmp_path, extras=[extra])
    _refuses(registry, root, "(d) map lists tests/server/kernels/numerics/test_legacy.py::test_synthetic_legacy, which does not exist")


@pytest.fixture
def report_harness(tmp_path):
    """Exercise the full report shell with recorded results, without importing CUDA tests."""
    rows = [
        ("family", "attention", "torch", "test_legacy.py", "test_prefill", "legacy", "covered"),
        ("family", "attention", "other", "test_legacy.py", "test_prefill", "legacy", "covered"),
        ("family", "gate", "gemm+topk", "test_legacy.py", "test_gate", "legacy", "covered"),
        ("family", "gate", "other_gate", "test_legacy.py", "test_gate", "legacy", "covered"),
        ("family", "worker", "worker_kernel", "test_worker.py", "test_worker", "OPT-A", "covered"),
        ("family", "worker2", "worker_kernel", "test_worker.py", "test_worker2", "OPT-A", "covered"),
        ("family", "skip", "a", "test_skip.py", "test_skip", "legacy", "covered"),
        ("family", "skip", "b", "test_skip.py", "test_skip", "legacy", "covered"),
        ("family", "absent", "pending", "test_absent.py", "test_absent", "OPT-B", "pending"),
        ("family", "gap", "missing", "test_gap.py", "test_gap", "OPT-C", "gap: no package"),
    ]
    extras = [
        ("test_legacy.py", "test_decode", "second stage of `family/attention/torch`"),
        ("test_legacy.py", "test_topk", "`topk` stage of `family/gate/gemm+topk`"),
        ("test_obsolete.py", "test_obsolete", "no longer in toml"),
    ]
    root = _tree(tmp_path, rows=rows, extras=extras, sources={})
    (root / "scripts").mkdir()
    for filename in ("check_test_uniqueness.py", "kernel-numerics-report.sh"):
        shutil.copy2(ROOT / "scripts" / filename, root / "scripts" / filename)

    records = []

    def add(function, row, kernel, **fields):
        records.append({
            "test": f"tests/server/kernels/numerics/test_synthetic.py::TestCases::{function}",
            "row": row,
            "kernel": kernel,
            "device": "fake CPU fixture",
            **fields,
        })

    add("test_prefill[ids::x[y]]", "misleading_label", "torch", result="pass", observed=0.2, tolerance=1.0)
    add("test_prefill[ids::x[y]]", "misleading_label", "torch", result="fail", observed=0.3, tolerance=1.0)
    add("test_decode", "attention.decode", "torch", result="pass", observed=0.1, tolerance=1.0)
    add("test_gate", "gate.gemm", "gemm", result="skip", reason="missing | package\ntry later")
    add("test_topk", "gate.topk", "topk", result="pass", observed=0.0, tolerance=1.0)
    add("test_worker", "same_label", "worker_kernel", result="pass", observed=0.1, tolerance=1.0)
    add("test_worker2", "same_label", "worker_kernel", result="pass", observed=0.2, tolerance=1.0)
    add("test_skip[a|b]", "skipped", "-", result="skip", reason="no torch")
    add("test_obsolete", "obsolete", "old", result="skip", reason="old option")
    (root / "records.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))

    # A space in the override also checks the shell quotes the selected interpreter.
    wrapper = root / "fake interpreter"
    wrapper.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
        import json
        import os
        import shutil
        import sys

        with open(os.environ['WRAPPER_LOG'], 'a') as log:
            log.write(json.dumps(sys.argv[1:]) + '\\n')
        if sys.argv[1:3] == ['-m', 'pytest']:
            shutil.copyfile(os.environ['RECORDS'], os.environ['KERNEL_NUMERICS_OUT'])
            print('pytest sentinel', file=sys.stderr)
            sys.exit(int(os.environ['PYTEST_STATUS']))
        os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
        """))
    wrapper.chmod(0o755)
    env = {
        **os.environ,
        "PYTHON": str(wrapper),
        "WRAPPER_LOG": str(root / "calls.jsonl"),
        "RECORDS": str(root / "records.jsonl"),
    }

    def run(pytest_status=0):
        return subprocess.run(
            ["bash", str(root / "scripts/kernel-numerics-report.sh")],
            env={**env, "PYTEST_STATUS": str(pytest_status)},
            capture_output=True,
            text=True,
            check=False,
        )

    return root, run


def test_registry_report_joins_results_by_function_and_lists_unrun_rows(report_harness):
    root, run = report_harness
    result = run()
    assert result.returncode == 0, result.stderr
    output = result.stdout
    assert "owner | map status" in output
    assert (
        "| misleading_label[ids::x[y]] | `torch` | family/attention/torch | legacy | covered | "
        "1.0e+00 | 3.00e-01 | 0.30 | fail | fake CPU fixture |"
    ) in output
    assert "| attention.decode | `torch` | family/attention/torch | legacy | covered" in output
    assert "| gate.gemm | `gemm` | family/gate/gemm+topk | legacy | covered" in output
    assert "| gate.topk | `topk` | family/gate/gemm+topk | legacy | covered" in output
    assert r"missing \| package try later" in output
    assert "| same_label | `worker_kernel` | family/worker/worker_kernel | OPT-A | covered" in output
    assert "| same_label | `worker_kernel` | family/worker2/worker_kernel | OPT-A | covered" in output
    assert output.count("skip (setup): no torch") == 2
    for kernel in ("a", "b"):
        assert rf"| skipped[a\|b] | `-` | family/skip/{kernel} | legacy | covered" in output
    assert "| obsolete | `old` | - | legacy | not a role row" in output

    not_run = output.split("Map rows with no recorded result in this run (not run):", 1)[1].split("Map gaps", 1)[0]
    assert not_run.count("| not run |") == 4, not_run
    for kernel in ("other", "other_gate", "pending", "missing"):
        assert f"`{kernel}`" in not_run
    assert "| OPT-B | pending | not run |" in not_run
    assert "| OPT-C | gap: no package | not run |" in not_run
    assert "| family | gap | `missing` | OPT-C | no package |" in output
    assert result.stderr == "pytest sentinel\n"
    calls = [json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()]
    assert len(calls) == 2
    assert calls[0][:2] == ["-m", "pytest"]
    assert "tests/server/kernels/numerics" in calls[0]
    assert calls[1][0] == "-"


@pytest.mark.parametrize(
    ("pytest_status", "broken_map", "expected_status"),
    [(7, False, 7), (0, True, 1), (7, True, 7)],
    ids=["pytest-failure", "render-failure", "pytest-failure-takes-precedence"],
)
def test_registry_report_propagates_failures(report_harness, pytest_status, broken_map, expected_status):
    root, run = report_harness
    if broken_map:
        (root / "docs/kernel-test-map.md").write_text("# Missing role rows table\n")
    result = run(pytest_status)
    assert result.returncode == expected_status, result.stderr
    assert "pytest sentinel" in result.stderr
    if broken_map:
        assert "KeyError: 'Role rows'" in result.stderr
