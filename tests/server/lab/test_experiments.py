"""The published pre-registration must agree with runnable configs, not copied estimates."""

from __future__ import annotations

import io
from dataclasses import replace

import pytest

from lab import check_experiments as C
from lab.config import ConfigError


@pytest.fixture(scope="module")
def generated():
    return C.generated_table()


def documents(tmp_path, table):
    paths = tmp_path / "experiments.md", tmp_path / "report.md"
    for path in paths:
        path.write_text(f"# Pre-registration\n\n{C.START}\n{table}\n{C.END}\n")
    return paths


def test_published_rows_costs_and_report_match_the_estimator():
    output = C.check(C.DOCUMENT, C.REPORT)
    assert output[-1] == f"SELF-CHECK {len(C.CONFIGS)}/{len(C.CONFIGS)} rows agree"


def test_self_check_executes_every_documented_dry_run(tmp_path, generated):
    doc, report = documents(tmp_path, generated)
    output = C.check(doc, report, dry_run=True, allow_dirty=True)
    assert sum("dry-run exit 0" in line for line in output) == len(C.CONFIGS)


@pytest.mark.parametrize("mutation,message", [
    ("cost", "documented .* != estimator"),
    ("missing-row", "experiment rows"),
    ("duplicate", "duplicate config"),
    ("total", "documented total"),
    ("metadata", "metadata differs"),
    ("report", "report table/total differs"),
])
def test_stale_or_incomplete_tables_fail(tmp_path, generated, mutation, message):
    doc, report = documents(tmp_path, generated)
    lines = generated.splitlines()
    if mutation == "cost":
        cells = lines[2].split("|")
        cells[-2] = " 999.9 "
        lines[2] = "|".join(cells)
    elif mutation == "missing-row":
        lines.pop(2)
    elif mutation == "duplicate":
        lines[3] = lines[2]
    elif mutation == "total":
        lines[-1] = "Estimated total: **0.0 GPU-minutes** (0.00 GPU-hours)."
    elif mutation == "metadata":
        lines[2] = lines[2].replace("| M1 |", "| invented |", 1)
    elif mutation == "report":
        C.write_table(report, generated + "\nstale text")
    if mutation != "report":
        C.write_table(doc, "\n".join(lines))
    with pytest.raises(ValueError, match=message):
        C.check(doc, report)


def test_missing_config_and_empty_document_cannot_pass(tmp_path):
    with pytest.raises(ConfigError, match="missing.yaml"):
        C.priced_row(tmp_path / "missing.yaml")
    doc, report = documents(tmp_path, "")
    out = io.StringIO()
    assert C.main(["--document", str(doc), "--report", str(report)], stdout=out) == 1
    assert out.getvalue().startswith("SELF-CHECK FAILED:")


def test_copying_another_experiment_into_a_required_path_is_rejected(monkeypatch):
    path = C.REPO / "lab/configs/m2_attention.yaml"
    wrong = replace(C.load(path), experiment_id="M1")
    monkeypatch.setattr(C, "load", lambda path: wrong)
    with pytest.raises(ValueError, match="required registration"):
        C.priced_row(path)


def test_rows_outside_the_generated_block_cannot_be_ignored(tmp_path, generated):
    doc, report = documents(tmp_path, generated)
    doc.write_text(doc.read_text() + generated.splitlines()[2] + "\n")
    with pytest.raises(ValueError, match="outside the generated block"):
        C.check(doc, report)


def test_write_regenerates_both_tables_without_replacing_surrounding_text(tmp_path, generated):
    doc, report = documents(tmp_path, "stale")
    out = io.StringIO()
    assert C.main(["--write", "--document", str(doc), "--report", str(report)], stdout=out) == 0
    assert all(C.block(path.read_text()) == generated for path in (doc, report))
    assert doc.read_text().startswith("# Pre-registration\n")
