from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from superinfer.kernels.table import probe_rows

ROOT = Path(__file__).resolve().parents[3]
SUMMARY_DOCS = (
    "docs/kernels.md", "docs/okr.md", "docs/readiness-to-boot.md", "docs/reports/arch-page.md",
    "docs/vocabulary.md",
)


def run_probe(*arguments):
    return subprocess.run(
        [sys.executable, "-m", "superinfer.kernels.probe", *arguments],
        cwd=ROOT, text=True, capture_output=True, timeout=30,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""},
    )


def test_probe_cli_reports_kernel_and_role_outputs_without_a_device():
    result = run_probe("--platform", "sm90", "--json")
    assert (result.returncode, result.stderr) == (0, "")
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    kernels = [row for row in rows if "role" not in row]
    roles = [row for row in rows if "role" in row]
    assert {(row["model_family"], row["kernel"]) for row in kernels} == {
        (row.family, row.key) for row in probe_rows()
    }
    assert all(row["status"] == "no_device" and row["device_capability"] is None for row in kernels)
    assert roles
    assert all(row["platform"] == "sm90" and row["usable"] is None for row in roles)
    assert all(isinstance(row["facts"], dict) and isinstance(row["alternatives"], list) for row in roles)
    assert all(row["kernel"] is None or isinstance(row["kernel"], str) for row in roles)


def test_probe_cli_refuses_invalid_platforms_and_required_native_fallbacks():
    invalid = run_probe("--platform", "sm89")
    assert invalid.returncode == 2
    assert "invalid choice" in invalid.stderr and "sm89" in invalid.stderr

    required = run_probe("--platform", "sm90", "--require-role-table", "--json")
    *lines, summary = required.stdout.splitlines()
    roles = [row for line in lines if "role" in (row := json.loads(line))]
    native_fallbacks = [
        row for row in roles if row["model_family"] == "deepseek_v4_1" and row["last_resort_torch"]
    ]
    assert native_fallbacks
    assert required.returncode == 1 and required.stderr == ""
    assert all(f'{row["model_family"]}/{row["role"]}[' in summary for row in native_fallbacks)


def test_docs_quote_the_probe_summary():
    result = run_probe("--json")
    summary = run_probe("--summary")
    assert result.returncode == summary.returncode == 0
    assert result.stderr == summary.stderr == ""
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    families = Counter(row["model_family"] for row in rows if "role" not in row)
    counts = {"kernel": sum(families.values()), "role": sum("role" in row for row in rows)}
    printed = re.fullmatch(r"(\d+) kernel rows \+ (\d+) role rows\n", summary.stdout)
    assert printed and tuple(map(int, printed.groups())) == (counts["kernel"], counts["role"])

    for document in SUMMARY_DOCS:
        text = (ROOT / document).read_text()
        quoted = re.findall(r"\b(\d+) (kernel|role) rows\b", text)
        assert quoted, f"{document}: no probe totals to compare"
        for number, kind in quoted:
            assert int(number) == counts[kind], f"{document}: stale {kind} total {number}"
        for split in re.findall(r"kernel rows (\d+(?: \+ \d+)+)", text):
            assert tuple(map(int, split.split(" + "))) == tuple(families.values()), document
        for mpk_count in re.findall(r"kernel rows 含 MPK (\d+) 行", text):
            assert int(mpk_count) == families["mpk"], document
