"""V4.1-on-MPK tests: CPU by default; `@pytest.mark.gpu` tests run only on a device.

Two rules, enforced here so no test file has to remember them:

1. A `gpu`-marked test runs only with SUPERINFER_RUN_GPU=1 and a CUDA device; otherwise it is skipped with a
   reason that starts with "needs a device". The node commands that run them live in docs/mpk-v41-run.md.
2. Every skip under tests/mpk must say "needs a device". A skip for any other reason (a missing CPU dependency,
   a missing file) is reported as a failure, so a CPU check can never disappear behind a skip.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

DEVICE_SKIP = "needs a device"

# The console-script pytest entry point does not add this uninstalled source tree.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _device_present() -> bool:
    if os.environ.get("SUPERINFER_RUN_GPU") != "1":
        return False
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def pytest_collection_modifyitems(config, items):
    if _device_present():
        return
    skip = pytest.mark.skip(reason=f"{DEVICE_SKIP}: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)")
    here = Path(__file__).resolve().parent
    for item in items:
        if here in Path(str(item.fspath)).resolve().parents and item.get_closest_marker("gpu"):
            item.add_marker(skip)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if not report.skipped or hasattr(report, "wasxfail"):
        return
    reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
    if DEVICE_SKIP not in reason:
        report.outcome = "failed"
        report.longrepr = f"tests/mpk skip without '{DEVICE_SKIP}' in its reason: {reason}"


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    report = outcome.get_result()
    if report.skipped:  # a module-level skip / importorskip
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        if DEVICE_SKIP not in reason:
            report.outcome = "failed"
            report.longrepr = f"tests/mpk module skip without '{DEVICE_SKIP}' in its reason: {reason}"
