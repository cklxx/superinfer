from __future__ import annotations

import pytest

from ._fixture import make_env, record, was_recorded


@pytest.fixture
def env(monkeypatch):
    return make_env(monkeypatch)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Skips raised before a test names its row (no torch, no CUDA) still reach the report."""
    report = (yield).get_result()
    if report.skipped and not was_recorded(item.nodeid):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        record(item.originalname.removeprefix("test_"), "-", result="skip", reason=reason.removeprefix("Skipped: "), device="-")
