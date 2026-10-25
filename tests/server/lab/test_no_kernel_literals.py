"""Guard: lab tests derive kernel names from the kernel table, never spell them.

A spelled name goes stale the moment `deepinfer/kernels.toml` reorders or adds an option (SM90 attention
gaining FlashInfer, `absorb_einsum` leaving torch); `_support.profile_options` gives the current one.
"""

from __future__ import annotations

import re
from pathlib import Path

from ._support import kernel_names

LAB_TESTS = sorted(Path(__file__).parent.glob("*.py"))


def _pattern() -> re.Pattern[str]:
    names = sorted(kernel_names(), key=len, reverse=True)  # longest first: a probe name contains its kernel's
    return re.compile(r"(?<![\w.])(?:" + "|".join(map(re.escape, names)) + r")(?![\w])")


def test_lab_tests_contain_no_hard_coded_kernel_name():
    pattern = _pattern()
    hits = [f"{path.name}:{n}: {m.group(0)}" for path in LAB_TESTS
            for n, line in enumerate(path.read_text().splitlines(), 1) for m in pattern.finditer(line)]
    assert not hits, "derive these from the profile (tests/server/lab/_support.py), do not spell them:\n" + "\n".join(hits)


def test_the_guard_sees_a_spelled_kernel_name():
    pattern = _pattern()
    for name in kernel_names():
        assert pattern.search(f'assert k.kernel == "{name}"'), name
    assert not pattern.search('rule = "fp8_gemm_correct"')  # a rule name is not a kernel name
