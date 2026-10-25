"""Kimi-K3 attention gaps are recorded in docs/reports/opt-tests-A.md.

The port supplies model plans and an injected runtime protocol, with no numerical
adapter for these options. Their external packages and vendor sources are absent;
there are deliberately no permanently skipping placeholder tests here.
"""

import pytest

pytestmark = pytest.mark.numerics
