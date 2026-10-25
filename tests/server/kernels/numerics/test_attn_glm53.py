"""GLM-5.3 attention gaps are recorded in docs/reports/opt-tests-A.md.

The port delegates KDA and sparse MLA to an unimplemented PortRuntime. None of
this family's five attention options has an engine adapter to test in this tree.
"""

import pytest

pytestmark = pytest.mark.numerics
