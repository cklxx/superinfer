import asyncio

import pytest

from superinfer.engine.stub import StubEngine
from superinfer.engine.types import EngineRole
from tests.server.engine_contract import check_engine


@pytest.mark.parametrize("role", list(EngineRole))
def test_stub_conformance(role):
    asyncio.run(check_engine(lambda: StubEngine(role=role, max_model_len=16)))
