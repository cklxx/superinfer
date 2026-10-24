from __future__ import annotations

import sys
from pathlib import Path

# The console-script pytest entry point does not add this uninstalled source tree.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
from fastapi.testclient import TestClient

from superinfer.engine.stub import StubEngine
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.server.app import create_app

MODEL = "stub-model"


@pytest.fixture
def engine() -> StubEngine:
    return StubEngine(model_id=MODEL, max_model_len=64)


@pytest.fixture
def client(engine: StubEngine):
    app = create_app(engine, ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))
    with TestClient(app) as c:  # runs the lifespan: engine.start() / shutdown()
        yield c


def pytest_configure(config):
    config.addinivalue_line("markers", "seam: integration requiring another group's frozen interface implementation")
