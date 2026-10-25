"""docs/openapi.yaml and the code describe the same API."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from superinfer.engine.types import FinishReason
from superinfer.server import protocol
from superinfer.server.app import route_table

SPEC = yaml.safe_load((Path(__file__).parents[2] / "docs" / "openapi.yaml").read_text())
SCHEMAS = SPEC["components"]["schemas"]


def test_route_table_matches_openapi(client):
    documented = {(method.upper(), path) for path, ops in SPEC["paths"].items() for method in ops}
    assert set(route_table(client.app)) == documented
    assert len(documented) == 8


def _fields(model: type[BaseModel]) -> set[str]:
    return {f.alias or name for name, f in model.model_fields.items()}


@pytest.mark.parametrize(
    "schema,model",
    [
        ("ChatCompletionRequest", protocol.ChatCompletionRequest),
        ("ChatCompletionResponse", protocol.ChatCompletionResponse),
        ("ChatCompletionChunk", protocol.ChatCompletionChunk),
        ("CompletionRequest", protocol.CompletionRequest),
        ("CompletionResponse", protocol.CompletionResponse),
        ("GenerateRequest", protocol.GenerateRequest),
        ("NativeSampling", protocol.NativeSampling),
        ("GenerateResponse", protocol.GenerateResponse),
        ("GenerateChunk", protocol.GenerateChunk),
        ("DisaggregationParams", protocol.DisaggregationParams),
        ("SpeculationParams", protocol.SpeculationParams),
        ("SpeculationStats", protocol.SpeculationStats),
        ("Usage", protocol.Usage),
        ("ErrorBody", protocol.ErrorBody),
        ("AbortResponse", protocol.AbortResponse),
        ("FlushCacheResponse", protocol.FlushCacheResponse),
        ("HealthResponse", protocol.HealthResponse),
        ("ServerInfo", protocol.ServerInfo),
    ],
)
def test_schema_fields_match_models(schema, model):
    assert set(SCHEMAS[schema]["properties"]) == _fields(model)
    required = {f.alias or n for n, f in model.model_fields.items() if f.is_required()}
    assert set(SCHEMAS[schema].get("required", [])) == required


def test_finish_reasons_match_engine_enum():
    assert set(SCHEMAS["NativeFinishReason"]["enum"]) == {r.value for r in FinishReason}
