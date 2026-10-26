"""Explicit omissions and wired consumers cannot describe the same layer."""

import json
from dataclasses import replace

import pytest

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph, format_plan
from superinfer.mpk.builders.engram import build_engram_plan
from superinfer.mpk.builders.weights import FIXTURE_CONFIG
from superinfer.server.args import parse_args

pytestmark = pytest.mark.portable


def config():
    return json.loads(FIXTURE_CONFIG.read_text())


def test_explicit_layer_argument_reaches_the_plan():
    args = parse_args(["--engine", "mpk", "--model", str(FIXTURE_CONFIG.parent), "--drop-engram-layers", "1,14"])
    assert args.drop_engram_layers == (1, 14)
    plan = build_v41_graph(config(), seq_len=8, max_new=1, drop_engram_layers=args.drop_engram_layers)
    assert plan.dropped_engram_layers == (1, 14)
    wire.require_engram_support(plan)


@pytest.mark.parametrize("layers", ["", "1,,14", "-1,14", "1,1", "one"])
def test_invalid_layer_argument_is_refused(layers):
    with pytest.raises(SystemExit):
        parse_args(["--engine", "mpk", "--model", str(FIXTURE_CONFIG.parent), f"--drop-engram-layers={layers}"])


@pytest.mark.parametrize("layers", [(2,), (1, 1)])
def test_missing_or_repeated_layer_is_refused(layers):
    with pytest.raises(ValueError, match="distinct configured layers"):
        build_v41_graph(config(), seq_len=8, max_new=1, drop_engram_layers=layers)


def test_partial_drop_cannot_authorize_the_remaining_lookup():
    plan = build_v41_graph(config(), seq_len=8, max_new=1, drop_engram_layers=(1,))
    assert plan.dropped_engram_layers == (1,)
    assert "retained Engram layers 14 remain unsupported" in plan.unmodeled["engram_layer_ids"]
    with pytest.raises(wire.WiringError):
        wire.require_engram_support(plan)


@pytest.mark.parametrize("consumer", ["metadata", "engram_gather", "engram_projection", "engram_gate", "operand"])
def test_dropped_layer_with_a_wired_consumer_fails_print_serialization_and_wiring(consumer):
    cfg = config()
    subset = build_v41_graph(cfg, seq_len=8, max_new=1, drop_engram_layers=(1, 14))
    if consumer == "metadata":
        plan = replace(subset, engram_layer_ids=(1,))
    else:
        module = build_engram_plan(cfg, layer=1)
        op = next(op for op in module.ops if op.name == (consumer if consumer != "operand" else "engram_gather"))
        if consumer == "operand":
            op = replace(op, name="lookup_consumer", stage="decoder")
        plan = replace(subset, ops=[*subset.ops, op])
    with pytest.raises(ValueError, match="dropped Engram layers 1 still have a wired consumer"):
        format_plan(plan)
    with pytest.raises(ValueError, match="wired consumer"):
        plan.as_json()
    with pytest.raises(wire.WiringError, match="wired consumer"):
        wire.require_engram_support(plan)
