"""CPU checks of the boundary between a MoE plan and a Mirage graph builder."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from third_party.mirage_mpk.builders.v41_moe import MoEOp, MoEPlan, build_moe_block, register_moe_plan


@pytest.fixture
def registration_plan() -> MoEPlan:
    return build_moe_block(
        dict(
            hidden_size=128,
            num_hidden_layers=1,
            n_dense_layers=0,
            n_routed_experts=16,
            num_experts_per_tok=3,
            moe_intermediate_size=64,
            n_shared_experts=2,
            scoring_func="sigmoid",
            norm_topk_prob=True,
            topk_method="noaux_tc",
            routed_scaling_factor=1.5,
        ),
        tokens=17,
        dtype="bf16",
    )


class RecordingBuilder:
    def __init__(self) -> None:
        self.graphs = []
        self.events = []

    def new_graph(self, grid: tuple[int, int, int], block: tuple[int, int, int]) -> SimpleNamespace:
        graph = SimpleNamespace(grid=grid, block=block, bindings=[])
        graph.new_input = lambda *args: graph.bindings.append(args)
        self.graphs.append(graph)
        return graph

    def customized(self, operands: list[object], graph: SimpleNamespace) -> None:
        graph.operands = operands
        self.events.append(("customized", graph))

    def register_task(self, graph: SimpleNamespace, task: str, params: list[int]) -> None:
        self.events.append(("native", graph, task, params))

    def register_helper(self, graph: SimpleNamespace, op: MoEOp) -> None:
        self.events.append(("helper", graph, op))

    def register(self, plan: MoEPlan, buffers: dict[str, object]) -> tuple[SimpleNamespace, ...]:
        return register_moe_plan(
            plan,
            buffers,
            kn_graph=self,
            new_threadblock_graph=self.new_graph,
            register_helper=self.register_helper,
        )


def _buffers(plan: MoEPlan) -> dict[str, object]:
    # Opaque, distinct objects stand in for real DTensors; identity matters.
    return {tensor.name: object() for tensor in plan.tensors if not tensor.alias_of}


def test_registers_native_tasks_in_order_with_operand_partitions(registration_plan: MoEPlan) -> None:
    builder = RecordingBuilder()
    buffers = _buffers(registration_plan)
    graphs = builder.register(registration_plan, buffers)
    assert graphs == tuple(builder.graphs)
    assert len(graphs) == 22  # Two chunks, eleven real tasks per chunk.
    registrations = builder.events[1::2]
    assert [event[0] for event in builder.events[::2]] == ["customized"] * 22
    assert all(before[1] is after[1] for before, after in zip(builder.events[::2], registrations, strict=True))
    assert [(event[0], event[2] if event[0] == "native" else event[2].kind) for event in registrations] == [
        ("native", "linear_swapAB_hopper"),
        ("helper", "gate"),
        ("helper", "topk"),
        ("helper", "permute"),
        ("native", "moe_w13_linear_sm90"),
        ("helper", "expert_swiglu"),
        ("native", "moe_w2_linear_sm90"),
        ("native", "linear_swapAB_hopper"),
        ("helper", "shared_swiglu"),
        ("native", "linear_swapAB_hopper"),
        ("native", "moe_mul_sum_add_sm100"),
    ] * 2
    for event in registrations:
        if event[0] == "native":
            assert event[3] == ([1] if event[2] == "moe_mul_sum_add_sm100" else [])
    router, grouped = graphs[0], graphs[4]
    assert (router.grid, router.block) == ((1, 1, 1), (256, 1, 1))
    assert [binding[1:] for binding in router.bindings] == [((-1, -1, -1), 1, True), ((0, -1, -1), 1, True), ((1, -1, -1), -1, True)]
    assert [binding[1:] for binding in grouped.bindings] == [
        ((-1, -1, -1), 1, True),
        ((-1, 1, -1), 2, True),
        ((-1, -1, -1), -1, True),
        ((-1, -1, -1), -1, True),
        ((-1, 2, -1), -1, True),
    ]
    for graph in graphs:
        assert all(binding[0] is operand for binding, operand in zip(graph.bindings, graph.operands, strict=True))
    first_router = registration_plan.ops[0]
    assert all(operand is buffers[name] for operand, name in zip(router.operands, first_router.inputs + first_router.outputs, strict=True))


def test_helper_callback_receives_original_op_and_bound_graph(registration_plan: MoEPlan) -> None:
    builder = RecordingBuilder()
    buffers = _buffers(registration_plan)
    builder.register(registration_plan, buffers)
    helpers = [event for event in builder.events if event[0] == "helper"]
    assert len(helpers) == 10
    for _, graph, op in helpers:
        assert any(op is original for original in registration_plan.ops)
        assert op.kernel.source.endswith("v41_moe_tasks.cuh")
        assert all(operand is buffers[name] for operand, name in zip(graph.operands, op.inputs + op.outputs, strict=True))
        assert (graph.grid, graph.block) == (op.grid, op.block)
    topk = next(event[2] for event in helpers if event[2].kind == "topk")
    assert topk.parameters["correction_bias"] is True
    assert (topk.parameters["k"], topk.parameters["normalize"], topk.parameters["scale"]) == (3, True, 1.5)


@pytest.mark.parametrize("explicit_alias", [False, True])
def test_unpermute_reuses_grouped_output_identity_without_creating_task(registration_plan: MoEPlan, explicit_alias: bool) -> None:
    builder = RecordingBuilder()
    buffers = _buffers(registration_plan)
    aliases = [tensor for tensor in registration_plan.tensors if tensor.alias_of]
    if explicit_alias:
        buffers.update({tensor.name: buffers[tensor.alias_of] for tensor in aliases})
    original = buffers.copy()
    graphs = builder.register(registration_plan, buffers)
    assert buffers == original  # Registration must not add aliases to caller storage.
    for down_graph, combine_graph, alias in zip(graphs[6::11], graphs[10::11], aliases, strict=True):
        assert down_graph.operands[-1] is combine_graph.operands[0] is buffers[alias.alias_of]
        assert down_graph.bindings[-1][0] is combine_graph.bindings[0][0]


def test_missing_late_buffer_fails_before_any_graph_mutation(registration_plan: MoEPlan) -> None:
    builder = RecordingBuilder()
    buffers = _buffers(registration_plan)
    missing = next(reversed(buffers))
    del buffers[missing]
    with pytest.raises(ValueError, match="missing plan tensors") as error:
        builder.register(registration_plan, buffers)
    assert missing in str(error.value)
    assert builder.graphs == builder.events == []


def test_conflicting_late_alias_fails_before_any_graph_mutation(registration_plan: MoEPlan) -> None:
    builder = RecordingBuilder()
    buffers = _buffers(registration_plan)
    alias = next(tensor for tensor in reversed(registration_plan.tensors) if tensor.alias_of)
    buffers[alias.name] = object()
    with pytest.raises(ValueError, match="must share DTensor") as error:
        builder.register(registration_plan, buffers)
    assert alias.name in str(error.value)
    assert builder.graphs == builder.events == []
