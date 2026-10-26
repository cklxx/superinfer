"""The declared per-process TP capability reaches real sharding and runtime validation without a device."""

import pytest

from superinfer.mpk.adapters.mirage import BINDER, wire
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.bind import _refuse_world, bind_runtime
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph


def test_tp_capability_requires_an_explicit_process_rank() -> None:
    assert BINDER.runs_tp_world is True
    assert BINDER.requires_tp_rank is True
    for rank in range(8):
        _refuse_world(BINDER, 8, rank)
    with pytest.raises(RuntimeError, match="cut in one process"):
        _refuse_world(BINDER, 8)


@pytest.mark.parametrize("rank", [-1, 8])
def test_tp_rank_bounds_are_checked_before_adapter_availability(rank: int) -> None:
    with pytest.raises(ValueError, match=r"rank .* must be in \[0, 8\)"):
        bind_runtime(None, device="mirage", max_batch_size=1, max_model_len=4, world=8, rank=rank)


def test_tp_binder_reaches_the_real_rank_runtime_engram_guard() -> None:
    index = weights.release_index()
    plan = build_v41_graph(index.config, seq_len=1, max_new=2)
    pmap = weights.map_parameters(index, plan)
    # The full release still refuses Engram, before importing torch or allocating a device tensor.
    with pytest.raises(wire.WiringError, match="Engram refused"):
        BINDER.bind(plan, index=0, max_batch_size=1, max_model_len=3, weights=pmap,
                    config=index.config, world=8, rank=7)
    with pytest.raises(ValueError, match="needs a rank"):
        BINDER.bind(plan, index=0, max_batch_size=1, max_model_len=3, weights=pmap,
                    config=index.config, world=8)
