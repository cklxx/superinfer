"""Task 4 of docs/reports/8card-design.md: the CPU adapter runs the (8, 8, 8) cut as 8 in-process ranks.

Each rank runtime holds only its slices of the checkpoint; the group sums the partial stream at every allreduce
(rank 0 first) and gathers the slotted argmax. Against one CPU runtime holding the whole plan:
- logits rows are bit-identical, prefill and every decode step, on two synthetics: the tiny BF16 one (one head and
  one o_group per rank, 2 of 16 experts) and the release layout (FP8 32x32 blocks, FP4 experts) at widths whose cuts
  fall on scale-block edges;
- the token the slotted argmax returns is the single runtime's greedy token;
- a token routed to none of rank 3's experts completes, and is still bit-identical.
"""

from __future__ import annotations

import pytest
import torch

from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.adapters.cpu import runtime as cpu
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

WORLD = 8
MAX_LEN = 64
STEPS = 6
SYNTHETICS = {
    # tiny: 8 heads, 8 o_groups, 16 experts, 128 shared columns
    "tiny": dict(layers=4, experts=16, tiny=True, widths={"o_groups": 8}),
    # the release layout, packed: shared columns 256 / 8 = 32, one FP8 block per rank
    "packed": dict(layers=3, experts=16, tiny=True, quant="packed", widths={"o_groups": 8, "moe_intermediate_size": 256}),
}


def _bind(root, world):
    index = weights.open_checkpoint(root)
    plan = build_v41_graph(index.config, seq_len=8, max_new=MAX_LEN - 8)
    pmap = weights.map_parameters(index, plan, packed_weights=True)
    kw = dict(config=index.config, max_batch_size=1, max_model_len=MAX_LEN, weights=pmap)
    rt = cpu.CPURuntime(plan, **kw) if world == 1 else cpu.CPUGroupRuntime(plan, world=world, **kw)
    load_checkpoint(str(root), rt.load_weight)
    return rt


@pytest.fixture(scope="module", params=sorted(SYNTHETICS))
def pair(request, tmp_path_factory):
    root = weights.write_synthetic(tmp_path_factory.mktemp(request.param) / "DeepSeek-V4.1-Flash", seed=3,
                                   **SYNTHETICS[request.param])
    return request.param, _bind(root, 1), _bind(root, WORLD)


def _rows(rt, prompt, steps=STEPS):
    rows = [rt.prefill(0, list(prompt))]
    for i in range(steps):
        rows.append(rt.decode([0], [int(rows[-1].argmax())], [len(prompt) + i])[0])
    rt.free(0)
    return rows


def test_eight_ranks_reproduce_one_bit_for_bit(pair):
    name, single, group = pair
    for prompt in ([1, 2, 3, 4, 5], [9000, 17, 4242]):
        want, got = _rows(single, prompt), _rows(group, prompt)
        assert len(want) == len(got) == STEPS + 1
        for i, (a, b) in enumerate(zip(want, got)):
            assert a.shape == b.shape == (single.vocab,)
            assert torch.equal(a.view(torch.int32), b.view(torch.int32)), (name, prompt, i, (a - b).abs().max())
        # the slotted argmax's token is the single runtime's greedy token, step for step
        assert group.last_tokens[-(STEPS + 1):] == [int(r.argmax()) for r in want]
    layers = SYNTHETICS[name]["layers"]
    assert group.metrics()["world"] == WORLD
    assert len(group.ranks[3].plan.ops) == len(single.plan.ops) + 2 * layers + 1  # an allreduce per sublayer, argmax


def test_a_token_with_no_expert_on_rank_3_completes(pair, monkeypatch):
    _, single, group = pair
    local: list[tuple[int, int, int]] = []  # (rank, layer, selected experts it holds)
    inner = cpu._KERNELS["moe_w13_linear_sm90"]

    def counted(rt, op, env, slot, position):
        lo, hi = rt.experts
        chosen = cpu._selected_experts(env, rt.cfg["num_experts_per_tok"])
        local.append((rt.tp.rank if rt.tp else -1, op.layer, int(((chosen >= lo) & (chosen < hi)).sum())))
        return inner(rt, op, env, slot, position)

    monkeypatch.setitem(cpu._KERNELS, "moe_w13_linear_sm90", counted)
    generator = torch.Generator().manual_seed(0)
    for _ in range(20):
        token = int(torch.randint(0, single.vocab, (1,), generator=generator))
        local.clear()
        got = group.prefill(0, [token])
        group.free(0)
        if any(rank == 3 and n == 0 for rank, _, n in local):
            break
    else:
        pytest.fail("no seeded token left rank 3 without a selected expert in 20 draws")
    want = single.prefill(0, [token])
    single.free(0)
    assert torch.equal(want, got)
