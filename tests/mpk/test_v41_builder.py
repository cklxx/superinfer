"""V4.1 MPK builder: every expectation is computed from the checkpoint config, never a constant."""

from __future__ import annotations

import copy
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest

from superinfer.mpk.builders import deepseek_v4_1 as b41

pytestmark = pytest.mark.portable  # CR-MPKRT-2: needs no device runtime adapter

CONFIG = Path(__file__).resolve().parents[1] / "server/models/checkpoints/deepseek_v4_1/config.json"
SEQ_LEN, MAX_NEW = 2048, 256
TOKEN_PATH = ("attn_norm", "q_a_kv_proj", "q_a_norm", "q_b_proj", "attention", "attn_inverse_rope", "wv_group",
              "o_proj", "ffn_norm", "router_gate", "router_topk", "shared_w13", "shared_act", "shared_w2",
              "experts_w13", "experts_act", "experts_w2", "moe_combine")


@pytest.fixture(scope="module")
def raw() -> dict:
    return json.loads(CONFIG.read_text())


@pytest.fixture(scope="module")
def t(raw) -> dict:
    return raw["text_config"]


@pytest.fixture(scope="module")
def plan(raw) -> b41.GraphPlan:
    return b41.build_v41_graph(raw, seq_len=SEQ_LEN, max_new=MAX_NEW)


@pytest.fixture(scope="module")
def dense_plan(raw) -> b41.GraphPlan:
    return b41.build_v41_graph(raw, seq_len=SEQ_LEN, max_new=MAX_NEW, attention_impl=b41.dense_attention)


def _layer(plan: b41.GraphPlan, layer: int) -> dict[str, b41.PlanOp]:
    return {op.name: op for op in plan.ops if op.layer == layer}


def _check_cpu_plan(plan):
    assert dataclasses.is_dataclass(plan) and all(dataclasses.is_dataclass(op) for op in plan.ops)
    probe = ("import json; from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph; "
             f"plan = build_v41_graph(json.load(open({str(CONFIG)!r})), seq_len=8, max_new=8, include_mtp=True); "
             "print(json.dumps({'device': plan.device, 'include_mtp': plan.include_mtp}))")
    out = subprocess.run([sys.executable, "-c", probe], cwd=CONFIG.parents[5], capture_output=True, text=True,
                         check=True).stdout
    assert json.loads(out) == {"device": "cpu", "include_mtp": True}
    assert [op.index for op in plan.ops] == list(range(len(plan.ops)))
    assert plan.target_cc == 90 and plan.device == "cpu" and plan.dtype == "bf16" and plan.batch == 1


def _check_one_token_path_per_layer_in_order(dense_plan, t):
    plan = dense_plan
    assert plan.ops[0].name == "embedding" and plan.ops[0].layer is None
    layers = sorted({op.layer for op in plan.ops if op.layer is not None})
    assert layers == list(range(t["num_hidden_layers"]))
    for layer in layers:
        assert tuple(op.name for op in plan.ops if op.layer == layer) == TOKEN_PATH
    assert [op.name for op in plan.ops[-4:]] == ["final_norm", "lm_head", "argmax_partial", "argmax_reduce"]


def _check_shapes_come_from_the_config(dense_plan, t):
    plan = dense_plan
    heads, hd, kvh, h = t["num_attention_heads"], t["head_dim"], t["num_key_value_heads"], t["hidden_size"]
    ne, k, inter = t["n_routed_experts"], t["num_experts_per_tok"], t["moe_intermediate_size"]
    ops = _layer(plan, 0)
    assert ops["q_a_kv_proj"].weights["Wq.A|Wkv.A"] == (t["q_lora_rank"] + kvh * hd, h)
    assert ops["q_b_proj"].outputs["q"] == (1, heads * hd)
    assert ops["attention"].outputs["attn_out"] == (1, heads * hd)
    assert ops["attention"].buffers["k_cache"] == (SEQ_LEN + MAX_NEW, kvh, hd)
    assert ops["attention"].buffers["cos"] == (SEQ_LEN + MAX_NEW, t["qk_rope_head_dim"])
    assert ops["wv_group"].repeat == t["o_groups"]
    assert ops["wv_group"].weights["Wv.group"] == (t["o_lora_rank"], heads // t["o_groups"] * hd)
    assert ops["o_proj"].weights["out_proj"] == (h, t["o_groups"] * t["o_lora_rank"])
    assert ops["router_gate"].outputs["router_logits"] == (1, ne)
    assert ops["router_topk"].outputs["topk_weight"] == (1, k)
    assert ops["shared_w13"].weights["shared_experts.w13"] == (2 * t["n_shared_experts"] * inter, h)
    assert ops["experts_w13"].weights["experts.w13"] == (ne, 2 * inter, h)
    assert ops["experts_w2"].weights["experts.w2"] == (ne, h, inter)
    assert ops["experts_w2"].outputs["expert_out"] == (1, k, h)
    assert plan.ops[0].weights["embed_tokens"] == (t["vocab_size"], h)


def _check_v3_names_are_derived_and_say_from_what(plan, t):
    d = plan.derived
    assert d["qk_nope_head_dim"][0] == t["head_dim"] - t["qk_rope_head_dim"]
    assert d["v_head_dim"][0] == t["head_dim"] and d["kv_lora_rank"][0] == t["head_dim"]
    for key in ("qk_nope_head_dim", "v_head_dim", "kv_lora_rank", "first_k_dense_replace"):
        assert key not in t and d[key][1] != key  # derived, and the source says so
    assert d["first_k_dense_replace"][0] == 0


def _check_bytes_follow_the_config(plan, t):
    h, inter, ne, n = t["hidden_size"], t["moe_intermediate_size"], t["n_routed_experts"], t["num_hidden_layers"]
    by = {name: sum(op.param_bytes for op in plan.ops if op.name == name) for name in ("experts_w13", "experts_w2")}
    # under w4a8 (the release config's default) the FP4 experts take 0.5 + 1/32 bytes per value
    per = 0.5 + 1 / 32 if plan.weights == "w4a8" else 2
    assert by["experts_w13"] == round(n * ne * 2 * inter * h * per)
    assert by["experts_w2"] == round(n * ne * h * inter * per)
    assert plan.param_bytes == sum(op.param_bytes for op in plan.ops)
    assert plan.kv_cache_bytes == n * 2 * (SEQ_LEN + MAX_NEW) * t["num_key_value_heads"] * t["head_dim"] * 2
    assert plan.peak_activation_bytes == max(op.activation_bytes for op in plan.ops) > 0
    assert plan.ops[0].param_bytes == t["vocab_size"] * h * 2
    # The full checkpoint does not fit one H200 at BF16; the plan must say so, not hide it.
    assert plan.param_bytes > b41.H200_HBM_BYTES


def _check_changing_the_config_changes_the_plan(raw, t):
    cfg = copy.deepcopy(raw)
    tc = cfg["text_config"]
    tc["num_hidden_layers"] = t["num_hidden_layers"] // 4
    tc["n_routed_experts"] = t["n_routed_experts"] // 2
    tc["num_attention_heads"] = t["num_attention_heads"] // 2
    small = b41.build_v41_graph(cfg, seq_len=SEQ_LEN, max_new=MAX_NEW)
    assert len({op.layer for op in small.ops if op.layer is not None}) == tc["num_hidden_layers"]
    ops = _layer(small, 0)
    assert ops["experts_w13"].weights["experts.w13"][0] == tc["n_routed_experts"]
    assert ops["q_b_proj"].outputs["q"] == (1, tc["num_attention_heads"] * t["head_dim"])


def _check_dense_prefix_is_honoured_when_the_config_states_it(raw, t):
    cfg = copy.deepcopy(raw)
    cfg["text_config"]["first_k_dense_replace"] = 2
    cfg["text_config"]["intermediate_size"] = 2 * t["moe_intermediate_size"]
    plan = b41.build_v41_graph(cfg, seq_len=SEQ_LEN, max_new=MAX_NEW)
    for layer in range(t["num_hidden_layers"]):
        stages = {op.stage for op in plan.ops if op.layer == layer and op.name != "ffn_norm"}
        assert ("mlp" in stages) == (layer < 2) and ("moe" in stages) == (layer >= 2)
    assert _layer(plan, 0)["mlp_w13"].weights["mlp.w13"] == (2 * cfg["text_config"]["intermediate_size"],
                                                             t["hidden_size"])


def _check_mtp_is_off_by_default_and_uses_the_draft_expert_counts(raw, plan, t):
    assert not plan.include_mtp and not any(op.stage == "mtp" for op in plan.ops)
    mtp = b41.build_v41_graph(raw, seq_len=SEQ_LEN, max_new=MAX_NEW, include_mtp=True)
    n, k = t["num_hidden_layers"], t["num_nextn_predict_layers"]
    assert sorted({op.layer for op in mtp.ops if op.stage == "mtp"}) == list(range(n, n + k))
    ops = _layer(mtp, n)
    assert ops["experts_w13"].weights["experts.w13"][0] == t["dspark_n_routed_experts"]
    assert ops["router_topk"].outputs["topk_weight"] == (1, t["dspark_num_experts_per_tok"])
    assert mtp.kv_cache_bytes == plan.kv_cache_bytes * (n + k) // n


def _check_attention_extension_receives_and_emits_config_shapes(raw, t):
    def impl(spec: b41.AttentionSpec) -> list[b41.PlanOp]:
        assert (spec.num_heads, spec.num_kv_heads, spec.head_dim, spec.context) == (
            t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"], SEQ_LEN + MAX_NEW)
        return [b41.PlanOp("my_attention", "attn", None, inputs={"q": spec.q, "kv": spec.kv},
                           outputs={"attn_out": spec.attn_out}, blockers=("test double",),
                           notes=(f"attention spec layer={spec.layer}",))]

    plan = b41.build_v41_graph(raw, seq_len=SEQ_LEN, max_new=MAX_NEW, attention_impl=impl)
    assert plan.attention_impl.endswith("impl")
    assert [op.layer for op in plan.ops if op.name == "my_attention"] == list(range(t["num_hidden_layers"]))
    for layer in range(t["num_hidden_layers"]):
        ops = _layer(plan, layer)
        names = list(ops)
        assert names[names.index("q_b_proj") + 1] == "my_attention" and "attention" not in names, layer
        assert ops["my_attention"].outputs == {"attn_out": (1, t["num_attention_heads"] * t["head_dim"])}, layer
        assert ops["my_attention"].notes == (f"attention spec layer={layer}",), layer


def _check_every_missing_or_blocked_op_says_why(raw, plan):
    for p in (plan, b41.build_v41_graph(raw, seq_len=SEQ_LEN, max_new=MAX_NEW, include_mtp=True)):
        assert p.missing, "the SM90 runtime lacks the router top-k and combine tasks; the plan must show it"
        for op in p.missing + p.blocked:
            assert op.blockers and all(isinstance(why, str) and why for why in op.blockers)
        for op in p.ops:
            assert (op.kernel is None) == (op.task is None)
            assert op.kernel is None or op.kernel == op.task.register_name


def _check_batch_beyond_a_task_limit_is_blocked_not_hidden(raw):
    plan = b41.build_v41_graph(raw, batch=2, seq_len=SEQ_LEN, max_new=MAX_NEW)
    limited = [op for op in plan.ops if op.task and op.task.max_batch is not None and op.task.max_batch < 2]
    assert limited and all(any("asserts batch" in why for why in op.blockers) for op in limited)


def _check_cli_prints_the_plan(capsys, plan):
    assert b41.main(["--config", str(CONFIG), "--seq-len", str(SEQ_LEN), "--max-new", str(MAX_NEW),
                     "--print-plan"]) == 0
    out = capsys.readouterr().out
    assert f"ops: {len(plan.ops)}" in out and "missing SM90 tasks" in out and "DOES NOT FIT" in out
    for name in plan.kernels:
        assert name in out
    assert b41.main(["--config", str(CONFIG), "--seq-len", str(SEQ_LEN), "--max-new", str(MAX_NEW), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["kernels"] == plan.kernels


def _check_default_attention_is_the_v41index_sparse_path_per_layer(plan, raw, t):
    from superinfer.mpk.builders import v41_attention as v41

    assert plan.attention_impl.endswith("sparse_attention")
    shape = v41.V41AttentionShape.from_config(raw)
    heads, hd = t["num_attention_heads"], t["head_dim"]
    for layer in range(t["num_hidden_layers"]):
        rows = v41.sparse_mla_decode.plan(shape, layer=layer, batch=1, context_len=SEQ_LEN + MAX_NEW,
                                          page_size=b41.SPARSE_PAGE_SIZE)
        names = tuple(row["op"] for row in rows)
        index = tuple(n for n in names if n.startswith("index_"))
        # ahead of q_b_proj: the compressor and index keys on KV sources, the index query and indexer on index
        # sources; after it: the window store, the row gather, the split and the merge
        front = ("kv_compress_proj", "kv_compress", "index_k_proj", "index_k_store") if shape.is_kv_source(layer) else ()
        if shape.is_index_source(layer):
            front += ("index_q_proj", "index_weights_proj", "index_q_prep") + index
        assert bool(index) == shape.is_index_source(layer), layer
        q_b, i = TOKEN_PATH.index("q_b_proj"), TOKEN_PATH.index("attention")
        expected = (TOKEN_PATH[:q_b] + front + TOKEN_PATH[q_b:i] + ("swa_kv_store", "kv_gather")
                    + names[len(index):] + TOKEN_PATH[i + 1:])
        ops = [op for op in plan.ops if op.layer == layer]
        assert tuple(op.name for op in ops) == expected
        assert ops[i + len(front) + 1 + len(names) - len(index)].outputs == {"attn_out": (1, heads * hd)}
        planned = [op for op in ops if op.name in names]
        for op, row in zip(planned, rows, strict=True):
            assert op.name == row["op"] and op.kernel is None and row["kernel"] in op.blockers[0], op


def test_graph_plan_and_cli_contract(raw, t, plan, dense_plan, capsys):
    cases = (
        (_check_cpu_plan, (plan,)),
        (_check_one_token_path_per_layer_in_order, (dense_plan, t)),
        (_check_shapes_come_from_the_config, (dense_plan, t)),
        (_check_v3_names_are_derived_and_say_from_what, (plan, t)),
        (_check_bytes_follow_the_config, (plan, t)),
        (_check_changing_the_config_changes_the_plan, (raw, t)),
        (_check_dense_prefix_is_honoured_when_the_config_states_it, (raw, t)),
        (_check_mtp_is_off_by_default_and_uses_the_draft_expert_counts, (raw, plan, t)),
        (_check_attention_extension_receives_and_emits_config_shapes, (raw, t)),
        (_check_every_missing_or_blocked_op_says_why, (raw, plan)),
        (_check_batch_beyond_a_task_limit_is_blocked_not_hidden, (raw,)),
        (_check_cli_prints_the_plan, (capsys, plan)),
        (_check_default_attention_is_the_v41index_sparse_path_per_layer, (plan, raw, t)),
    )
    for check, args in cases:
        case = check.__name__.removeprefix("_check_")
        try:
            check(*args)
        except Exception as exc:
            raise AssertionError(f"{case}: {exc}") from exc


def test_graph_plan_rejects_invalid_inputs(raw):
    missing_dimension = copy.deepcopy(raw)
    del missing_dimension["text_config"]["o_lora_rank"]
    missing_dense_dimension = copy.deepcopy(raw)
    missing_dense_dimension["text_config"]["first_k_dense_replace"] = 2
    cases = (
        ("missing o_lora_rank", missing_dimension, {}, KeyError, "o_lora_rank"),
        ("dense prefix without intermediate_size", missing_dense_dimension, {}, KeyError, "intermediate_size"),
        ("unsupported dtype", raw, {"dtype": "fp8"}, ValueError, "dtype"),
        ("empty sequence", raw, {"seq_len": 0}, ValueError, "seq_len"),
        ("context exceeds maximum", raw, {"seq_len": raw["text_config"]["max_position_embeddings"], "max_new": 1},
         ValueError, "max_position_embeddings"),
    )
    for case, cfg, kwargs, error, message in cases:
        try:
            with pytest.raises(error, match=message):
                b41.build_v41_graph(cfg, **{"seq_len": SEQ_LEN, "max_new": MAX_NEW, **kwargs})
        except (Exception, pytest.fail.Exception) as exc:
            raise AssertionError(f"{case}: {exc}") from exc
