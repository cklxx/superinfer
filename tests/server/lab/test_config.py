from __future__ import annotations

import pytest

from lab.config import ConfigError, load, resolve_kernels
from superinfer.bench import kernels as K
from superinfer.bench import shapes as S

from ._support import SHIPPED, config_dict, write_config

# The sm90-gaps §3 rows the brief requires, and the bench step each is run by.
REQUIRED = {"M1": "m1", "M2": "m2", "M3": "m3", "M7": "m7"}


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.stem)
def test_every_shipped_config_loads_and_resolves(path):
    experiment = load(path)
    assert experiment.name == path.stem
    assert experiment.points() and experiment.rules
    kernels = resolve_kernels(experiment)
    assert set(experiment.roles_under_test) <= kernels.keys()


def test_required_experiments_are_shipped_with_the_bench_steps():
    by_id = {load(p).experiment_id: load(p) for p in SHIPPED}
    assert REQUIRED.keys() <= by_id.keys()
    for experiment_id, step in REQUIRED.items():
        assert by_id[experiment_id].kind == "kernel" and by_id[experiment_id].step == step


@pytest.mark.parametrize("experiment_id,step", REQUIRED.items())
def test_threshold_rules_match_the_bench_acceptance_table(experiment_id, step):
    """Drift: the lab's acceptance rule is the one the boot plan cites (superinfer/bench/kernels.py)."""
    experiment = next(load(p) for p in SHIPPED if load(p).experiment_id == experiment_id)
    gated = [r for r in experiment.rules if r.threshold is not None]
    t = K.THRESHOLDS[step]
    assert [(r.metric, r.op, r.threshold) for r in gated] == [(t.metric, t.op, t.value)]
    assert experiment.cost.budget_gpu_minutes == t.gpu_minutes
    assert {"max": "<=", "min": ">="}[gated[0].aggregate] == t.op  # worst case over cases, as `verdict` takes it


def test_sweeps_are_the_sm90_gaps_grids():
    m1, m2, m3, m7 = (load(p) for p in sorted(SHIPPED) if p.stem in ("m1_gemm", "m2_attention", "m3_indexer", "m7_low_m"))
    assert m1.sweep["batch_sizes"] == S.GEMM_M and m7.sweep["batch_sizes"] == S.LOW_M
    assert m2.sweep == {"context_lengths": (8192, 131072), "batch_sizes": (1, 32, 128)}
    assert m3.sweep == {"context_lengths": (8192, 131072), "batch_sizes": (1, 32)}
    cfg = S.load_config(m1.model_config.parent)
    assert set(m1.sweep["shapes"]) == {s.name for s in S.gemm_shapes(cfg)}
    assert set(m7.sweep["shapes"]) == {s.name for s in S.low_m_shapes(cfg)}


def test_grid_order_and_measurements(tmp_path):
    m2 = load(write_config(tmp_path, "m2_attention", seeds=[0, 1]))
    assert m2.points()[:2] == [{"context": 8192, "batch": 1}, {"context": 8192, "batch": 32}]
    assert [m[:3] for m in m2.measurements()][-1] == (11, 1, 5)
    serve = load(write_config(tmp_path, "s3_serve"))
    assert [m[4] for m in serve.measurements()] == [0, 1, 2, 3, 4]


def test_kernels_come_from_the_sm90_profile():
    kernels = resolve_kernels(load(next(p for p in SHIPPED if p.stem == "m2_attention")))
    assert kernels["attention"].kernel == "torch_sparse_attention" and kernels["attention"].fallback
    assert kernels["absorb_einsum"].kernel == "fp8_einsum_bf16_out" and not kernels["absorb_einsum"].fallback
    assert kernels["moe"].kernel == "m_grouped_fp8_fp4_gemm_nt_contiguous" and not kernels["moe"].fallback
    assert kernels["decode_index"].options == ("fp8_fp4_paged_mqa_logits", "torch_candidate_mqa_logits")


def test_override_picks_another_option(tmp_path):
    path = write_config(tmp_path, "m2_attention", kernel_overrides={"decode_index": "torch_candidate_mqa_logits"})
    k = resolve_kernels(load(path))["decode_index"]
    assert (k.kernel, k.overridden, k.fallback) == ("torch_candidate_mqa_logits", True, True)


def test_bf16_precision_changes_the_moe_kernel(tmp_path):
    path = write_config(tmp_path, "m1_gemm", precision={"expert_dtype": "bf16"})
    assert resolve_kernels(load(path))["moe"].kernel == "m_grouped_bf16_gemm_nt_contiguous"


@pytest.mark.parametrize("changes,message", [
    ({"surprise": 1}, "surprise: unknown key"),
    ({"kind": "train"}, "kind"),
    ({"step": "m9"}, "step"),
    ({"repetitions": None}, "repetitions: required"),
    ({"repetitions": True}, "expected a number"),
    ({"seeds": []}, "seeds"),
    ({"kernel_overrides": {"attention": "flash_mla"}}, "not an option here"),
    ({"kernel_overrides": {"warp_drive": "x"}}, "unknown roles"),
    ({"call_facts": {"moe": {"within_nvl": True}, "decode_index": {"page_size": 64}}}, "candidates: required"),
    ({"call_facts": {"moe": {"within_nvl": True, "color": 1}}}, "not facts of this role"),
    ({"roles_under_test": ["nope"]}, "unknown roles"),
    ({"platform": "sm42"}, "Unsupported platform"),
    ({"precision": {"expert_dtype": "fp4"}}, "fp4"),
    ({"decision_rules": []}, "at least one rule"),
    ({"sweep": {"shapes": ["attn.q_b_proj"], "batch_sizes": [1], "context_lengths": [1]}}, "context_lengths: unknown key"),
])
def test_bad_configs_are_refused_at_load(tmp_path, changes, message):
    with pytest.raises(ConfigError, match=message):
        load(write_config(tmp_path, "m1_gemm", **changes))


def test_bad_rule_fields(tmp_path):
    rules = config_dict("m1_gemm")["decision_rules"]
    for bad, message in (({"aggregate": "mode"}, "aggregate"), ({"better": "sideways"}, "better"),
                         ({"min_effect": 2}, "min_effect"), ({"typo": 1}, "typo: unknown key")):
        with pytest.raises(ConfigError, match=message):
            load(write_config(tmp_path, "m1_gemm", decision_rules=[rules[0] | bad]))
    with pytest.raises(ConfigError, match="unique"):
        load(write_config(tmp_path, "m1_gemm", decision_rules=[rules[0], rules[0]]))


def test_serve_load_is_one_request_at_a_time(tmp_path):
    sweep = config_dict("s3_serve")["sweep"] | {"batch_sizes": [4]}
    with pytest.raises(ConfigError, match="one request at a time"):
        load(write_config(tmp_path, "s3_serve", sweep=sweep))


def test_model_override_points_at_a_checkpoint_dir(tmp_path):
    experiment = load(SHIPPED[0], model_config=tmp_path)
    assert experiment.model_config == tmp_path / "config.json"


def test_config_hash_is_stable_and_sensitive(tmp_path):
    a = load(write_config(tmp_path, "m3_indexer"))
    assert a.sha256 == load(write_config(tmp_path, "m3_indexer")).sha256
    assert a.sha256 != load(write_config(tmp_path, "m3_indexer", repetitions=31)).sha256
