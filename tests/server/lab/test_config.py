from __future__ import annotations

import pytest

from lab.config import ConfigError, load, resolve_kernels
from superinfer.bench import kernels as K
from superinfer.bench import shapes as S

from ._support import SHIPPED, build_capabilities, config_dict, foreign_option, profile_options, shipped, write_config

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
    m1, m2, m3, m7 = (load(shipped(stem)) for stem in ("m1_gemm", "m2_attention", "m3_indexer", "m7_low_m"))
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


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.stem)
def test_kernels_come_from_the_profile(path):
    """Every role resolves to the profile's first option for the config's facts; fallback means no probe."""
    experiment = load(path)
    kernels = resolve_kernels(experiment)
    from deepinfer.platform import build_profile  # here, not at collection: adapter tests assert it is unimported

    profile = build_profile(experiment.platform, experiment.family, expert_dtype=experiment.expert_dtype)
    assert kernels.keys() == {role for role, _, _ in profile.kernels.roles}
    for role, k in kernels.items():
        options = profile_options(experiment, role)
        assert k.options == tuple(o.kernel for o in options)
        assert (k.kernel, k.probe, k.fallback, k.overridden) == (options[0].kernel, options[0].probe, options[0].probe is None, False)


def test_build_capabilities_change_the_resolved_kernel():
    """The engine builds its profile from the detected capabilities; given the same set, so does the lab."""
    experiment = load(shipped("m2_attention"))
    static, built = resolve_kernels(experiment), resolve_kernels(experiment, build_capabilities())
    changed = {role for role in static if static[role].kernel != built[role].kernel}
    assert changed, "no build capability changes a role on this platform; the test needs another platform"
    for role in changed:
        options = profile_options(experiment, role, build_capabilities())
        assert built[role].kernel == options[0].kernel and built[role].fallback == (options[0].probe is None)
        assert static[role].kernel in built[role].options  # the build capability adds an option ahead of it


def test_override_picks_another_option(tmp_path):
    experiment = load(shipped("m2_attention"))
    default, *_, other = profile_options(experiment, "decode_index")
    assert other.kernel != default.kernel
    path = write_config(tmp_path, "m2_attention", kernel_overrides={"decode_index": other.kernel})
    k = resolve_kernels(load(path))["decode_index"]
    assert (k.kernel, k.overridden, k.fallback) == (other.kernel, True, other.probe is None)


def test_bf16_precision_changes_the_moe_kernel(tmp_path):
    bf16 = load(write_config(tmp_path, "m1_gemm", precision={"expert_dtype": "bf16"}))
    fp8 = load(shipped("m1_gemm"))
    assert resolve_kernels(bf16)["moe"].kernel == profile_options(bf16, "moe")[0].kernel
    assert resolve_kernels(bf16)["moe"].kernel != resolve_kernels(fp8)["moe"].kernel


@pytest.mark.parametrize("changes,message", [
    ({"surprise": 1}, "surprise: unknown key"),
    ({"kind": "train"}, "kind"),
    ({"step": "m9"}, "step"),
    ({"repetitions": None}, "repetitions: required"),
    ({"repetitions": True}, "expected a number"),
    ({"seeds": []}, "seeds"),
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


def test_override_outside_the_platform_is_refused(tmp_path):
    m1 = config_dict("m1_gemm")
    other = foreign_option(m1["model"]["family"], "attention", m1["platform"])
    with pytest.raises(ConfigError, match="not an option here"):
        load(write_config(tmp_path, "m1_gemm", kernel_overrides={"attention": other}))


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
    experiment = load(shipped("m1_gemm"), model_config=tmp_path)
    assert experiment.model_config == tmp_path / "config.json"


def test_config_hash_is_stable_and_sensitive(tmp_path):
    a = load(write_config(tmp_path, "m3_indexer"))
    assert a.sha256 == load(write_config(tmp_path, "m3_indexer")).sha256
    assert a.sha256 != load(write_config(tmp_path, "m3_indexer", repetitions=31)).sha256
