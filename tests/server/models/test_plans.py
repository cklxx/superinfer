from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from superinfer.models.ports import glm53, kimi_k3
from tests.server.models.helpers import config_for


@pytest.mark.parametrize("module,family", [(glm53, "glm_5_3"), (kimi_k3, "kimi_k3")])
@pytest.mark.parametrize("defect", ["missing", "overlap", "duplicate", "out_of_range", "wrong_base", "bool", "dense", "rope"])
def test_rejects_corrupt_layer_partitions(module, family, defect):
    config = config_for(family)
    text = config["text_config"]
    schedule = text["linear_attn_config"]
    if defect == "missing":
        schedule["kda_layers"].pop()
    elif defect == "overlap":
        schedule["full_attn_layers"].append(schedule["kda_layers"][0])
    elif defect == "duplicate":
        schedule["kda_layers"].append(schedule["kda_layers"][0])
    elif defect == "out_of_range":
        schedule["kda_layers"][0] = 999
    elif defect == "wrong_base":
        offset = 1 if family == "glm_5_3" else -1
        for key in ("kda_layers", "full_attn_layers"):
            schedule[key] = [i + offset for i in schedule[key]]
    elif defect == "bool":
        schedule["kda_layers"][0] = True
    elif defect == "dense":
        text["first_k_dense_replace"] = text["num_hidden_layers"] + 1
    elif defect == "rope":
        text["mla_use_nope"] = False
    with pytest.raises(ValueError):
        module.build_plan(config)


@pytest.mark.parametrize("module,family", [(glm53, "glm_5_3"), (kimi_k3, "kimi_k3")])
def test_text_only_config_and_immutable_snapshot(module, family):
    config = config_for(family)
    text_only = {**config["text_config"], "architectures": config["architectures"]}
    plan = module.build_plan(text_only)
    assert plan == module.build_plan(config)
    config["text_config"]["linear_attn_config"]["kda_layers"].clear()
    assert plan.layers[0].index == 0
    assert plan.kda_layers[0] == 0
    with pytest.raises(FrozenInstanceError):
        plan.layers[0].index = 1


@pytest.mark.parametrize("module,family", [(glm53, "kimi_k3"), (kimi_k3, "glm_5_3")])
def test_rejects_other_family(module, family):
    with pytest.raises(ValueError, match="requires"):
        module.build_plan(config_for(family))
