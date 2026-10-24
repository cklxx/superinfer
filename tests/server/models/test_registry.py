from __future__ import annotations

import json
from pathlib import Path

import pytest

from superinfer.models.registry import MODEL_SPECS, ModelFamily, StateKind, resolve_family, spec_for

FIXTURES = Path(__file__).with_name("fixtures")


@pytest.mark.parametrize("family", list(ModelFamily))
def test_checkpoint_family(family):
    config = json.loads((FIXTURES / family.value / "config.json").read_text())
    assert resolve_family(config) is spec_for(family)


@pytest.mark.parametrize("architectures", [None, [], "KimiK3ForConditionalGeneration", ["unknown"], [None], [42], [{}]])
def test_invalid_architecture_names_supported_ones(architectures):
    with pytest.raises(ValueError) as exc:
        resolve_family({"architectures": architectures})
    for spec in MODEL_SPECS.values():
        for architecture in spec.hf_architectures:
            assert architecture in str(exc.value)


def test_missing_architecture_is_not_guessed_from_model_type():
    with pytest.raises(ValueError, match="supported architectures"):
        resolve_family({"model_type": "kimi_k3"})


def test_only_first_architecture_selects_family():
    with pytest.raises(ValueError):
        resolve_family({"architectures": ["unknown", "KimiK3ForConditionalGeneration"]})
    assert resolve_family({"architectures": ["KimiK3ForConditionalGeneration", "unknown"]}).family == ModelFamily.KIMI_K3


@pytest.mark.parametrize("family", [ModelFamily.GLM_5_3, ModelFamily.KIMI_K3])
def test_recurrent_tail_leaves_a_token_for_logits(family):
    spec = spec_for(family)
    assert spec.state == StateKind.RECURRENT
    assert spec.prefix_tail_margin == 1
    # A dispatch key must not promise a runnable GPU port before H200 validation.
    assert spec.engine_architecture is None
