"""G2: the plan speaks W4A8. The dtype policy is stated once (deepseek_v4_1, above DTYPE_BYTES); these tests hold the
builder, the map and the device's byte count to it.

- the release config plans "w4a8" by default, and a config without the release quantization plans "bf16";
- W4A8_STORAGE is exactly the set of plan weights the release map keeps packed, in the same formats;
- under "w4a8" the plan's param_bytes are the bytes the device holds (within 0.1%), not the 1.1 TB widening;
- map_parameters maps the release against a "w4a8" plan with no dtype error, and refuses it against a "bf16" one
  by name.
"""

from __future__ import annotations

import copy

import pytest

from superinfer.mpk.builders import deepseek_v4_1 as b41
from superinfer.mpk.builders import packed, weights
from superinfer.mpk.builders.deepseek_v4_1 import W4A8_STORAGE, build_v41_graph


@pytest.fixture(scope="module")
def release():
    return weights.release_index()


@pytest.mark.portable
def test_the_release_quantization_plans_w4a8_and_anything_else_bf16(release) -> None:
    cfg = release.config
    assert b41.releases_packed(cfg) and build_v41_graph(cfg, seq_len=8, max_new=8).weights == "w4a8"
    bare = copy.deepcopy(cfg)
    del bare["quantization_config"]
    assert build_v41_graph(bare, seq_len=8, max_new=8).weights == "bf16"
    other = copy.deepcopy(cfg)
    other["quantization_config"]["weight_block_size"] = [128, 128]  # DeepGEMM's blocks: not the release's
    assert not b41.releases_packed(other)
    with pytest.raises(ValueError, match="weight formats"):
        build_v41_graph(cfg, seq_len=8, max_new=8, weights="int4")
    plan = build_v41_graph(cfg, seq_len=8, max_new=8)
    assert plan.dtype == "bf16" and {op.weight_format for op in plan.ops} == {"w4a8"}


@pytest.mark.portable
@pytest.mark.parametrize("mtp", [False, True])
def test_w4a8_storage_is_what_the_release_map_keeps_packed(release, mtp) -> None:
    plan = build_v41_graph(release.config, seq_len=2048, max_new=256, include_mtp=mtp)
    pmap = weights.map_parameters(release, plan)
    kept = {pmap.entries[name][1]: record.fmt for name, record in pmap.packed.items()}
    assert kept == {key: fmt for key, (fmt, _) in W4A8_STORAGE.items()}
    assert weights._PLAN_DTYPE["w4a8"] - weights._PLAN_DTYPE["bf16"] == {
        d for d, fmt in packed.CODE_DTYPES.items() if fmt in kept.values()} - {"U8"}


def test_w4a8_param_bytes_are_the_device_bytes_not_the_widening(release) -> None:
    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes

    w4a8 = build_v41_graph(release.config, seq_len=2048, max_new=256)
    bf16 = build_v41_graph(release.config, seq_len=2048, max_new=256, weights="bf16")
    held = device_weight_bytes(w4a8, weights.map_parameters(release, w4a8))
    assert abs(w4a8.param_bytes - held) < 1e-3 * held, (w4a8.param_bytes, held)
    assert round(w4a8.param_bytes / 2**30, 2) == 277.89 and round(bf16.param_bytes / 1e9, 2) == 1103.08
    assert w4a8.param_bytes > b41.H200_HBM_BYTES  # the whole model still does not fit one card: G3's subset


@pytest.mark.portable
def test_the_release_maps_against_w4a8_and_is_refused_by_name_against_bf16(release) -> None:
    w4a8 = build_v41_graph(release.config, seq_len=2048, max_new=256)
    pmap = weights.map_parameters(release, w4a8)
    assert pmap.unmapped_ops == [] and len(pmap.packed) == 46408
    bf16 = build_v41_graph(release.config, seq_len=2048, max_new=256, weights="bf16")
    with pytest.raises(weights.DtypeMismatchError) as refused:
        weights.map_parameters(release, bf16)
    message = str(refused.value)
    assert "layers.0.attn.wq_a.weight is F8_E4M3" in message and "weights='w4a8'" in message and "\n" not in message
    assert weights.map_parameters(release, bf16, packed_weights=True).packed  # an explicit request still packs
