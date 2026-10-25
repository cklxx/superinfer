"""CPU routing and combine checks against an independent scalar NumPy oracle.

These tests establish reference math and the grouped-MoE routing metadata ABI;
they do not claim device execution or emulate BF16/FP8/FP4 rounding.
"""

from __future__ import annotations

import ctypes
import json
import math
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from third_party.mirage_mpk.builders.v41_moe import RoutingResult, combine_experts, route_tokens

ROOT = Path(__file__).resolve().parents[2]
FloatArray = NDArray[np.float32] | NDArray[np.float64]
COMBINE_CASES = [(1, 1, 5, 5, 0), (8, 3, 5, 9, 2), (16, 6, 7, 11, 3)]


@pytest.fixture(scope="module")
def host_helpers(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    """Execute scalar helper source on CPU; this is not CUDA validation."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("The CPU helper-source check requires a host C++ compiler")
    directory = tmp_path_factory.mktemp("v41-moe-host-helper")
    source = directory / "helpers.cpp"
    library = directory / "helpers.so"
    # The float combine template itself only uses pointers and thread builtins.
    # Shadow its unrelated CUDA dependency umbrella without changing or copying
    # the vendored implementation. This does not validate BF16 or CUDA codegen.
    common_header = directory / "tasks/common/common_header.cuh"
    common_header.parent.mkdir(parents=True)
    common_header.write_text("#pragma once\n")
    combine_wrappers = "".join(
        f'extern "C" void host_combine_{tokens}_{topk}_{width}_{stride}(\n'
        "    const float *input, const float *weights, const float *shared,\n"
        "    float *output, bool with_shared) {\n"
        f"  kernel::mul_sum_add_sm100_task_impl<float, {tokens}, {width}, {topk}, {stride}>(\n"
        "      input, weights, with_shared ? shared : nullptr, output);\n"
        "}\n"
        for tokens, topk, width, stride, _ in COMBINE_CASES
    )
    source.write_text(
        "#define __device__\n"
        "#define __forceinline__ inline\n"
        "struct HostDim { int x, y, z; };\n"
        "static constexpr HostDim threadIdx{0, 0, 0};\n"
        "static constexpr HostDim blockDim{1, 1, 1};\n"
        '#include "third_party/mirage_mpk/builders/v41_moe_tasks.cuh"\n'
        '#include "third_party/mirage_mpk/include/mirage/persistent_kernel/tasks/blackwell/mul_sum_add_sm100.cuh"\n'
        'extern "C" void host_permute(const int *indices, int *routing,\n'
        "                             int *mask, int *histogram,\n"
        "                             int tokens, int experts, int k) {\n"
        "  kernel::v41_permute(indices, routing, mask, histogram, tokens, experts, k);\n"
        "}\n"
        'extern "C" void host_gate(const float *logits, float *scores, int experts, int scoring) {\n'
        "  kernel::v41_gate(logits, scores, experts, scoring);\n"
        "}\n"
        'extern "C" void host_topk(const float *scores, const float *bias, int *indices,\n'
        "                          float *weights, int experts, int k, bool normalize, float scale) {\n"
        "  kernel::v41_topk(scores, bias, indices, weights, experts, k, normalize, scale);\n"
        "}\n"
        'extern "C" void host_topk_no_bias(const float *scores, int *indices, float *weights,\n'
        "                                  int experts, int k, bool normalize, float scale) {\n"
        "  kernel::v41_topk(scores, nullptr, indices, weights, experts, k, normalize, scale);\n"
        "}\n"
        'extern "C" void host_swiglu(const float *gate_up, float *output,\n'
        "                            int rows, int intermediate, float limit) {\n"
        "  kernel::v41_swiglu(gate_up, output, rows, intermediate, limit);\n"
        "}\n" + combine_wrappers
    )
    compiled = subprocess.run(
        [compiler, "-std=c++17", "-shared", "-fPIC", "-O2", "-I", str(directory), "-I", str(ROOT), str(source), "-o", str(library)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    loaded = ctypes.CDLL(str(library))
    integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    floating = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    loaded.host_permute.argtypes = [integer, integer, integer, integer, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    loaded.host_gate.argtypes = [floating, floating, ctypes.c_int, ctypes.c_int]
    loaded.host_topk.argtypes = [floating, floating, integer, floating, ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_float]
    loaded.host_topk_no_bias.argtypes = [floating, integer, floating, ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_float]
    loaded.host_swiglu.argtypes = [floating, floating, ctypes.c_int, ctypes.c_int, ctypes.c_float]
    for function in (loaded.host_permute, loaded.host_gate, loaded.host_topk, loaded.host_topk_no_bias, loaded.host_swiglu):
        function.restype = None
    for tokens, topk, width, stride, _ in COMBINE_CASES:
        function = getattr(loaded, f"host_combine_{tokens}_{topk}_{width}_{stride}")
        function.argtypes = [floating, floating, floating, floating, ctypes.c_bool]
        function.restype = None
    return loaded


def _config(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "hidden_size": 5,
        "num_hidden_layers": 2,
        "n_dense_layers": 0,
        "n_routed_experts": 7,
        "num_experts_per_tok": 3,
        "moe_intermediate_size": 9,
        "n_shared_experts": 1,
        "scoring_func": "sigmoid",
        "topk_method": "greedy",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
    }
    config.update(overrides)
    return config


def _oracle_route(
    x: FloatArray,
    router_weight: FloatArray,
    config: Mapping[str, Any],
    bias: FloatArray | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Use scalar dot products, Python sorting, and scalar stable gate math."""
    n_tokens, hidden_size = x.shape
    n_experts = config["n_routed_experts"]
    topk = config["num_experts_per_tok"]
    scores = np.empty((n_tokens, n_experts), dtype=np.float64)
    indices = np.empty((n_tokens, topk), dtype=np.int64)
    weights = np.empty((n_tokens, topk), dtype=np.float64)
    for token in range(n_tokens):
        logits = [math.fsum(float(x[token, h]) * float(router_weight[e, h]) for h in range(hidden_size)) for e in range(n_experts)]
        if config["scoring_func"] == "softmax":
            exponentials = [math.exp(value - max(logits)) for value in logits]
            denominator = math.fsum(exponentials)
            row = [value / denominator for value in exponentials]
        elif config["scoring_func"] == "sigmoid":
            row = [1 / (1 + math.exp(-value)) if value >= 0 else math.exp(value) / (1 + math.exp(value)) for value in logits]
        elif config["scoring_func"] == "sqrtsoftplus":
            row = [math.sqrt(max(value, 0) + math.log1p(math.exp(-abs(value)))) for value in logits]
        else:
            raise AssertionError("The oracle needs an explicit scoring rule")
        selection = [value + (0 if bias is None else float(bias[e])) for e, value in enumerate(row)]
        selected = sorted(range(n_experts), key=lambda expert: (-selection[expert], expert))[:topk]
        selected_weights = [row[expert] for expert in selected]
        if config["norm_topk_prob"]:
            denominator = math.fsum(selected_weights)
            selected_weights = [value / denominator for value in selected_weights]
        scale = config.get("routed_scaling_factor", 1.0)
        scores[token] = row
        indices[token] = selected
        weights[token] = [value * scale for value in selected_weights]
    return indices, weights, scores


def _oracle_combine(
    expert_outputs: FloatArray,
    weights: FloatArray,
    shared_output: FloatArray | None = None,
) -> NDArray[np.float64]:
    n_tokens, topk, hidden_size = expert_outputs.shape
    output = np.empty((n_tokens, hidden_size), dtype=np.float64)
    for token in range(n_tokens):
        for channel in range(hidden_size):
            output[token, channel] = math.fsum(
                float(weights[token, slot]) * float(expert_outputs[token, slot, channel]) for slot in range(topk)
            )
            if shared_output is not None:
                output[token, channel] += shared_output[token, channel]
    return output


def _assert_routing_metadata(result: RoutingResult, expected_indices: NDArray[np.int64], n_experts: int) -> None:
    n_tokens, topk = expected_indices.shape
    histogram = np.zeros(n_experts, dtype=np.int64)
    routing_indices = np.zeros((n_experts, n_tokens), dtype=np.int64)
    for token in range(n_tokens):
        for slot in range(topk):
            expert = expected_indices[token, slot]
            histogram[expert] += 1
            routing_indices[expert, token] = slot + 1
    np.testing.assert_array_equal(result.rows_per_expert, histogram)
    np.testing.assert_array_equal(result.routing_indices, routing_indices)
    assert result.expert_mask.shape == (n_experts + 1,)
    active = np.flatnonzero(histogram)
    count = int(result.expert_mask[-1])
    assert count == len(active)
    np.testing.assert_array_equal(np.sort(result.expert_mask[:count]), active)


@pytest.mark.parametrize("tokens,topk,width,stride,offset", COMBINE_CASES)
@pytest.mark.parametrize("with_shared", [False, True])
def test_vendored_float_combine_matches_independent_reference_with_strided_columns(
    host_helpers: ctypes.CDLL,
    tokens: int,
    topk: int,
    width: int,
    stride: int,
    offset: int,
    with_shared: bool,
) -> None:
    """Exercise the unchanged scalar combine source and layout, not BF16/CUDA."""
    rng = np.random.default_rng(8800 + tokens + topk)
    sentinel = np.float32(-9173)
    input_storage = np.full(tokens * topk * stride + 2, sentinel, dtype=np.float32)
    shared_storage = np.full(tokens * stride + 2, sentinel, dtype=np.float32)
    output_storage = np.full(tokens * stride + 2, sentinel, dtype=np.float32)
    expert_outputs = input_storage[1:-1].reshape(tokens, topk, stride)[:, :, offset : offset + width]
    shared = shared_storage[1:-1].reshape(tokens, stride)[:, offset : offset + width]
    expert_outputs[:] = rng.normal(size=expert_outputs.shape)
    shared[:] = rng.normal(size=shared.shape)
    weights = rng.uniform(0, 1, size=(tokens, topk)).astype(np.float32)
    weights *= np.float32(1.5) / weights.sum(axis=1, keepdims=True)
    # A zero-weight slot must contribute nothing, and the last token has no
    # routed contribution at all when there is more than one token.
    if topk > 1:
        weights[0, 1] = 0
    if tokens > 1:
        weights[-1] = 0
    expected = _oracle_combine(expert_outputs, weights, shared if with_shared else None)
    input_before = input_storage.copy()
    shared_before = shared_storage.copy()
    weights_before = weights.copy()
    function = getattr(host_helpers, f"host_combine_{tokens}_{topk}_{width}_{stride}")
    function(
        input_storage[1 + offset : -1],
        weights,
        shared_storage[1 + offset : -1],
        output_storage[1 + offset : -1],
        with_shared,
    )
    actual = output_storage[1:-1].reshape(tokens, stride)[:, offset : offset + width]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    untouched = np.ones(output_storage.shape, dtype=bool)
    untouched[1:-1].reshape(tokens, stride)[:, offset : offset + width] = False
    np.testing.assert_array_equal(output_storage[untouched], sentinel)
    np.testing.assert_array_equal(input_storage, input_before)
    np.testing.assert_array_equal(shared_storage, shared_before)
    np.testing.assert_array_equal(weights, weights_before)


@pytest.mark.parametrize("tokens", [1, 8, 32, 128])
@pytest.mark.parametrize("scoring_func", ["sigmoid", "softmax", "sqrtsoftplus"])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("with_shared", [False, True])
def test_random_router_and_combine_match_independent_reference(
    tokens: int,
    scoring_func: str,
    normalize: bool,
    with_shared: bool,
) -> None:
    config = _config(scoring_func=scoring_func, norm_topk_prob=normalize, n_shared_experts=int(with_shared))
    rng = np.random.default_rng(9100 + tokens)
    x = rng.normal(size=(tokens, config["hidden_size"]))
    router_weight = rng.normal(size=(config["n_routed_experts"], config["hidden_size"]))
    expected_indices, expected_weights, expected_scores = _oracle_route(x, router_weight, config)

    # Exercise the checkpoint's nested HF shape as well as the text config itself.
    config_input = {"text_config": config} if with_shared else config
    result = route_tokens(x, router_weight, config_input)
    np.testing.assert_array_equal(result.indices, expected_indices)
    np.testing.assert_allclose(result.scores, expected_scores, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.weights, expected_weights, rtol=1e-12, atol=1e-12)
    _assert_routing_metadata(result, expected_indices, config["n_routed_experts"])

    expert_outputs = rng.normal(size=(tokens, config["num_experts_per_tok"], config["hidden_size"]))
    shared_output = rng.normal(size=x.shape) if with_shared else None
    actual = combine_experts(expert_outputs, result.weights, shared_output=shared_output)
    expected = _oracle_combine(expert_outputs, expected_weights, shared_output)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("topk", [1, 7])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("scoring_func", ["sigmoid", "softmax", "sqrtsoftplus"])
def test_one_or_every_expert_and_default_scaling(topk: int, normalize: bool, scoring_func: str) -> None:
    config = _config(num_experts_per_tok=topk, norm_topk_prob=normalize, scoring_func=scoring_func)
    del config["routed_scaling_factor"]
    rng = np.random.default_rng(108)
    x = rng.normal(size=(8, 5))
    router_weight = rng.normal(size=(7, 5))
    indices, weights, _ = _oracle_route(x, router_weight, config)
    result = route_tokens(x, router_weight, config)
    np.testing.assert_array_equal(result.indices, indices)
    np.testing.assert_allclose(result.weights, weights, rtol=1e-12, atol=1e-12)
    _assert_routing_metadata(result, indices, 7)
    outputs = rng.normal(size=(8, topk, 5))
    np.testing.assert_allclose(combine_experts(outputs, result.weights), _oracle_combine(outputs, weights), rtol=0, atol=1e-6)


@pytest.mark.parametrize("scoring_func", ["sigmoid", "softmax", "sqrtsoftplus"])
@pytest.mark.parametrize("normalize", [False, True])
def test_correction_bias_changes_selection_but_not_expert_weights(scoring_func: str, normalize: bool) -> None:
    config = _config(
        hidden_size=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        scoring_func=scoring_func,
        norm_topk_prob=normalize,
        topk_method="noaux_tc",
    )
    x = np.ones((1, 1))
    router_weight = np.array([[4.0], [2.0], [0.0], [-2.0]])
    bias = np.array([-10.0, -10.0, 10.0, 10.0])
    indices, weights, _ = _oracle_route(x, router_weight, config, bias)
    result = route_tokens(x, router_weight, config, correction_bias=bias)
    np.testing.assert_array_equal(result.indices, [[2, 3]])
    np.testing.assert_array_equal(result.indices, indices)
    np.testing.assert_allclose(result.weights, weights, rtol=1e-12, atol=1e-12)
    _assert_routing_metadata(result, indices, 4)


@pytest.mark.parametrize("scoring_func", ["sigmoid", "softmax", "sqrtsoftplus"])
def test_equal_scores_select_lowest_expert_ids(scoring_func: str) -> None:
    config = _config(scoring_func=scoring_func)
    result = route_tokens(np.zeros((8, 5)), np.ones((7, 5)), config)
    expected_indices = np.tile([0, 1, 2], (8, 1))
    np.testing.assert_array_equal(result.indices, expected_indices)
    np.testing.assert_allclose(result.weights, np.full((8, 3), 0.5), rtol=0, atol=1e-12)
    _assert_routing_metadata(result, expected_indices, 7)


@pytest.mark.parametrize("scoring_func", ["sigmoid", "softmax", "sqrtsoftplus"])
def test_gate_stays_finite_for_extreme_logits(scoring_func: str) -> None:
    config = _config(hidden_size=1, n_routed_experts=5, scoring_func=scoring_func)
    x = np.array([[1.0], [-1.0]])
    router_weight = np.array([[-1000.0], [-80.0], [0.0], [80.0], [1000.0]])
    indices, weights, scores = _oracle_route(x, router_weight, config)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = route_tokens(x, router_weight, config)
    assert np.isfinite(result.scores).all()
    assert np.isfinite(result.weights).all()
    np.testing.assert_array_equal(result.indices, indices)
    np.testing.assert_allclose(result.scores, scores, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.weights, weights, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("tokens", [1, 8, 32, 128])
@pytest.mark.parametrize("topk", [1, 3, 7])
def test_cpp_permutation_matches_reference_and_grouped_kernel_abi(host_helpers: ctypes.CDLL, tokens: int, topk: int) -> None:
    config = _config(num_experts_per_tok=topk)
    rng = np.random.default_rng(233 + tokens)
    x = rng.normal(size=(tokens, config["hidden_size"]))
    router_weight = rng.normal(size=(config["n_routed_experts"], config["hidden_size"]))
    expected_indices, _, _ = _oracle_route(x, router_weight, config)
    result = route_tokens(x, router_weight, config)
    np.testing.assert_array_equal(result.indices, expected_indices)
    _assert_routing_metadata(result, expected_indices, config["n_routed_experts"])

    experts = config["n_routed_experts"]
    # Guard words detect writes beyond the exact consumer ABI allocation.
    sentinel = -9173
    routing_storage = np.full(experts * tokens + 2, sentinel, dtype=np.int32)
    mask_storage = np.full(experts + 3, sentinel, dtype=np.int32)
    histogram_storage = np.full(experts + 2, sentinel, dtype=np.int32)
    routing = routing_storage[1:-1].reshape(experts, tokens)
    mask = mask_storage[1:-1]
    histogram = histogram_storage[1:-1]
    host_helpers.host_permute(result.indices, routing, mask, histogram, tokens, experts, topk)

    np.testing.assert_array_equal(routing, result.routing_indices)
    np.testing.assert_array_equal(histogram, result.rows_per_expert)
    active = np.flatnonzero(result.rows_per_expert)
    assert mask[-1] == len(active)
    # Grouped GEMM consumes compact IDs and the final count, never a bitmap.
    np.testing.assert_array_equal(np.sort(mask[: mask[-1]]), active)
    for storage in (routing_storage, mask_storage, histogram_storage):
        np.testing.assert_array_equal(storage[[0, -1]], [sentinel, sentinel])


@pytest.mark.parametrize("scoring_func,scoring_code", [("sigmoid", 0), ("softmax", 1), ("sqrtsoftplus", 2)])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_cpp_gate_and_topk_match_independent_reference(
    host_helpers: ctypes.CDLL,
    scoring_func: str,
    scoring_code: int,
    normalize: bool,
    with_bias: bool,
) -> None:
    config = _config(hidden_size=1, scoring_func=scoring_func, norm_topk_prob=normalize)
    logits = np.array([-1000.0, -4.0, -1.0, 0.0, 2.0, 4.0, 8.0], dtype=np.float32)
    bias = np.array([0.0, 3.0, 3.0, 0.0, 0.0, -20.0, -20.0], dtype=np.float32)
    if not with_bias:
        bias.fill(0)
    expected_indices, expected_weights, expected_scores = _oracle_route(
        np.ones((1, 1)),
        logits[:, None],
        config,
        bias,
    )
    scores = np.full(7, np.nan, dtype=np.float32)
    indices = np.full(3, -1, dtype=np.int32)
    weights = np.full(3, np.nan, dtype=np.float32)
    host_helpers.host_gate(logits, scores, len(logits), scoring_code)
    if with_bias:
        host_helpers.host_topk(scores, bias, indices, weights, len(logits), len(indices), normalize, config["routed_scaling_factor"])
    else:
        host_helpers.host_topk_no_bias(scores, indices, weights, len(logits), len(indices), normalize, config["routed_scaling_factor"])
    np.testing.assert_allclose(scores, expected_scores[0], rtol=2e-6, atol=1e-7)
    np.testing.assert_array_equal(indices, expected_indices[0])
    np.testing.assert_allclose(weights, expected_weights[0], rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("magnitude", [0.0, 1e-39])
def test_cpp_topk_normalizes_zero_or_subnormal_scores_without_nonfinite_values(host_helpers: ctypes.CDLL, magnitude: float) -> None:
    scores = np.array([magnitude * n for n in range(1, 8)], dtype=np.float32)
    indices = np.full(3, -1, dtype=np.int32)
    weights = np.full(3, np.nan, dtype=np.float32)
    host_helpers.host_topk(scores, np.zeros(7, dtype=np.float32), indices, weights, 7, 3, True, 1.5)
    expected_indices = sorted(range(7), key=lambda expert: (-float(scores[expert]), expert))[:3]
    np.testing.assert_array_equal(indices, expected_indices)
    selected = scores[expected_indices].astype(np.float64)
    expected_weights = selected / selected.sum() * 1.5 if selected.sum() else np.zeros(3)
    assert np.isfinite(weights).all()
    np.testing.assert_allclose(weights, expected_weights, rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("limit", [0.0, 10.0])
def test_cpp_swiglu_matches_native_clipping_formula(host_helpers: ctypes.CDLL, limit: float) -> None:
    gate_up = np.array(
        [
            [-1000, -20, 0, 1000, -100, -2, 3, 100],
            [-2, 1, 8, 11, 0, -15, 2, -3],
        ],
        dtype=np.float32,
    )
    rows, width = gate_up.shape
    intermediate = width // 2
    expected = np.empty((rows, intermediate), dtype=np.float64)
    for row in range(rows):
        for channel in range(intermediate):
            gate = float(gate_up[row, channel])
            up = float(gate_up[row, intermediate + channel])
            if limit > 0:
                gate = min(gate, limit)
                up = min(max(up, -limit), limit)
            sigmoid = 1 / (1 + math.exp(-gate)) if gate >= 0 else math.exp(gate) / (1 + math.exp(gate))
            expected[row, channel] = gate * sigmoid * up
    actual = np.full(expected.shape, np.nan, dtype=np.float32)
    host_helpers.host_swiglu(gate_up, actual, rows, intermediate, limit)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("scoring_func", ["sigmoid", "sqrtsoftplus"])
@pytest.mark.parametrize("normalize", [False, True])
def test_all_underflow_scores_keep_finite_zero_weights(scoring_func: str, normalize: bool) -> None:
    config = _config(hidden_size=1, scoring_func=scoring_func, norm_topk_prob=normalize)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = route_tokens(np.ones((2, 1)), np.full((7, 1), -1000.0), config)
    np.testing.assert_array_equal(result.indices, np.tile([0, 1, 2], (2, 1)))
    np.testing.assert_array_equal(result.scores, np.zeros((2, 7)))
    np.testing.assert_array_equal(result.weights, np.zeros((2, 3)))
    np.testing.assert_array_equal(combine_experts(np.ones((2, 3, 1)), result.weights), np.zeros((2, 1)))


def test_checkpoint_dimensions_route_and_combine_match_independent_reference() -> None:
    checkpoint = json.loads((ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json").read_text())
    config = checkpoint.get("text_config", checkpoint)
    rng = np.random.default_rng(941)
    hidden = config["hidden_size"]
    experts = config["n_routed_experts"]
    topk = config["num_experts_per_tok"]
    x = rng.normal(size=(1, hidden)) / math.sqrt(hidden)
    router_weight = rng.normal(size=(experts, hidden))
    bias = rng.normal(scale=0.05, size=experts)
    indices, weights, scores = _oracle_route(x, router_weight, config, bias)
    result = route_tokens(x, router_weight, checkpoint, correction_bias=bias)
    np.testing.assert_array_equal(result.indices, indices)
    np.testing.assert_allclose(result.weights, weights, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.scores, scores, rtol=1e-12, atol=1e-12)
    _assert_routing_metadata(result, indices, experts)
    outputs = rng.normal(size=(1, topk, hidden))
    shared = rng.normal(size=(1, hidden)) if config["n_shared_experts"] else None
    np.testing.assert_allclose(
        combine_experts(outputs, result.weights, shared_output=shared),
        _oracle_combine(outputs, weights, shared),
        rtol=0,
        atol=1e-6,
    )


def test_noaux_routing_requires_checkpoint_correction_bias() -> None:
    with pytest.raises(ValueError):
        route_tokens(np.ones((1, 5)), np.ones((7, 5)), _config(topk_method="noaux_tc"))


@pytest.mark.parametrize("bias", [np.zeros(7), np.arange(7, dtype=np.float64)])
def test_greedy_routing_rejects_bias_absent_from_its_plan(bias: NDArray[np.float64]) -> None:
    with pytest.raises(ValueError, match="correction_bias requires topk_method='noaux_tc'"):
        route_tokens(np.ones((1, 5)), np.ones((7, 5)), _config(), correction_bias=bias)


@pytest.mark.parametrize("x_shape,weight_shape", [((5,), (7, 5)), ((1, 4), (7, 5)), ((1, 5), (5, 7))])
def test_router_rejects_incompatible_shapes(x_shape: tuple[int, ...], weight_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        route_tokens(np.ones(x_shape), np.ones(weight_shape), _config())


def test_router_rejects_wrong_bias_shape() -> None:
    with pytest.raises(ValueError, match="correction_bias shape"):
        route_tokens(np.ones((1, 5)), np.ones((7, 5)), _config(topk_method="noaux_tc"), correction_bias=np.zeros(6))


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("argument", ["x", "router_weight", "correction_bias"])
def test_router_rejects_nonfinite_inputs(argument: str, invalid: float) -> None:
    inputs = {"x": np.ones((1, 5)), "router_weight": np.ones((7, 5)), "correction_bias": np.zeros(7)}
    inputs[argument].flat[0] = invalid
    with pytest.raises(ValueError, match="finite"):
        route_tokens(**inputs, cfg=_config(topk_method="noaux_tc"))


def test_router_rejects_finite_inputs_whose_gemm_overflows() -> None:
    with pytest.raises(ValueError, match="non-finite logits"):
        route_tokens(np.full((1, 5), np.finfo(np.float64).max), np.ones((7, 5)), _config())


def test_router_rejects_empty_token_chunk() -> None:
    with pytest.raises(ValueError):
        route_tokens(np.empty((0, 5)), np.ones((7, 5)), _config())


@pytest.mark.parametrize("weights_shape", [(2, 2), (3, 3), (2, 3, 1)])
def test_combine_rejects_incompatible_weights(weights_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        combine_experts(np.ones((2, 3, 5)), np.ones(weights_shape))


def test_combine_rejects_incompatible_shared_shape() -> None:
    with pytest.raises(ValueError):
        combine_experts(np.ones((2, 3, 5)), np.ones((2, 3)), shared_output=np.ones((1, 5)))


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("argument", ["expert_outputs", "weights", "shared_output"])
def test_combine_rejects_nonfinite_inputs(argument: str, invalid: float) -> None:
    inputs = {"expert_outputs": np.ones((2, 3, 5)), "weights": np.ones((2, 3)), "shared_output": np.ones((2, 5))}
    inputs[argument].flat[0] = invalid
    with pytest.raises(ValueError, match="finite"):
        combine_experts(**inputs)


@pytest.mark.parametrize("shape", [(0, 3, 5), (2, 0, 5), (2, 3, 0)])
def test_combine_rejects_empty_dimensions(shape: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError):
        combine_experts(np.empty(shape), np.empty(shape[:2]))
