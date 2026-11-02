# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("CUDA required for sampler flag tests", allow_module_level=True)

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
)
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.states import RequestState

DEVICE = torch.device("cuda")
VOCAB_SIZE = 128


class MockReasoningConfig:
    reasoning_start_token_ids = [90]
    reasoning_end_token_ids = [91]
    natural_reasoning_end_token_ids = [91]


def _make_sampler(custom_logits_processors: Sequence[LogitsProcessor] = ()) -> Sampler:
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=16,
        num_speculative_steps=1,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )
    return Sampler(
        vllm_config=SimpleNamespace(reasoning_config=MockReasoningConfig()),
        max_num_reqs=4,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
        req_states=req_states,
        custom_logits_processors=custom_logits_processors,
    )


@pytest.mark.parametrize(
    ("sampling_params", "expected"),
    [
        pytest.param(SamplingParams(), False, id="defaults"),
        pytest.param(SamplingParams(temperature=0.0), False, id="greedy"),
        pytest.param(
            SamplingParams(thinking_token_budget=3), True, id="thinking-budget"
        ),
        pytest.param(SamplingParams(logit_bias={1: 1.0}), True, id="logit-bias"),
        pytest.param(SamplingParams(frequency_penalty=0.1), True, id="penalty"),
        pytest.param(SamplingParams(_bad_words_token_ids=[[1]]), True, id="bad-words"),
        pytest.param(SamplingParams(temperature=0.7), True, id="temperature"),
        pytest.param(SamplingParams(min_p=0.1), True, id="min-p"),
        pytest.param(SamplingParams(top_k=10), True, id="top-k"),
        pytest.param(SamplingParams(top_p=0.9), True, id="top-p"),
        pytest.param(
            SamplingParams.for_sampler_warmup(), True, id="all-logits-processors"
        ),
    ],
)
def test_logits_processing_cache_matches_request_features(
    sampling_params: SamplingParams, expected: bool
):
    sampler = _make_sampler()
    sampler.add_request(3, sampling_params=sampling_params)

    assert sampler.needs_logits_processing[3] == expected


def test_logits_processing_cache_is_overwritten_when_slot_is_reused():
    sampler = _make_sampler()
    sampler.add_request(3, SamplingParams.for_sampler_warmup())
    sampler.add_request(3, SamplingParams())

    assert not sampler.needs_logits_processing[3]


class _GateProcessor(LogitsProcessor):
    """Reports a fixed admission decision from add_request()."""

    def __init__(self, admitted: bool):
        self.admitted = admitted

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        return self.admitted

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        raise AssertionError("the pipeline never runs in this test")


@pytest.mark.parametrize("admitted", [True, False])
def test_custom_processor_add_request_gates_pipeline_flag(admitted: bool):
    """A custom processor's add_request() return value is OR-ed into the
    per-request needs_logits_processing flag."""
    sampler = _make_sampler(custom_logits_processors=[_GateProcessor(admitted)])
    sampler.add_request(3, SamplingParams())

    assert sampler.needs_logits_processing[3] == admitted


def test_logits_processing_cache_only_checks_active_requests():
    sampler = _make_sampler()
    sampler.add_request(0, SamplingParams(temperature=0.0))
    sampler.add_request(2, SamplingParams.for_sampler_warmup())

    sampling_only = np.array([0], dtype=np.int32)
    with_processing = np.array([0, 2], dtype=np.int32)

    assert not np.any(sampler.needs_logits_processing[sampling_only])
    assert np.any(sampler.needs_logits_processing[with_processing])


@pytest.mark.parametrize(
    ("sampling_params", "needs", "other"),
    [
        pytest.param(SamplingParams(), False, False, id="defaults"),
        pytest.param(SamplingParams(temperature=0.0, top_p=0.9), False, False,
                     id="greedy-top-p"),
        pytest.param(SamplingParams(temperature=0.6), True, False, id="temperature"),
        pytest.param(SamplingParams(temperature=0.7, top_p=0.95), True, True,
                     id="temperature-top-p"),
        pytest.param(SamplingParams(top_k=10), True, True, id="top-k"),
        pytest.param(SamplingParams(temperature=0.6, logit_bias={1: 1.0}), True, True,
                     id="temperature-logit-bias"),
        pytest.param(SamplingParams(temperature=0.6, thinking_token_budget=3), True,
                     True, id="temperature-thinking-budget"),
    ],
)  # fmt: skip
def test_temperature_only_requests_need_no_other_processing(
    sampling_params: SamplingParams, needs: bool, other: bool
):
    """Only a temperature outside {0, 1} may stay on the DSpark post-forward graph."""
    sampler = _make_sampler()
    sampler.add_request(3, sampling_params)

    assert sampler.needs_logits_processing[3] == needs
    assert sampler.needs_other_processing[3] == other


def _apply(sampler: Sampler, logits: torch.Tensor, req_idx: int) -> torch.Tensor:
    rows = logits.shape[0]
    expanded = torch.full((rows,), req_idx, dtype=torch.int32, device=DEVICE)
    idx_np = np.array([req_idx], dtype=np.int32)
    return sampler.apply_sampling_params(
        logits,
        expanded,
        torch.from_numpy(idx_np).to(DEVICE),
        idx_np,
        torch.arange(rows, dtype=torch.int64, device=DEVICE),
        torch.zeros(rows, dtype=torch.int64, device=DEVICE),
        torch.arange(rows, dtype=torch.int32, device=DEVICE),
        np.array([64], dtype=np.int64),
    )


@pytest.mark.parametrize("temperature", [0.6, 0.7, 1.0, 0.0])
def test_temperature_only_path_matches_stock_pipeline(temperature: float):
    """The host-check-free path the temperature graph variant captures gives the
    stock pipeline's processed logits bitwise; T in {0, 1} keeps the stock path
    returning the logits untouched, so the neutral graph is unchanged."""
    sampler = _make_sampler()
    sampler.add_request(1, SamplingParams(temperature=temperature))
    sampler.apply_staged_writes()
    logits = torch.randn(6, VOCAB_SIZE, device=DEVICE).to(torch.bfloat16)

    stock = _apply(sampler, logits, 1)
    with sampler.temperature_only():
        forced = _apply(sampler, logits, 1)

    assert forced.dtype == torch.float32
    assert torch.equal(forced, stock.float())
    if temperature in (0.0, 1.0):
        assert stock is logits
    else:
        torch.testing.assert_close(forced, logits.float() / temperature)
    assert not sampler.force_temperature_only
