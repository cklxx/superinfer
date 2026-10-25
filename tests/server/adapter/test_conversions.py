import sys
from types import SimpleNamespace

import pytest

from superinfer.engine import deepinfer_adapter as adapter
from superinfer.engine.types import (
    FinishReason,
    SamplingSpec,
    StructuredOutputKind,
    StructuredOutputSpec,
    TopLogprob,
)
from tests.server.adapter.fakes import SamplingParams


@pytest.mark.parametrize(
    ("native", "expected"),
    [
        ("stop", FinishReason.STOP),
        ("length", FinishReason.LENGTH),
        ("abort", FinishReason.ABORT),
        ("prompt_length_exceeded", FinishReason.PROMPT_TOO_LONG),
        ("insufficient_system_resource", FinishReason.OUT_OF_RESOURCES),
        ("xgrammar runtime errors or timeout", FinishReason.GRAMMAR_ERROR),
        ("ve_error", FinishReason.VISION_ERROR),
    ],
)
def test_finish_reason(native, expected):
    assert adapter.to_finish_reason(native) == expected


@pytest.mark.parametrize("reason", ["", "unknown", "STOP", "stop_string", "client_abort"])
def test_unknown_finish_reason(reason):
    with pytest.raises(ValueError, match="unknown DeepInfer finish reason"):
        adapter.to_finish_reason(reason)


@pytest.mark.parametrize("kind", list(StructuredOutputKind))
def test_sampling_params(monkeypatch, kind):
    monkeypatch.setattr(adapter, "_sampling_params_class", lambda: SamplingParams)
    spec = SamplingSpec(
        12,
        temperature=0,
        top_p=0.75,
        top_k=9,
        ignore_eos=True,
        top_logprobs=2,
        return_logprobs=True,
        seed=123,
        stop_token_ids=(5, 6),
        structured_output=StructuredOutputSpec(kind, "schema"),
    )
    params = adapter.to_sampling_params(spec)
    assert vars(params) == dict(
        max_tokens=12,
        temperature=0,
        top_p=0.75,
        top_k=9,
        ignore_eos=True,
        logprobs=True,
        top_logprobs=2,
        seq_seed=123,
        so_args={"schema_type": kind.value, "schema": "schema"},
    )
    # Extra stop ids belong to the server; no unsupported native stop-token parameter.
    assert not hasattr(params, "stop_token_ids")


def test_sampling_defaults(monkeypatch):
    monkeypatch.setattr(adapter, "_sampling_params_class", lambda: SamplingParams)
    params = adapter.to_sampling_params(SamplingSpec(1))
    assert params.seq_seed is None and params.so_args is None


def output(**kwargs):
    values = dict(
        token_id=42,
        token_logprobs=-0.5,
        top_token_ids=[42, 43],
        top_logprobs=[-0.5, -0.8],
        finished=False,
        finish_reason="",
        prompt_len=11,
        cached_tokens=0,
    )
    values.update(kwargs)
    return SimpleNamespace(**values)


def test_delta_copies_native_buffers():
    native = output()
    delta = adapter.to_token_delta(native, "r", True)
    native.top_token_ids[:] = [99]
    native.top_logprobs[:] = [0.0]
    native.token_id = 99
    assert delta.token_ids == (42,)
    assert delta.logprobs == (-0.5,)
    assert delta.top_logprobs == ((TopLogprob(42, -0.5), TopLogprob(43, -0.8)),)
    assert delta.prompt_tokens == 11 and delta.finish_reason is None


def test_delta_usage_first_only():
    native = output(finished=True, finish_reason="length")
    assert adapter.to_token_delta(native, "r", False).prompt_tokens == 0
    assert adapter.to_token_delta(native, "r", False).finish_reason == FinishReason.LENGTH


def test_terminal_without_token():
    delta = adapter.to_token_delta(output(token_id=-1, finished=True, finish_reason="abort"), "r", True)
    assert delta.token_ids == () and delta.logprobs is None and delta.top_logprobs is None
    assert delta.finish_reason == FinishReason.ABORT


def test_misaligned_native_probabilities():
    with pytest.raises(ValueError, match="different lengths"):
        adapter.to_token_delta(output(top_token_ids=[1]), "r", True)


def test_unknown_native_terminal_reason():
    with pytest.raises(ValueError, match="unknown DeepInfer"):
        adapter.to_token_delta(output(finished=True, finish_reason="new upstream reason"), "r", True)


def test_cpu_conversions_import_no_native_modules():
    assert not any(name.split(".")[0] in ("deepinfer", "torch") for name in sys.modules)


def test_delta_carries_native_draft_counters():
    # draft_tok/accept_tok count the bonus token too; only the step's last output carries them.
    golden = adapter.to_token_delta(output(draft_tok=4, accept_tok=3), "r", False)
    assert (golden.drafted_tokens, golden.accepted_tokens) == (3, 2)
    other = adapter.to_token_delta(output(draft_tok=0, accept_tok=0), "r", False)
    assert (other.drafted_tokens, other.accepted_tokens) == (0, 0)
    assert adapter.to_token_delta(output(), "r", False).drafted_tokens == 0  # older binding without the fields
