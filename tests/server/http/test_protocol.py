import base64

import pytest

from superinfer.engine.types import (
    DisaggSpec, FinishReason, SamplingSpec, StructuredOutputKind, StructuredOutputSpec, TokenDelta, TopLogprob,
)
from superinfer.server.protocol import (
    GenerateRequest, NativeSampling, api_finish_reason, delta_to_generate_chunk,
    native_sampling_to_spec, native_to_engine_request,
)


@pytest.mark.parametrize("kind", list(StructuredOutputKind))
def test_sampling_preserves_every_field(kind):
    sampling = NativeSampling(
        max_new_tokens=7, temperature=0.3, top_p=0.8, top_k=4, ignore_eos=True,
        seed=2**64-1, stop_token_ids=[3, 5], return_logprobs=True, top_logprobs=1000,
        structured_output={"kind": kind.value, "schema": "grammar"},
    )
    assert native_sampling_to_spec(sampling) == SamplingSpec(
        7, 0.3, 0.8, 4, True, 1000, True, 2**64-1, (3, 5), StructuredOutputSpec(kind, "grammar"),
    )


def test_sampling_defaults():
    assert native_sampling_to_spec(NativeSampling(max_new_tokens=2)) == SamplingSpec(2)


@pytest.mark.parametrize("fields", [{"top_k": 0}, {"top_logprobs": 1}])
def test_invalid_sampling_semantics(fields):
    with pytest.raises(ValueError):
        native_sampling_to_spec(NativeSampling(max_new_tokens=2, **fields))


def test_native_request_images_disagg_and_arrival():
    body = GenerateRequest(
        input_ids=[1, 2], images=[base64.b64encode(b"\x00\xffimage").decode()],
        sampling={"max_new_tokens": 3}, disaggregation={"room": 42, "prefill_endpoint": "loopback://p"},
    )
    request = native_to_engine_request("chosen-id", body, 12.5)
    assert (request.request_id, request.input_ids, request.images, request.arrival_time) == (
        "chosen-id", (1, 2), (b"\x00\xffimage",), 12.5,
    )
    assert request.disagg == DisaggSpec(42, "loopback://p")
    assert request.sampling == SamplingSpec(3)


@pytest.mark.parametrize("image", ["%%%", "a", "aGVsbG8=\n", "你好"])
def test_invalid_base64(image):
    body = GenerateRequest(input_ids=[1], images=[image], sampling={"max_new_tokens": 1})
    with pytest.raises(ValueError, match="base64"):
        native_to_engine_request("r", body, 0)


@pytest.mark.parametrize("reason,expected", [
    (FinishReason.STOP, "stop"), (FinishReason.STOP_STRING, "stop"),
    (FinishReason.LENGTH, "length"), (FinishReason.PROMPT_TOO_LONG, "length"),
    (FinishReason.ABORT, "abort"), (FinishReason.CLIENT_ABORT, "abort"),
    (FinishReason.OUT_OF_RESOURCES, "abort"), (FinishReason.GRAMMAR_ERROR, "error"),
    (FinishReason.VISION_ERROR, "error"),
])
@pytest.mark.parametrize("tools", [False, True])
def test_every_finish_reason(reason, expected, tools):
    assert api_finish_reason(reason, tools) == (
        "tool_calls" if tools and reason in (FinishReason.STOP, FinishReason.STOP_STRING) else expected
    )


def test_native_chunk_logprob_alignment_and_terminal_usage():
    delta = TokenDelta("r", (7, 8), (-0.1, -0.2), ((TopLogprob(7, -0.1),), ()),
                       FinishReason.LENGTH, prompt_tokens=10, cached_tokens=4)
    chunk = delta_to_generate_chunk(delta, 6)
    assert chunk.model_dump() == {
        "request_id": "r", "token_ids": [7, 8], "logprobs": [-0.1, -0.2],
        "top_logprobs": [[{"token_id": 7, "logprob": -0.1}], []], "finish_reason": "length",
        "usage": {"prompt_tokens": 10, "completion_tokens": 6, "cached_tokens": 4},
        "speculation": {"accepted_tokens": 0, "drafted_tokens": 0, "acceptance_rate": None},
    }
    assert delta_to_generate_chunk(TokenDelta("r", (7,)), 1).usage is None
