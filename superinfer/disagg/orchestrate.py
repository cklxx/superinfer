"""Router-side PD flow for one request. Same shape as SGLang's mini_lb PD path: the router sends the
same token-level request to a prefill and a decode instance, tagged with one `room`, and streams the
decode instance's output.

    room = mint_room()
    prefill.generate(req, disagg=DisaggSpec(room, prefill.kv_endpoint))   # max_new_tokens forced to 1
    decode.generate(req,  disagg=DisaggSpec(room, prefill.kv_endpoint))   # pulls KV, then decodes
    yield from decode stream; on any failure abort both sides
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from superinfer.engine.types import EngineRequest, TokenDelta
from superinfer.router.client import InstanceClient


def mint_room() -> int:
    """Random 63-bit room id, unique among in-flight rooms of this router."""
    raise NotImplementedError("group F")


def run_pd(request: EngineRequest, prefill: InstanceClient, decode: InstanceClient) -> AsyncIterator[TokenDelta]:
    """Raises RuntimeError if either side fails before the first decode delta; aborts both sides on close."""
    raise NotImplementedError("group F")
