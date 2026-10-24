"""Reusable CPU/GPU engine checks. Await check_engine(lambda: MyEngine(...)).

The factory takes no arguments and returns a fresh, unstarted engine. Run this for
all supported roles; each invocation checks the disaggregation rule for that role.
Use a model with a context window of at least four tokens and token id 1 in its vocabulary.
"""

from superinfer.engine.types import DisaggSpec, EngineRequest, EngineRole, FinishReason, HealthStatus, SamplingSpec


async def check_engine(make_engine):
    engine = make_engine()
    disagg = DisaggSpec(1, engine.info.kv_transfer_endpoint or "loopback://contract")
    is_pd = engine.info.role in (EngineRole.PREFILL, EngineRole.DECODE)

    def request(rid, *, ids=(1,), budget=3, with_disagg=is_pd):
        return EngineRequest(rid, ids, SamplingSpec(budget), disagg=disagg if with_disagg else None)

    await engine.start()
    try:
        assert engine.health().status == HealthStatus.READY
        deltas = [d async for d in engine.generate(request("contract-finish"))]
        assert deltas and sum(d.finished for d in deltas) == 1 and deltas[-1].finished
        assert all(d.request_id == "contract-finish" for d in deltas)
        assert not any(d.prompt_tokens or d.cached_tokens for d in deltas[1:])
        for delta in deltas:
            for probs in (delta.logprobs, delta.top_logprobs):
                assert probs is None or len(probs) == len(delta.token_ids)
        assert await engine.abort("contract-finish") is False

        stream = engine.generate(request("contract-close"))
        try:
            assert not (await anext(stream)).finished
            await stream.aclose()
            assert await engine.abort("contract-close") is False
            assert engine.load().num_running == 0
            assert engine.load().num_waiting == 0
            assert engine.load().kv_blocks_used == 0
            assert [d async for d in stream] == []
        finally:
            await stream.aclose()

        stream = engine.generate(request("contract-abort"))
        try:
            assert not (await anext(stream)).finished
            assert await engine.abort("contract-abort") is True
            rest = [d async for d in stream]
            assert rest and rest[-1].finish_reason == FinishReason.ABORT
            assert sum(d.finished for d in rest) == 1
            assert await engine.abort("contract-abort") is False
        finally:
            await stream.aclose()

        stream = engine.generate(request("contract-duplicate"))
        try:
            await anext(stream)
            duplicate = engine.generate(request("contract-duplicate"))
            try:
                try:
                    await anext(duplicate)
                except ValueError:
                    pass
                else:
                    raise AssertionError("duplicate in-flight request id was accepted")
            finally:
                await duplicate.aclose()
        finally:
            await stream.aclose()

        for extra in (0, 1):
            deltas = [
                d
                async for d in engine.generate(
                    request(
                        "contract-long",
                        ids=(1,) * (engine.info.max_model_len + extra),
                    )
                )
            ]
            assert len(deltas) == 1 and deltas[0].finish_reason == FinishReason.PROMPT_TOO_LONG
            assert deltas[0].token_ids == ()

        stream = engine.generate(request("contract-disagg", with_disagg=True))
        try:
            if is_pd:
                assert [d async for d in stream]
            else:
                try:
                    await anext(stream)
                except ValueError:
                    pass
                else:
                    raise AssertionError("disaggregation was accepted outside PREFILL/DECODE")
        finally:
            await stream.aclose()
    finally:
        await engine.shutdown()
        await engine.shutdown()
