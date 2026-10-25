import asyncio
from dataclasses import replace

import pytest

from superinfer.engine.stub import StubEngine
from superinfer.engine.types import EngineRole, FinishReason, SamplingSpec, TokenDelta, TopLogprob
from superinfer.managers.tokenizer_manager import TokenizerManager
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.server.protocol import ChatCompletionRequest, CompletionRequest
from .helpers import tokenizer


class ScriptEngine(StubEngine):
    def __init__(self, deltas=(), failure=None):
        super().__init__()
        self.deltas = deltas
        self.aborts = []
        self.closed = False
        self.failure = failure

    async def generate(self, request):
        try:
            for delta in self.deltas:
                yield replace(delta, request_id=request.request_id)
            if self.failure:
                raise self.failure
        finally:
            self.closed = True

    async def abort(self, request_id):
        self.aborts.append(request_id)
        return True


def manager(engine=None, family=ModelFamily.DEEPSEEK_V4_1, tok=None):
    return TokenizerManager(engine or StubEngine(), tok or ByteTokenizer(), spec_for(family))


def completion(m, prompt='abcdef', **kwargs):
    return m.prepare_completion('r', CompletionRequest(model='x', prompt=prompt, **kwargs), 12.5)


def chat(m, **kwargs):
    return m.prepare_chat('r', ChatCompletionRequest(model='x', messages=[{'role': 'user', 'content': 'Hi'}], **kwargs), 10.5)


def collect(m, prepared):
    async def run():
        return [x async for x in m.stream(prepared)]
    return asyncio.run(run())


def test_completion_mapping_and_stub_usage():
    m = manager(StubEngine(role=EngineRole.PREFILL))
    p = completion(m, max_tokens=9, logprobs=0, temperature=0.5, top_p=0.7, top_k=3, seed=12,
                   stop=['ZZ'], response_format={'type':'json_schema','json_schema':{'name':'x','schema':{'type':'object'}}},
                   disaggregation={'room':9,'prefill_endpoint':'tcp://x'})
    r = p.engine_request
    assert r.input_ids == tuple(b'abcdef')
    assert r.arrival_time == 12.5
    assert r.disagg.room == 9
    assert r.sampling.temperature == 0.5
    assert r.sampling.seed == 12
    assert r.sampling.return_logprobs
    assert r.sampling.structured_output.schema == '{"type": "object"}'
    events = collect(m, p)
    assert ''.join(x.content for x in events) == 'abcdefabc'
    assert sum(len(x.logprobs) for x in events) == 9
    assert events[-1].finish_reason == FinishReason.LENGTH
    assert events[-1].usage.prompt_tokens == 6
    assert events[-1].usage.completion_tokens == 9
    assert events[-1].usage.cached_tokens == 0
    assert sum(x.finish_reason is not None for x in events) == 1


def test_prompt_ids_pass_through():
    assert completion(manager(), [9, 10]).engine_request.input_ids == (9, 10)


@pytest.mark.parametrize('chat_mode', [False, True])
def test_length_rejects_at_context_limit(chat_mode):
    m = manager(StubEngine(max_model_len=2))
    with pytest.raises(ValueError, match='max_model_len'):
        chat(m) if chat_mode else completion(m, 'ab')


def test_top_logprobs_requires_logprobs_even_zero():
    with pytest.raises(ValueError, match='logprobs'):
        chat(manager(), top_logprobs=0)


def test_unknown_tool_and_images_rejected():
    m = manager()
    with pytest.raises(ValueError, match='unknown tool'):
        chat(m, tool_choice={'type':'function','function':{'name':'missing'}})
    m = manager(family=ModelFamily.GLM_5_3)
    body = ChatCompletionRequest(model='x', messages=[{'role':'user','content':[{'type':'image_url','image_url':{'url':'https://never-fetch.invalid/x'}}]}])
    with pytest.raises(ValueError, match='images'):
        m.prepare_chat('r', body, 0)


@pytest.mark.parametrize('format,kind,schema', [
    ({'type':'text'}, None, None),
    ({'type':'json_object'}, 'json', '{"type":"object"}'),
    ({'type':'regex','regex':'[0-9]+'}, 'regex', '[0-9]+'),
    ({'type':'ebnf','ebnf':'root ::= "a"'}, 'ebnf', 'root ::= "a"'),
])
def test_structured_formats(format, kind, schema):
    spec = completion(manager(), response_format=format).engine_request.sampling.structured_output
    if kind is None:
        assert spec is None
    else:
        assert (spec.kind, spec.schema) == (kind, schema)


def test_chat_defaults_and_sampling():
    p = chat(manager(), logprobs=True, top_logprobs=2, stop='DONE', reasoning_effort='none')
    assert not p.thinking and not p.parse_tools and not p.skip_special_tokens
    assert p.engine_request.arrival_time == 10.5
    assert p.engine_request.sampling.return_logprobs
    assert p.engine_request.sampling.top_logprobs == 2
    assert p.engine_request.sampling.max_new_tokens == 4096 - len(p.engine_request.input_ids)
    assert p.stop_strings == ('DONE',)


def test_stops_abort_without_leaking_split_marker():
    deltas = [TokenDelta('r', tuple(x), prompt_tokens=6 if i == 0 else 0, cached_tokens=2 if i == 0 else 0)
              for i, x in enumerate([b'abcST', b'OPignored'])]
    e = ScriptEngine(deltas)
    m = manager(e)
    events = collect(m, completion(m, stop='STOP'))
    assert ''.join(x.content for x in events) == 'abc'
    assert events[-1].finish_reason == FinishReason.STOP_STRING
    assert events[-1].usage.completion_tokens == 14
    assert events[-1].usage.cached_tokens == 2
    assert e.aborts == ['r'] and e.closed


def test_server_stop_token_with_speculative_bundle_and_engine_ignoring_it():
    e = ScriptEngine([TokenDelta('r', (97, 300, 98), finish_reason=FinishReason.LENGTH)])
    m = manager(e)
    p = completion(m)
    p = replace(p, engine_request=replace(p.engine_request, sampling=SamplingSpec(max_new_tokens=10, stop_token_ids=(300,))))
    events = collect(m, p)
    assert ''.join(x.content for x in events) == 'a'
    assert events[-1].finish_reason == FinishReason.STOP
    assert events[-1].usage.completion_tokens == 3
    assert e.aborts == ['r']


def test_flush_utf8_and_stop_prefix_at_natural_end():
    e = ScriptEngine([TokenDelta('r', (97, 83, 84, 0xF0), finish_reason=FinishReason.LENGTH)])
    m = manager(e)
    events = collect(m, completion(m, stop='STOP'))
    assert ''.join(x.content for x in events) == 'aST�'
    assert events[-1].finish_reason == FinishReason.LENGTH
    assert e.aborts == [] and e.closed


def test_logprob_raw_bytes_top_alternatives():
    e = ScriptEngine([TokenDelta('r', (0xE4, 0xBD, 0xA0), logprobs=(-1., -2., -3.),
                                top_logprobs=((TopLogprob(97, -0.5),), (), ()), finish_reason=FinishReason.LENGTH)])
    m = manager(e)
    events = collect(m, completion(m))
    assert ''.join(x.content for x in events) == '你'
    logs = [log for x in events for log in x.logprobs]
    assert [x.token_bytes for x in logs] == [b'\xe4', b'\xbd', b'\xa0']
    assert logs[0].top == (('a', b'a', -0.5),)


def test_raw_completion_does_not_parse_chat_markers():
    text = '<think>literal</think><tool_call>f</tool_call>'
    e = ScriptEngine([TokenDelta('r', tuple(text.encode()), finish_reason=FinishReason.STOP)])
    m = manager(e)
    events = collect(m, completion(m, max_tokens=len(text)))
    assert ''.join(x.content for x in events) == text
    assert not any(x.reasoning or x.tool_calls for x in events)


@pytest.mark.parametrize('family,text,expected', [
    (ModelFamily.DEEPSEEK_V4_1, 'work</think>ok<｜DSML｜ calls><｜DSML｜ invoke name="f"/></｜DSML｜ calls>', 'ok'),
    (ModelFamily.GLM_5_3, 'work</think>ok<tool_call>f</tool_call>', 'ok'),
    (ModelFamily.KIMI_K3, 'work<|close|>think<|sep|><|open|>response<|sep|>ok<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="f" index="1"<|sep|><|close|>call<|sep|><|close|>tools<|sep|>', 'ok'),
])
def test_chat_parsers_keep_control_tokens_and_are_request_local(family, text, expected):
    tok = tokenizer({ModelFamily.DEEPSEEK_V4_1:'deepseek', ModelFamily.GLM_5_3:'glm', ModelFamily.KIMI_K3:'kimi'}[family])
    ids = tok.encode(text, False)
    e = ScriptEngine([TokenDelta('r', (i,), finish_reason=FinishReason.STOP if n == len(ids)-1 else None) for n, i in enumerate(ids)])
    m = manager(e, family, tok)
    tools = [{'type':'function','function':{'name':'f','parameters':{'type':'object'}}}]
    for _ in range(2):
        events = collect(m, chat(m, tools=tools))
        assert ''.join(x.reasoning for x in events) == 'work'
        assert ''.join(x.content for x in events) == expected
        calls = [c for x in events for c in x.tool_calls]
        assert len(calls) == 1 and calls[0].name == 'f' and calls[0].arguments == '{}'


def test_chat_non_thinking_kimi_without_tools_unwraps_response():
    text = '<|open|>response<|sep|>ok<|close|>response<|sep|><|close|>message<|sep|>'
    tok = tokenizer('kimi')
    e = ScriptEngine([TokenDelta('r', tuple(tok.encode(text, False)), finish_reason=FinishReason.STOP)])
    m = manager(e, ModelFamily.KIMI_K3, tok)
    events = collect(m, chat(m, reasoning_effort='none'))
    assert ''.join(x.content for x in events) == 'ok'
    assert not any(x.reasoning for x in events)


def test_early_close_aborts_and_closes_source():
    async def run():
        e = ScriptEngine([TokenDelta('r', (97,)), TokenDelta('r', (98,), finish_reason=FinishReason.LENGTH)])
        m = manager(e)
        stream = m.stream(completion(m))
        assert (await anext(stream)).content == 'a'
        await stream.aclose()
        assert e.aborts == ['r'] and e.closed
    asyncio.run(run())


def test_exception_aborts_and_closes_source():
    e = ScriptEngine(failure=RuntimeError('worker failed'))
    m = manager(e)
    with pytest.raises(RuntimeError, match='worker failed'):
        collect(m, completion(m))
    assert e.aborts == ['r'] and e.closed


def test_missing_finish_is_protocol_error_and_aborts():
    e = ScriptEngine([TokenDelta('r', (97,))])
    m = manager(e)
    with pytest.raises(RuntimeError, match='finish reason'):
        collect(m, completion(m))
    assert e.aborts == ['r'] and e.closed


def test_empty_completion_prompt():
    m = manager()
    events = collect(m, completion(m, ''))
    assert events[-1].finish_reason == FinishReason.STOP
    assert events[-1].usage.prompt_tokens == 1
    assert events[-1].usage.completion_tokens == 1
    assert ''.join(x.content for x in events) == ''


def test_terminal_delta_without_tokens_preserves_usage():
    e = ScriptEngine([TokenDelta('r', (), finish_reason=FinishReason.PROMPT_TOO_LONG,
                                prompt_tokens=13, cached_tokens=5)])
    m = manager(e)
    events = collect(m, completion(m))
    assert len(events) == 1
    assert events[0].finish_reason == FinishReason.PROMPT_TOO_LONG
    assert events[0].usage.prompt_tokens == 13
    assert events[0].usage.completion_tokens == 0
    assert events[0].usage.cached_tokens == 5
    assert e.closed


def test_ignore_eos_does_not_ignore_custom_stop_ids():
    e = ScriptEngine([TokenDelta('r', (256, 97, 300, 98), finish_reason=FinishReason.LENGTH)])
    m = manager(e)
    p = completion(m)
    p = replace(p, engine_request=replace(p.engine_request, sampling=SamplingSpec(
        max_new_tokens=10, ignore_eos=True, stop_token_ids=(256, 300))))
    events = collect(m, p)
    assert ''.join(x.content for x in events) == 'a'
    assert events[-1].finish_reason == FinishReason.STOP
    assert e.aborts == ['r']


def test_task_cancellation_aborts_and_closes_source():
    async def run():
        class BlockingEngine(ScriptEngine):
            async def generate(self, request):
                try:
                    await asyncio.Event().wait()
                    yield TokenDelta('r', ())
                finally:
                    self.closed = True
        e = BlockingEngine()
        m = manager(e)
        task = asyncio.create_task(anext(m.stream(completion(m))))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert e.aborts == ['r'] and e.closed
    asyncio.run(run())
