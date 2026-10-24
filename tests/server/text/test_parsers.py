import json

import pytest

from superinfer.models.parsers import REASONING_PARSERS, TOOL_PARSERS
from .helpers import FIXTURES

CASES = json.loads((FIXTURES / 'parsers.json').read_text())['cases']


def tool_result(parser, chunks):
    parts = [parser.feed(t) for t in chunks] + [parser.finish()]
    calls = {}
    for part in parts:
        for call in part.calls:
            if call.index not in calls:
                assert call.call_id and call.name
                calls[call.index] = [call.name, '']
            calls[call.index][1] += call.arguments
    assert list(calls) == list(range(len(calls)))
    return ''.join(p.content for p in parts), [[name, json.loads(args)] for name, args in calls.values()]


@pytest.mark.parametrize('case', CASES, ids=lambda c: c['family'] + '-' + c['name'])
def test_tool_transcripts_all_splits(case):
    cls = TOOL_PARSERS[case['family']]
    expected = (case['content'], case['calls'])
    assert tool_result(cls(), [case['text']]) == expected
    assert tool_result(cls(), case['text']) == expected
    for split in range(len(case['text']) + 1):
        assert tool_result(cls(), [case['text'][:split], case['text'][split:]]) == expected


@pytest.mark.parametrize('family', list(REASONING_PARSERS))
@pytest.mark.parametrize('thinking', [False, True])
@pytest.mark.parametrize('explicit', [False, True])
def test_reasoning_every_split(family, thinking, explicit):
    if family == 'kimi_k3':
        start, end = '<|open|>think<|sep|>', '<|close|>think<|sep|>'
        content = '<|open|>response<|sep|>答🙂<|close|>response<|sep|><|close|>message<|sep|>'
    else:
        start, end, content = '<think>', '</think>', '答🙂'
    text = ((start if explicit else '') + '思考' + end if thinking else '') + content
    expected = ('思考' if thinking else '', '答🙂')
    def result(chunks):
        p = REASONING_PARSERS[family](thinking)
        parts = [p.feed(t) for t in chunks] + [p.finish()]
        return ''.join(x.reasoning for x in parts), ''.join(x.content for x in parts)
    assert result([text]) == expected
    assert result(text) == expected
    for n in range(len(text) + 1):
        assert result([text[:n], text[n:]]) == expected


@pytest.mark.parametrize('family', list(REASONING_PARSERS))
def test_partial_end_marker_flush(family):
    p = REASONING_PARSERS[family](True)
    suffix = '<|close|>thi' if family == 'kimi_k3' else '</thi'
    a = p.feed('work' + suffix)
    tail = p.finish()
    assert a.reasoning + tail.reasoning == 'work' + suffix
    assert p.finish().reasoning == ''


@pytest.mark.parametrize('family', list(TOOL_PARSERS))
def test_plain_text_and_marker_false_positive(family):
    text = 'hi < not a tag <tool_calx> 你好'
    assert tool_result(TOOL_PARSERS[family](), text) == (text, [])


@pytest.mark.parametrize('chunks', [False, True])
def test_kimi_skipped_thinking_channel(chunks):
    text = 'answer🙂<|close|>response<|sep|><|close|>message<|sep|>'
    p = REASONING_PARSERS['kimi_k3'](True)
    parts = [p.feed(t) for t in (text if chunks else [text])] + [p.finish()]
    assert ''.join(x.reasoning for x in parts) == ''
    assert ''.join(x.content for x in parts) == 'answer🙂'


@pytest.mark.parametrize('family', list(REASONING_PARSERS))
def test_reasoning_does_not_consume_markers_inside_tool_arguments(family):
    if family == 'kimi_k3':
        text = '<|close|>think<|sep|><|open|>tools<|sep|><|open|>call tool="f" index="1"<|sep|><|open|>argument key="s" type="string"<|sep|><|open|>response<|sep|><|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>'
        expected = '<|open|>response<|sep|>'
    elif family == 'glm_5_3':
        text = '</think><tool_call>f<arg_key>s</arg_key><arg_value><think></arg_value></tool_call>'
        expected = '<think>'
    else:
        text = '</think><｜DSML｜ calls><｜DSML｜ invoke name="f"><｜DSML｜ parameter name="s" string="true"><think></｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>'
        expected = '<think>'
    for chunks in ([text], text):
        p = REASONING_PARSERS[family](True)
        parts = [p.feed(t) for t in chunks] + [p.finish()]
        content = ''.join(x.content for x in parts)
        assert tool_result(TOOL_PARSERS[family](), [content]) == ('', [['f', {'s':expected}]])
