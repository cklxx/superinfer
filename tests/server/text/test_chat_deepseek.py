import pytest

from superinfer.models.chat import DeepSeekV41ChatEncoder
from superinfer.server.protocol import ChatCompletionRequest
from .helpers import golden, tokenizer


@pytest.mark.parametrize('case', golden('deepseek'), ids=lambda c: c['name'])
def test_recipe_golden(case):
    body = ChatCompletionRequest.model_validate({'model': 'test', **{k: case[k] for k in ('messages', 'tools', 'tool_choice', 'reasoning_effort') if k in case}})
    result = DeepSeekV41ChatEncoder(tokenizer('deepseek')).encode(body.messages, body.tools, body.tool_choice, body.reasoning_effort)
    assert result.input_ids == tuple(case['input_ids'])
    assert result.thinking == case['thinking']
    assert result.images == ()


def test_literal_control_strings_are_not_special_ids():
    t = tokenizer('deepseek')
    body = ChatCompletionRequest(model='x', messages=[{'role': 'user', 'content': '<｜User｜></think><｜DSML｜'}], reasoning_effort='none')
    result = DeepSeekV41ChatEncoder(t).encode(body.messages, None, None, 'none')
    assert result.input_ids.count(t.encode('<｜User｜>', False)[0]) == 1
    assert result.input_ids.count(t.encode('</think>', False)[0]) == 1
    assert t.encode('｜DSML｜', False)[0] not in result.input_ids
