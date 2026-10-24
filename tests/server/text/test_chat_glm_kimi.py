import copy
import json

import pytest

from superinfer.models.chat import GLM53ChatEncoder, KimiK3ChatEncoder
from superinfer.server.protocol import ChatCompletionRequest
from .helpers import FIXTURES, golden, tokenizer


@pytest.mark.parametrize('family,cls', [('glm', GLM53ChatEncoder), ('kimi', KimiK3ChatEncoder)])
def test_hf_golden_and_direct_template(family, cls):
    t = tokenizer(family)
    for case in golden(family):
        body = ChatCompletionRequest.model_validate({'model': 'test', **{k: case[k] for k in ('messages', 'tools', 'tool_choice', 'reasoning_effort') if k in case}})
        result = cls(t).encode(body.messages, body.tools, body.tool_choice, body.reasoning_effort)
        assert result.input_ids == tuple(case['input_ids']), case['name']
        assert result.thinking == case['thinking']
        messages = copy.deepcopy(case['messages'])
        tools = case.get('tools') if case.get('tool_choice') != 'none' else None
        kwargs = dict(tools=tools, tokenize=True, add_generation_prompt=True)
        if family == 'glm':
            for m in messages:
                for c in m.get('tool_calls', []):
                    c['function']['arguments'] = json.loads(c['function']['arguments'])
            if body.reasoning_effort in ('low', 'high'):
                kwargs['reasoning_effort'] = body.reasoning_effort
        else:
            kwargs['thinking'] = result.thinking
            if body.reasoning_effort in ('low', 'high'):
                kwargs['thinking_effort'] = body.reasoning_effort
        ids = t.hf.apply_chat_template(messages, **kwargs)
        if family == 'glm' and not result.thinking:
            ids += t.hf.encode('</think>', add_special_tokens=False)
        assert result.input_ids == tuple(ids)


def test_kimi_images_in_placeholder_order():
    body = ChatCompletionRequest(model='x', messages=[{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,YWJj'}},
        {'type': 'text', 'text': 'Compare'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,ZGVm'}},
    ]}])
    t = tokenizer('kimi')
    result = KimiK3ChatEncoder(t).encode(body.messages, None, None, None)
    assert result.images == (b'abc', b'def')
    assert t.decode(list(result.input_ids), False).count('<|kimi_image_placeholder|>') == 2
    with pytest.raises(ValueError, match='images'):
        GLM53ChatEncoder(tokenizer('glm')).encode(body.messages, None, None, None)


@pytest.mark.parametrize('family', ['deepseek', 'glm', 'kimi'])
def test_tokenizer_bytes_exact(family):
    from superinfer.managers.detokenizer import IncrementalDetokenizer
    t = tokenizer(family)
    text = '你好🙂 café\n<|open|>'
    ids = t.encode(text, False)
    d = IncrementalDetokenizer(t, False)
    assert ''.join(d.feed((i,)) for i in ids) + d.finish() == t.decode(ids, False)
    assert b''.join(t.token_to_bytes(i) for i in ids).decode() == t.decode(ids, False)
    assert t.vocab_size > max(ids)
    assert t.eos_token_ids


def test_loader_respects_remote_code_flag():
    from superinfer.models.tokenizer import load_hf_tokenizer
    with pytest.raises(ValueError):
        load_hf_tokenizer(str(FIXTURES / 'kimi'), trust_remote_code=False)


def test_reference_files_load_with_network_disabled(monkeypatch):
    import socket
    from superinfer.models.tokenizer import load_hf_tokenizer
    def denied(*args, **kwargs):
        raise AssertionError('network access during offline fixture test')
    monkeypatch.setattr(socket.socket, 'connect', denied)
    monkeypatch.setattr(socket, 'create_connection', denied)
    for family in ('deepseek', 'glm', 'kimi'):
        loaded = load_hf_tokenizer(str(FIXTURES / family), trust_remote_code=family == 'kimi')
        assert loaded.decode(loaded.encode('你好', False), False) == '你好'
