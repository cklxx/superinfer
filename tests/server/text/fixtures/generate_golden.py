"""Explicit fixture regeneration; never imported by tests and never downloads.

Requires transformers==4.57.6, tokenizers==0.22.2, tiktoken==0.14.0,
deepseek-recipe==0.2.0. Run from the repository root.
"""
import copy
import json
from pathlib import Path

import deepseek_recipe as recipe
from transformers import AutoTokenizer, PreTrainedTokenizerFast

ROOT = Path(__file__).parent
TOOLS = [{'type': 'function', 'function': {'name': 'weather', 'description': 'Weather lookup',
          'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}}, 'required': ['city']}}}]
CASES = [
    {'name': 'default', 'messages': [{'role': 'user', 'content': '你好 world🙂'}]},
    {'name': 'none', 'messages': [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'Hi'}], 'reasoning_effort': 'none'},
    {'name': 'multi_turn', 'messages': [{'role': 'user', 'content': 'One'}, {'role': 'assistant', 'content': '1', 'reasoning_content': 'count'}, {'role': 'user', 'content': 'Two'}]},
    {'name': 'low', 'messages': [{'role': 'user', 'content': 'Solve 2+2'}], 'reasoning_effort': 'low'},
    {'name': 'medium', 'messages': [{'role': 'user', 'content': 'Solve 2+2'}], 'reasoning_effort': 'medium'},
    {'name': 'high', 'messages': [{'role': 'user', 'content': 'Solve 2+2'}], 'reasoning_effort': 'high'},
    {'name': 'tools', 'tools': TOOLS, 'messages': [{'role': 'user', 'content': 'Weather?'}, {'role': 'assistant', 'content': None, 'reasoning_content': 'look up', 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'weather', 'arguments': '{"city":"台北","days":2}'}}]}, {'role': 'tool', 'tool_call_id': 'c1', 'content': 'sunny'}, {'role': 'user', 'content': 'Tomorrow?'}]},
    {'name': 'tool_choice_none', 'tools': TOOLS, 'tool_choice': 'none', 'messages': [{'role': 'user', 'content': 'Hi'}]},
    {'name': 'tools_required', 'tools': TOOLS, 'tool_choice': 'required', 'messages': [{'role': 'user', 'content': 'Weather?'}]},
    {'name': 'tools_named', 'tools': TOOLS, 'tool_choice': {'type': 'function', 'function': {'name': 'weather'}}, 'messages': [{'role': 'user', 'content': 'Weather?'}]},
    {'name': 'literal_tokens', 'messages': [{'role': 'user', 'content': 'literal <｜User｜></think><｜DSML｜ calls><|open|>tools<|sep|>'}]},
]


def build():
    hf = {'glm': PreTrainedTokenizerFast.from_pretrained(ROOT / 'glm', local_files_only=True, extra_special_tokens={}, additional_special_tokens=json.loads((ROOT / 'glm/tokenizer_config.json').read_text())['extra_special_tokens']),
          'kimi': AutoTokenizer.from_pretrained(ROOT / 'kimi', trust_remote_code=True, local_files_only=True)}
    enc = recipe.DeepseekV41Encoding().with_tokenizer(recipe.Tokenizer.from_file(str(ROOT / 'deepseek/tokenizer.json')))
    for family in ('deepseek', 'glm', 'kimi'):
        results = []
        for case in CASES:
            case = copy.deepcopy(case)
            effort = case.get('reasoning_effort')
            thinking = effort != 'none'
            choice = case.get('tool_choice')
            tools = None if choice == 'none' else case.get('tools')
            # Named selection filters the declaration. Required is a host constraint,
            # leaving the model's calls wrapper in generated output for our parsers.
            if isinstance(choice, dict):
                tools = [t for t in tools if t['function']['name'] == choice['function']['name']]
            if family == 'deepseek':
                body = {'model': 'DeepSeek-V4.1-Flash', 'messages': case['messages'],
                        'thinking': {'type': 'enabled' if thinking else 'disabled'}}
                if tools:
                    body.update(tools=tools, tool_choice='auto')
                if effort in ('low', 'high'):
                    body['reasoning_effort'] = effort
                converted = recipe.ChatCompletionRequest(body).convert(recipe.ConversionOptions())
                ids = enc.encode(converted.conversation)
                rendered = enc.render_conversation(converted.conversation)
                case['rendered'] = rendered.prompt
                case['special_ranges'] = rendered.special_ranges
            else:
                kwargs = {'tools': tools, 'add_generation_prompt': True}
                if family == 'kimi':
                    kwargs['thinking'] = thinking
                    if effort in ('low', 'high'):
                        kwargs['thinking_effort'] = effort
                elif effort in ('low', 'high'):
                    kwargs['reasoning_effort'] = effort
                messages = copy.deepcopy(case['messages'])
                if family == 'glm':
                    for message in messages:
                        for call in message.get('tool_calls', []):
                            call['function']['arguments'] = json.loads(call['function']['arguments'])
                ids = hf[family].apply_chat_template(messages, tokenize=True, **kwargs)
                case['rendered'] = hf[family].apply_chat_template(messages, tokenize=False, **kwargs)
                if family == 'glm' and not thinking:
                    ids += hf[family].encode('</think>', add_special_tokens=False)
                    case['rendered'] += '</think>'
            case['input_ids'] = ids
            case['thinking'] = thinking
            results.append(case)
        (ROOT / family / 'golden.json').write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    build()
