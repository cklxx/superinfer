"""Chat encoding: OpenAI-shaped messages -> prompt token ids, one encoder per model family.

DeepSeek-V4.1's encoder must produce the same tokens as deepseek-recipe (doc/inference_deployment_qa.md),
which segments on special tokens so user text cannot inject them.
"""

from __future__ import annotations

import base64
import binascii
import copy
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Literal, Protocol

from superinfer.models.tokenizer import Tokenizer
from superinfer.server.protocol import ChatMessage, NamedToolChoice, Tool

ReasoningEffort = Literal["none", "low", "medium", "high"]


@dataclass(frozen=True, slots=True)
class EncodedPrompt:
    input_ids: tuple[int, ...]
    images: tuple[bytes, ...]  # fetched/decoded image files, in placeholder order
    thinking: bool  # whether the prompt opens a reasoning block the parser must expect


class ChatEncoder(Protocol):
    def encode(
        self,
        messages: list[ChatMessage],
        tools: list[Tool] | None,
        tool_choice: Literal["none", "auto", "required"] | NamedToolChoice | None,
        reasoning_effort: ReasoningEffort | None,
    ) -> EncodedPrompt:
        """Raises ValueError for inputs the family cannot express (e.g. images on a text-only model)."""
        ...


def _inputs(messages, tools, tool_choice):
    messages = [m.model_dump(exclude_none=True) for m in messages]
    tools = [t.model_dump(exclude_none=True, exclude_unset=True) for t in tools or []]
    if isinstance(tool_choice, NamedToolChoice):
        name = tool_choice.function.name
        if not any(t["function"]["name"] == name for t in tools):
            raise ValueError(f"tool_choice names unknown tool {name!r}")
        tools = [t for t in tools if t["function"]["name"] == name]
    elif tool_choice == "none":
        tools = []
    return messages, tools or None


def _image_bytes(url: str) -> bytes:
    try:
        if url.startswith("data:image/"):
            header, payload = url.split(",", 1)
            if not header.endswith(";base64"):
                raise ValueError("image data URL must be base64 encoded")
            return base64.b64decode(payload, validate=True)
        if url.startswith(("http://", "https://")):
            with urllib.request.urlopen(url, timeout=30) as response:
                return response.read()
    except (binascii.Error, urllib.error.URLError, OSError) as exc:
        raise ValueError(f"cannot read image: {exc}") from exc
    raise ValueError("image URL must be http(s) or data:image/...;base64")


def _images(messages: list[dict], supported: bool) -> tuple[bytes, ...]:
    urls = [part["image_url"]["url"] for m in messages if isinstance(m.get("content"), list)
            for part in m["content"] if part["type"] == "image_url"]
    if urls and not supported:
        raise ValueError("images are not supported by this model family")
    return tuple(_image_bytes(url) for url in urls)


# Port of deepseek-recipe dsv41.rs and v4/mod.rs at
# 935817c66f5d6e64838f419692545f06787e485f. Explicit special fragments are
# separate from ordinary text: user/tool strings cannot inject control IDs.
_DS_TOOL_INSTRUCTIONS = '''## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:

<｜DSML｜ calls>
<｜DSML｜ invoke name="$TOOL_NAME">
<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
...
</｜DSML｜ invoke>
<｜DSML｜ invoke name="$TOOL_NAME2">
...
</｜DSML｜ invoke>
</｜DSML｜ calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

'''


class _Prompt:
    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer
        self.parts: list[tuple[str, bool]] = []

    def add(self, text: str, special: bool = False) -> None:
        if not text:
            return
        if self.parts and not special and not self.parts[-1][1]:
            self.parts[-1] = (self.parts[-1][0] + text, False)
        else:
            self.parts.append((text, special))

    def template(self, text: str) -> None:
        for part in re.split(r"(｜DSML｜|<think>|</think>)", text):
            self.add(part, part in ("｜DSML｜", "<think>", "</think>"))

    def assistant(self, text: str) -> None:
        for part in re.split(r"(<｜/?(?:ref|box|point|polygon)｜>)", text):
            self.add(part, bool(re.fullmatch(r"<｜/?(?:ref|box|point|polygon)｜>", part)))

    def ids(self) -> tuple[int, ...]:
        ordinary = getattr(self.tokenizer, "encode_ordinary", None)
        result = []
        for text, special in self.parts:
            result.extend(ordinary(text) if ordinary and not special
                          else self.tokenizer.encode(text, add_special_tokens=False))
        return tuple(result)


def _text(content, prompt: _Prompt) -> None:
    if isinstance(content, str):
        prompt.add(content)
    elif content:
        for part in content:
            if part["type"] == "text":
                prompt.add(part["text"])
            else:
                prompt.add("<｜deepseek_image｜>", True)


def _normalize_deepseek(messages: list[dict]) -> list[dict]:
    messages = copy.deepcopy(messages)
    # Results retain their positions but follow the preceding assistant's call order.
    order: dict[str, int] = {}
    i = 0
    while i < len(messages):
        m = messages[i]
        if m["role"] == "assistant" and m.get("tool_calls"):
            order = {call["id"]: n for n, call in enumerate(m["tool_calls"])}
        if m["role"] in ("user", "tool"):
            end = i
            while end < len(messages) and messages[end]["role"] in ("user", "tool"):
                end += 1
            slots = [n for n in range(i, end) if messages[n]["role"] == "tool"]
            results = sorted((messages[n] for n in slots), key=lambda m: order.get(m["tool_call_id"], 0))
            for n, result in zip(slots, results):
                messages[n] = result
            i = end
        else:
            i += 1
    return messages


class DeepSeekV41ChatEncoder:
    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer

    def encode(
        self,
        messages: list[ChatMessage],
        tools: list[Tool] | None,
        tool_choice: Literal["none", "auto", "required"] | NamedToolChoice | None,
        reasoning_effort: ReasoningEffort | None,
    ) -> EncodedPrompt:
        messages, tools = _inputs(messages, tools, tool_choice)
        images = _images(messages, True)
        messages = _normalize_deepseek(messages)
        thinking = reasoning_effort != "none"
        if tools and messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": ""})
        prompt = _Prompt(self._tokenizer)
        prompt.add("<｜begin▁of▁sentence｜>", True)
        previous = None
        for index, message in enumerate(messages):
            role = message["role"]
            if index == 0 and (thinking or role == "system"):
                prompt.add("<｜System｜>", True)
            if index == 0 and thinking:
                # Published recipe tiers, not invented token budgets. Medium uses
                # the release default until the product decision D-9 is made.
                score = 50 if reasoning_effort == "low" else 75
                prompt.add(f"Reasoning Effort: {score} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
            if role == "system":
                if index > 0:
                    prompt.add("<｜System｜>", True)
                _text(message.get("content"), prompt)
                if index == 0 and tools:
                    prompt.add("\n\n")
                    prompt.template(_DS_TOOL_INSTRUCTIONS)
                    schemas = [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
                                "parameters": t["function"].get("parameters", {})} for t in tools]
                    prompt.add("\n".join(json.dumps(t, ensure_ascii=False) for t in schemas))
                    prompt.add("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n")
            elif role in ("user", "tool"):
                prompt.add("\n\n" if previous in ("user", "tool") else "<｜User｜>", previous not in ("user", "tool"))
                if role == "tool":
                    prompt.add("<tool_result>")
                _text(message.get("content"), prompt)
                if role == "tool":
                    prompt.add("</tool_result>")
            else:
                prompt.add("<｜Assistant｜>", True)
                if thinking and tools and index > 0:
                    prompt.add("<think>", True)
                    prompt.assistant(message.get("reasoning_content", ""))
                prompt.add("</think>", True)
                content = message.get("content") or ""
                if isinstance(content, list):
                    content = "".join(part["text"] for part in content)
                prompt.assistant(content)
                calls = message.get("tool_calls") or []
                if calls:
                    prompt.template("\n\n<｜DSML｜ calls>\n")
                    for n, call in enumerate(calls):
                        if n:
                            prompt.add("\n")
                        function = call["function"]
                        prompt.template('<｜DSML｜ invoke name="')
                        prompt.add(function["name"] + '">\n')
                        try:
                            arguments = json.loads(function["arguments"])
                            if not isinstance(arguments, dict):
                                raise ValueError("arguments are not an object")
                        except ValueError:
                            arguments = {"arguments": function["arguments"]}
                        for k, (key, value) in enumerate(arguments.items()):
                            if k:
                                prompt.add("\n")
                            prompt.template('<｜DSML｜ parameter name="')
                            prompt.add(key + '" string="' + ("true" if isinstance(value, str) else "false") + '">')
                            prompt.add(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
                            prompt.template("</｜DSML｜ parameter>")
                        prompt.template("\n</｜DSML｜ invoke>")
                    prompt.template("\n</｜DSML｜ calls>")
                prompt.add("<｜end▁of▁sentence｜>", True)
            previous = role
        prompt.add("<｜Assistant｜>", True)
        prompt.add("<think>" if thinking else "</think>", True)
        return EncodedPrompt(prompt.ids(), images, thinking)


class GLM53ChatEncoder:
    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer

    def encode(
        self,
        messages: list[ChatMessage],
        tools: list[Tool] | None,
        tool_choice: Literal["none", "auto", "required"] | NamedToolChoice | None,
        reasoning_effort: ReasoningEffort | None,
    ) -> EncodedPrompt:
        messages, tools = _inputs(messages, tools, tool_choice)
        _images(messages, False)
        for message in messages:
            for call in message.get("tool_calls", []):
                arguments = call["function"]["arguments"]
                parsed = json.loads(arguments)
                if not isinstance(parsed, dict):
                    raise ValueError("tool call arguments must be a JSON object")
                call["function"]["arguments"] = parsed
        kwargs = {"tools": tools, "add_generation_prompt": True, "tokenize": True}
        if reasoning_effort in ("low", "high"):
            kwargs["reasoning_effort"] = reasoning_effort
        ids = list(self._tokenizer.apply_chat_template(messages, **kwargs))
        thinking = reasoning_effort != "none"
        # The published GLM template always prefills <think>.
        if not thinking:
            ids.extend(self._tokenizer.encode("</think>", add_special_tokens=False))
        return EncodedPrompt(tuple(ids), (), thinking)


class KimiK3ChatEncoder:
    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer

    def encode(
        self,
        messages: list[ChatMessage],
        tools: list[Tool] | None,
        tool_choice: Literal["none", "auto", "required"] | NamedToolChoice | None,
        reasoning_effort: ReasoningEffort | None,
    ) -> EncodedPrompt:
        messages, tools = _inputs(messages, tools, tool_choice)
        images = _images(messages, True)
        thinking = reasoning_effort != "none"
        kwargs = {"tools": tools, "add_generation_prompt": True, "tokenize": True, "thinking": thinking}
        if reasoning_effort in ("low", "high"):
            kwargs["thinking_effort"] = reasoning_effort
        ids = self._tokenizer.apply_chat_template(messages, **kwargs)
        return EncodedPrompt(tuple(ids), images, thinking)


CHAT_ENCODERS: dict[str, type[ChatEncoder]] = {
    "deepseek_v4_1": DeepSeekV41ChatEncoder,
    "glm_5_3": GLM53ChatEncoder,
    "kimi_k3": KimiK3ChatEncoder,
}
