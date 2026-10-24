"""Incremental output parsers: split decoded text into reasoning / content / tool calls.

Parsers are stateful per request and fed text deltas in order; they never see token ids, so they
work identically behind any engine and behind the router.
"""

from __future__ import annotations

import ast
import json
import re
import uuid
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class ReasoningSplit:
    reasoning: str  # text inside the thinking block
    content: str  # text after it


@dataclass(frozen=True, slots=True)
class ToolCallFragment:
    index: int  # position of the call within this response
    call_id: str | None  # set on the first fragment of a call
    name: str | None  # set on the first fragment of a call
    arguments: str  # JSON text fragment; concatenating all fragments of one index gives valid JSON


@dataclass(frozen=True, slots=True)
class ToolSplit:
    content: str  # text that is not part of any call
    calls: tuple[ToolCallFragment, ...]


class ReasoningParser(Protocol):
    def feed(self, text: str) -> ReasoningSplit: ...

    def finish(self) -> ReasoningSplit:
        """Flush buffered text (e.g. a partial end-of-thinking marker) at end of generation."""
        ...


class ToolCallParser(Protocol):
    def feed(self, text: str) -> ToolSplit: ...

    def finish(self) -> ToolSplit: ...


def _holdback(text: str, markers: tuple[str, ...]) -> int:
    return max((n for marker in markers for n in range(1, min(len(text), len(marker) - 1) + 1)
                if text.endswith(marker[:n])), default=0)


THINK_OPEN = "<|open|>think<|sep|>"
THINK_CLOSE = "<|close|>think<|sep|>"
RESPONSE_OPEN = "<|open|>response<|sep|>"
RESPONSE_CLOSE = "<|close|>response<|sep|>"
TOOLS_OPEN = "<|open|>tools<|sep|>"
TOOLS_CLOSE = "<|close|>tools<|sep|>"
MESSAGE_CLOSE = "<|close|>message<|sep|>"


class _Reasoning:
    open_marker = "<think>"
    close_marker = "</think>"
    wrappers: tuple[str, ...] = ()
    exits: tuple[str, ...] = ()

    def __init__(self, thinking: bool) -> None:
        self._thinking = thinking
        self._reasoning_done = False
        self._passthrough = False
        self._pending = ""
        self._done = False

    def feed(self, text: str) -> ReasoningSplit:
        if self._done:
            raise ValueError("parser is finished")
        self._pending += text
        reasoning, content = [], []
        while self._pending:
            if self._passthrough or (self._reasoning_done and not self.wrappers):
                content.append(self._pending)
                self._pending = ""
                break
            markers = ((self.open_marker, self.close_marker) if not self._reasoning_done else ()) + self.wrappers + self.exits
            hits = [(self._pending.find(m), m) for m in markers if m in self._pending]
            if not hits:
                held = _holdback(self._pending, markers)
                end = len(self._pending) - held
                (reasoning if self._thinking else content).append(self._pending[:end])
                self._pending = self._pending[end:]
                break
            pos, marker = min(hits)
            (reasoning if self._thinking else content).append(self._pending[:pos])
            self._pending = self._pending[pos + len(marker):]
            if marker == self.close_marker or marker in self.exits:
                self._thinking = False
                self._reasoning_done = True
                if marker == TOOLS_OPEN:
                    self._passthrough = True
            elif marker == self.open_marker:
                self._thinking = True
            if marker in self.exits and marker not in self.wrappers:
                content.append(marker)
        return ReasoningSplit("".join(reasoning), "".join(content))

    def finish(self) -> ReasoningSplit:
        text, self._pending = self._pending, ""
        self._done = True
        return ReasoningSplit(text if self._thinking else "", "" if self._thinking else text)


class DeepSeekV41ReasoningParser(_Reasoning):
    exits = ("<｜DSML｜",)


class GLM53ReasoningParser(_Reasoning):
    exits = ("<tool_call>",)


class KimiK3ReasoningParser(_Reasoning):
    open_marker = THINK_OPEN
    close_marker = THINK_CLOSE
    wrappers = (RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE)
    exits = (RESPONSE_OPEN, TOOLS_OPEN)

    def __init__(self, thinking: bool) -> None:
        super().__init__(thinking)
        # A bare response-close proves K3 skipped its prefilled think channel.
        # Delay implicit reasoning until its channel is known; emitted deltas
        # cannot be retracted or duplicated as content later.
        self._undecided = thinking
        self._probe = ""

    def feed(self, text: str) -> ReasoningSplit:
        if not self._undecided:
            return super().feed(text)
        self._probe += text
        boundaries = (THINK_OPEN, THINK_CLOSE, RESPONSE_OPEN, RESPONSE_CLOSE, TOOLS_OPEN)
        hits = [(self._probe.find(m), m) for m in boundaries if m in self._probe]
        if not hits:
            return ReasoningSplit("", "")
        _, boundary = min(hits)
        self._undecided = False
        if boundary == RESPONSE_CLOSE:
            self._thinking = False
            self._reasoning_done = True
        text, self._probe = self._probe, ""
        return super().feed(text)

    def finish(self) -> ReasoningSplit:
        if self._undecided:
            self._undecided = False
            text, self._probe = self._probe, ""
            split = super().feed(text)
            tail = super().finish()
            return ReasoningSplit(split.reasoning + tail.reasoning, split.content + tail.content)
        return super().finish()


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _value(raw: str) -> object:
    try:
        return json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (ValueError, TypeError):
        return raw


def _attrs(text: str) -> dict[str, str]:
    return {k: v.replace("&quot;", '"').replace("&amp;", "&")
            for k, v in re.findall(r'(\w+)="([^"]*)"', text)}


class _Tools:
    """Buffer one call until closed; completed calls are atomic JSON fragments.

    Keeping incomplete calls private avoids inventing arguments for truncated output.
    Plain prose is emitted immediately except for a potential marker suffix.
    """
    start: str
    end: str
    wrappers: tuple[str, ...] = ()
    section: tuple[str, str] | None = None
    trim_separator = False

    def __init__(self) -> None:
        self._pending = ""
        self._inside = False
        self._in_section = False
        self._index = 0
        self._done = False

    def feed(self, text: str) -> ToolSplit:
        if self._done:
            raise ValueError("parser is finished")
        self._pending += text
        content, calls = [], []
        markers = (self.start,) + self.wrappers
        while self._pending:
            if self._inside:
                match = self._complete(self._pending)
                if match is None:
                    break
                raw, consumed = match
                self._pending = self._pending[consumed:]
                self._inside = False
                try:
                    name, arguments = self._decode(raw)
                    if name:
                        calls.append(ToolCallFragment(self._index, "call_" + uuid.uuid4().hex, name, arguments))
                        self._index += 1
                except (ValueError, KeyError, TypeError):
                    # Drop malformed calls, as the upstream detectors do. Never leak markup.
                    pass
                continue
            hits = [(self._pending.find(m), m) for m in markers if m in self._pending]
            if not hits:
                held = _holdback(self._pending, markers + tuple("\n\n" + m for m in markers)
                                 if self.trim_separator else markers)
                end = len(self._pending) - held
                if not self._in_section:
                    content.append(self._pending[:end])
                self._pending = self._pending[end:]
                break
            pos, marker = min(hits)
            if not self._in_section:
                before = self._pending[:pos]
                content.append(before.removesuffix("\n\n") if self.trim_separator else before)
            if self.section:
                if marker == self.section[0]:
                    self._in_section = True
                elif marker == self.section[1]:
                    self._in_section = False
            if marker == self.start:
                self._pending = self._pending[pos:]
                self._inside = True
            else:
                self._pending = self._pending[pos + len(marker):]
        return ToolSplit("".join(content), tuple(calls))

    def _complete(self, text: str) -> tuple[str, int] | None:
        end = text.find(self.end)
        if end < 0:
            return None
        end += len(self.end)
        return text[:end], end

    def finish(self) -> ToolSplit:
        text = "" if self._inside or self._in_section else self._pending
        self._pending = ""
        self._done = True
        return ToolSplit(text, ())


class DeepSeekV41ToolCallParser(_Tools):
    start = "<｜DSML｜ invoke"
    end = "</｜DSML｜ invoke>"
    wrappers = ("<｜DSML｜ calls>", "</｜DSML｜ calls>")
    section = wrappers
    trim_separator = True

    def _complete(self, text: str) -> tuple[str, int] | None:
        header = text.find(">")
        if header >= 0 and text[:header].endswith("/"):
            return text[:header + 1], header + 1
        return super()._complete(text)

    def _decode(self, text: str) -> tuple[str, str]:
        header, body = text.split(">", 1)
        name = _attrs(header)["name"].strip()
        body = body.removesuffix(self.end).strip()
        if body.startswith("{"):
            args = json.loads(body)
            if not isinstance(args, dict):
                raise ValueError("arguments must be an object")
            return name, _json(args)
        pattern = r'<｜DSML｜ parameter\s+name="([^"]+)"\s+string="([^"]+)"\s*>(.*?)</｜DSML｜ parameter>'
        args = {}
        for m in re.finditer(pattern, body, re.DOTALL):
            args[m[1]] = m[3].strip() if m[2] == "true" else _value(m[3].strip())
        if re.sub(pattern, "", body, flags=re.DOTALL).strip():
            raise ValueError("malformed parameters")
        return name, _json(args)


class GLM53ToolCallParser(_Tools):
    start = "<tool_call>"
    end = "</tool_call>"

    def _decode(self, text: str) -> tuple[str, str]:
        body = text[len(self.start):-len(self.end)]
        name, _, rest = body.partition("<arg_key>")
        args = {}
        if rest:
            rest = "<arg_key>" + rest
            pattern = r"<arg_key>(.*?)</arg_key>(?:\\n|\s)*<arg_value>(.*?)</arg_value>"
            for m in re.finditer(pattern, rest, re.DOTALL):
                value = _value(m[2])
                if value == m[2]:
                    try:
                        parsed = ast.literal_eval(m[2])
                        _json(parsed)
                        value = parsed
                    except (ValueError, SyntaxError, TypeError):
                        pass
                args[m[1].strip()] = value
            if re.sub(pattern, "", rest, flags=re.DOTALL).strip():
                raise ValueError("malformed parameters")
        return name.strip(), _json(args)


class KimiK3ToolCallParser(_Tools):
    start = "<|open|>call "
    end = "<|close|>call<|sep|>"
    wrappers = (TOOLS_OPEN, TOOLS_CLOSE, RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE)
    section = (TOOLS_OPEN, TOOLS_CLOSE)

    def _decode(self, text: str) -> tuple[str, str]:
        header, body = text.split("<|sep|>", 1)
        name = _attrs(header)["tool"]
        pattern = r'<\|open\|>argument\s+(.*?)<\|sep\|>(.*?)<\|close\|>argument<\|sep\|>'
        args = {}
        for m in re.finditer(pattern, body.removesuffix(self.end), re.DOTALL):
            attrs = _attrs(m[1])
            args[attrs.get("key", "")] = m[2] if attrs.get("type", "string") == "string" else _value(m[2])
        return name, _json(args)


REASONING_PARSERS: dict[str, type[ReasoningParser]] = {
    "deepseek_v4_1": DeepSeekV41ReasoningParser,
    "glm_5_3": GLM53ReasoningParser,
    "kimi_k3": KimiK3ReasoningParser,
}

TOOL_PARSERS: dict[str, type[ToolCallParser]] = {
    "deepseek_v4_1": DeepSeekV41ToolCallParser,
    "glm_5_3": GLM53ToolCallParser,
    "kimi_k3": KimiK3ToolCallParser,
}
