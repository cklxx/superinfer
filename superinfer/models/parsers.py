"""Incremental output parsers: split decoded text into reasoning / content / tool calls.

Parsers are stateful per request and fed text deltas in order; they never see token ids, so they
work identically behind any engine and behind the router.
"""

from __future__ import annotations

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


class DeepSeekV41ReasoningParser:
    def __init__(self, thinking: bool) -> None:
        raise NotImplementedError("group B")

    def feed(self, text: str) -> ReasoningSplit:
        raise NotImplementedError("group B")

    def finish(self) -> ReasoningSplit:
        raise NotImplementedError("group B")


class DeepSeekV41ToolCallParser:
    def __init__(self) -> None:
        raise NotImplementedError("group B")

    def feed(self, text: str) -> ToolSplit:
        raise NotImplementedError("group B")

    def finish(self) -> ToolSplit:
        raise NotImplementedError("group B")


class GLM53ReasoningParser:
    def __init__(self, thinking: bool) -> None:
        raise NotImplementedError("group B")

    def feed(self, text: str) -> ReasoningSplit:
        raise NotImplementedError("group B")

    def finish(self) -> ReasoningSplit:
        raise NotImplementedError("group B")


class GLM53ToolCallParser:
    def __init__(self) -> None:
        raise NotImplementedError("group B")

    def feed(self, text: str) -> ToolSplit:
        raise NotImplementedError("group B")

    def finish(self) -> ToolSplit:
        raise NotImplementedError("group B")


class KimiK3ReasoningParser:
    def __init__(self, thinking: bool) -> None:
        raise NotImplementedError("group B")

    def feed(self, text: str) -> ReasoningSplit:
        raise NotImplementedError("group B")

    def finish(self) -> ReasoningSplit:
        raise NotImplementedError("group B")


class KimiK3ToolCallParser:
    def __init__(self) -> None:
        raise NotImplementedError("group B")

    def feed(self, text: str) -> ToolSplit:
        raise NotImplementedError("group B")

    def finish(self) -> ToolSplit:
        raise NotImplementedError("group B")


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
