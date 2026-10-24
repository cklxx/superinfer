"""Chat encoding: OpenAI-shaped messages -> prompt token ids, one encoder per model family.

DeepSeek-V4.1's encoder must produce the same tokens as deepseek-recipe (doc/inference_deployment_qa.md),
which segments on special tokens so user text cannot inject them.
"""

from __future__ import annotations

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


class DeepSeekV41ChatEncoder:
    def __init__(self, tokenizer: Tokenizer) -> None:
        raise NotImplementedError("group B")

    def encode(
        self,
        messages: list[ChatMessage],
        tools: list[Tool] | None,
        tool_choice: Literal["none", "auto", "required"] | NamedToolChoice | None,
        reasoning_effort: ReasoningEffort | None,
    ) -> EncodedPrompt:
        raise NotImplementedError("group B")


class GLM53ChatEncoder:
    def __init__(self, tokenizer: Tokenizer) -> None:
        raise NotImplementedError("group B")

    def encode(
        self,
        messages: list[ChatMessage],
        tools: list[Tool] | None,
        tool_choice: Literal["none", "auto", "required"] | NamedToolChoice | None,
        reasoning_effort: ReasoningEffort | None,
    ) -> EncodedPrompt:
        raise NotImplementedError("group B")


class KimiK3ChatEncoder:
    def __init__(self, tokenizer: Tokenizer) -> None:
        raise NotImplementedError("group B")

    def encode(
        self,
        messages: list[ChatMessage],
        tools: list[Tool] | None,
        tool_choice: Literal["none", "auto", "required"] | NamedToolChoice | None,
        reasoning_effort: ReasoningEffort | None,
    ) -> EncodedPrompt:
        raise NotImplementedError("group B")


CHAT_ENCODERS: dict[str, type[ChatEncoder]] = {
    "deepseek_v4_1": DeepSeekV41ChatEncoder,
    "glm_5_3": GLM53ChatEncoder,
    "kimi_k3": KimiK3ChatEncoder,
}
