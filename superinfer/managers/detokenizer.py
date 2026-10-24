"""Per-request incremental detokenization and stop-string matching.

DeepInfer emits one `RequestOutput` per token (or per accepted speculative token), so text is rebuilt
here, incrementally, in the HTTP process. Unlike SGLang there is no separate detokenizer process:
the engine workers already run in their own processes, and the per-token work left here is a dict
lookup plus a UTF-8 boundary check.
"""

from __future__ import annotations

from superinfer.models.tokenizer import Tokenizer


class IncrementalDetokenizer:
    """Turns a growing token sequence into text deltas without ever splitting a UTF-8 code point."""

    def __init__(self, tokenizer: Tokenizer, skip_special_tokens: bool) -> None:
        raise NotImplementedError("group B")

    def feed(self, token_ids: tuple[int, ...]) -> str:
        """Append tokens; return the newly completed text (possibly empty)."""
        raise NotImplementedError("group B")

    def finish(self) -> str:
        """Flush any trailing incomplete bytes (decoded with U+FFFD replacement)."""
        raise NotImplementedError("group B")


class StopStringMatcher:
    """Holds back the longest suffix that is a prefix of some stop string, so a stop string split
    across deltas is never partially emitted."""

    def __init__(self, stop: tuple[str, ...]) -> None:
        raise NotImplementedError("group B")

    def feed(self, text: str) -> tuple[str, bool]:
        """Return (text safe to emit, matched). After a match the emitted text excludes the stop string."""
        raise NotImplementedError("group B")

    def finish(self) -> str:
        """Release held-back text at end of generation."""
        raise NotImplementedError("group B")
