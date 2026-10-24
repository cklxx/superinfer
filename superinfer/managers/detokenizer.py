"""Per-request UTF-8 decoding and stop-string holdback."""
from __future__ import annotations

import codecs

from superinfer.models.tokenizer import Tokenizer


class IncrementalDetokenizer:
    """Turns token bytes into text without splitting a UTF-8 code point."""

    def __init__(self, tokenizer: Tokenizer, skip_special_tokens: bool) -> None:
        self._tokenizer = tokenizer
        self._skip_special_tokens = skip_special_tokens
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._finished = False

    def feed(self, token_ids: tuple[int, ...]) -> str:
        """Append tokens; return the newly completed text (possibly empty)."""
        if self._finished:
            raise ValueError("detokenizer is finished")
        data = bytearray()
        for token_id in token_ids:
            if self._skip_special_tokens and not self._tokenizer.decode([token_id], skip_special_tokens=True):
                continue
            data.extend(self._tokenizer.token_to_bytes(token_id))
        return self._decoder.decode(bytes(data), final=False)

    def finish(self) -> str:
        """Flush trailing incomplete bytes with U+FFFD replacement, once."""
        if self._finished:
            return ""
        self._finished = True
        return self._decoder.decode(b"", final=True)


def _prefix_suffix_length(text: str, markers: tuple[str, ...]) -> int:
    return max((n for marker in markers for n in range(1, min(len(text), len(marker) - 1) + 1)
                if text.endswith(marker[:n])), default=0)


class StopStringMatcher:
    """Retain suffixes that might complete a stop string in the next delta."""

    def __init__(self, stop: tuple[str, ...]) -> None:
        self._stop = tuple(dict.fromkeys(stop))
        self._pending = ""
        self._matched = False

    def feed(self, text: str) -> tuple[str, bool]:
        """Return safe text and whether a stop matched; discard everything after it."""
        if self._matched:
            return "", True
        self._pending += text
        positions = [(self._pending.find(s) + len(s), self._pending.find(s))
                     for s in self._stop if s in self._pending]
        if positions:
            safe = self._pending[:min(positions)[1]]
            self._pending = ""
            self._matched = True
            return safe, True
        held = _prefix_suffix_length(self._pending, self._stop)
        end = len(self._pending) - held
        safe, self._pending = self._pending[:end], self._pending[end:]
        return safe, False

    def finish(self) -> str:
        """Release held text unless a stop already matched."""
        safe, self._pending = self._pending, ""
        return safe
