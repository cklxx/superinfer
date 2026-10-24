"""The tokenizer surface the server layer uses. Engines never see text."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Tokenizer(Protocol):
    @property
    def vocab_size(self) -> int: ...

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        """Every id that ends generation (EOS plus family-specific end-of-turn ids)."""
        ...

    def encode(self, text: str, add_special_tokens: bool) -> list[int]: ...

    def decode(self, token_ids: list[int], skip_special_tokens: bool) -> str: ...

    def token_to_bytes(self, token_id: int) -> bytes:
        """Raw bytes of one token, for logprob `bytes` fields and UTF-8-safe incremental decoding."""
        ...


class ByteTokenizer:
    """One token per UTF-8 byte (ids 0..255), EOS = 256. Used with StubEngine; needs no files."""

    EOS = 256

    @property
    def vocab_size(self) -> int:
        return 257

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        return (self.EOS,)

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int], skip_special_tokens: bool) -> str:
        return bytes(t for t in token_ids if t < 256).decode("utf-8", errors="replace")

    def token_to_bytes(self, token_id: int) -> bytes:
        return bytes([token_id]) if token_id < 256 else b""


def load_hf_tokenizer(path: str, trust_remote_code: bool) -> Tokenizer:
    """Wrap a plain Hugging Face tokenizer (GLM-5.3, Kimi-K3).

    DeepSeek-V4.1 does not come through here: with `--engine deepinfer` the server takes its tokenizer
    from `superinfer.engine.deepinfer_adapter.load_tokenizer`, so the release BOS/PAD/multimodal
    fixups in `deepinfer.hugging_face.tokenizer` match the engine exactly."""
    raise NotImplementedError("group B")
