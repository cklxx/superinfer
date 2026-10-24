"""The tokenizer surface the server layer uses. Engines never see text."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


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
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    config_path = Path(path) / "tokenizer_config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    # Transformers 5 renamed its generic fast wrapper. The underlying tokenizer.json
    # is also loadable by the Transformers 4 fast wrapper without remote code.
    if config.get("tokenizer_class") == "TokenizersBackend":
        hf = PreTrainedTokenizerFast.from_pretrained(
            path, trust_remote_code=trust_remote_code, extra_special_tokens={},
            additional_special_tokens=config.get("extra_special_tokens", []),
        )
    else:
        hf = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
    generation_path = Path(path) / "generation_config.json"
    generation = json.loads(generation_path.read_text()) if generation_path.is_file() else {}
    return _HFTokenizer(hf, generation.get("eos_token_id"))


class _HFTokenizer:
    """Keep HF templates and exact byte-level / tiktoken decoding behind the seam."""

    def __init__(self, hf: Any, generation_eos: int | list[int] | None = None) -> None:
        self.hf = hf
        eos = [generation_eos] if isinstance(generation_eos, int) else list(generation_eos or [])
        if hf.eos_token_id is not None:
            eos.append(hf.eos_token_id)
        vocab = hf.get_vocab()
        eos.extend(vocab[t] for t in ("<|user|>", "<|observation|>", "<|end_of_msg|>", "[EOT]") if t in vocab)
        self._eos = tuple(dict.fromkeys(eos))
        self._ordinary_backend = None
        backend = getattr(hf, "backend_tokenizer", None)
        self._byte_decoder = getattr(hf, "byte_decoder", None)
        if backend is not None:
            from tokenizers import Tokenizer as BackendTokenizer
            config = json.loads(backend.to_str())
            # Recipe removes the entire added vocabulary for plain regions.
            config["added_tokens"] = []
            config["post_processor"] = None
            self._ordinary_backend = BackendTokenizer.from_str(json.dumps(config))
            if "ByteLevel" in json.dumps(config.get("decoder")):
                from transformers.convert_slow_tokenizer import bytes_to_unicode
                self._byte_decoder = {v: k for k, v in bytes_to_unicode().items()}
        self._added = hf.get_added_vocab()

    @property
    def vocab_size(self) -> int:
        return len(self.hf)

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        return self._eos

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return self.hf.encode(text, add_special_tokens=add_special_tokens)

    def encode_ordinary(self, text: str) -> list[int]:
        if self._ordinary_backend is not None:
            return self._ordinary_backend.encode(text, add_special_tokens=False).ids
        model = getattr(self.hf, "model", None)
        if hasattr(model, "encode_ordinary"):
            return model.encode_ordinary(text)
        return self.hf.encode(text, add_special_tokens=False, split_special_tokens=True)

    def apply_chat_template(self, *args: Any, **kwargs: Any) -> Any:
        return self.hf.apply_chat_template(*args, **kwargs)

    def decode(self, token_ids: list[int], skip_special_tokens: bool) -> str:
        return self.hf.decode(token_ids, skip_special_tokens=skip_special_tokens, clean_up_tokenization_spaces=False,
                              spaces_between_special_tokens=False)

    @lru_cache(maxsize=8192)
    def token_to_bytes(self, token_id: int) -> bytes:
        model = getattr(self.hf, "model", None)
        if hasattr(model, "decode_single_token_bytes"):
            return model.decode_single_token_bytes(token_id)
        token = self.hf.convert_ids_to_tokens(token_id)
        if token is None:
            raise ValueError(f"unknown token id {token_id}")
        if self._added.get(token) == token_id:
            return token.encode("utf-8")
        if self._byte_decoder is not None:
            return bytes(self._byte_decoder[c] for c in token)
        if len(token) == 6 and token.startswith("<0x") and token.endswith(">"):
            return bytes([int(token[3:5], 16)])
        return self.decode([token_id], skip_special_tokens=False).encode("utf-8")
