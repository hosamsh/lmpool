
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from lmpool.planning.estimator import (
    DEFAULT_MESSAGE_OVERHEAD_TOKENS,
    DEFAULT_REPLY_OVERHEAD_TOKENS,
)

if TYPE_CHECKING:
    from lmpool.request import Message, Part

DEFAULT_ENCODING = "o200k_base"


@lru_cache(maxsize=8)
def _encoding_for(name: str) -> Any:
    try:
        import tiktoken
    except ImportError as exc:
        raise ImportError(
            "TiktokenEstimator requires the 'tiktoken' package: "
            "reinstall lmpool with its declared dependencies"
        ) from exc
    return tiktoken.get_encoding(name)


@dataclass(frozen=True, slots=True)
class TiktokenEstimator:
    encoding_name: str = DEFAULT_ENCODING
    message_overhead_tokens: int = DEFAULT_MESSAGE_OVERHEAD_TOKENS
    reply_overhead_tokens: int = DEFAULT_REPLY_OVERHEAD_TOKENS
    _encoding: Any = field(init=False, default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_encoding", _encoding_for(self.encoding_name))

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encoding.encode(text, disallowed_special=()))

    def count_message(self, message: Message) -> int:
        content = str(getattr(message, "content", ""))
        role = str(getattr(message, "role", ""))
        return self.message_overhead_tokens + self.count_text(role) + self.count_text(content)

    def count_messages(self, messages: Sequence[Message]) -> int:
        return sum(self.count_message(message) for message in messages) + self.reply_overhead_tokens

    def count_part(self, part: Part) -> int:
        return self.count_text(str(getattr(part, "content", "")))


__all__ = ["DEFAULT_ENCODING", "TiktokenEstimator"]
