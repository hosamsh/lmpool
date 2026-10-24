
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

from lmpool.errors import ConfigurationError
from lmpool.validation import require_positive_int

if TYPE_CHECKING:
    from lmpool.config import PoolConfig
    from lmpool.request import Message, Part


_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)

DEFAULT_MESSAGE_OVERHEAD_TOKENS = 4
DEFAULT_REPLY_OVERHEAD_TOKENS = 3


@runtime_checkable
class TokenEstimator(Protocol):
    def count_text(self, text: str) -> int:
        pass

    def count_message(self, message: Message) -> int:
        pass

    def count_messages(self, messages: Sequence[Message]) -> int:
        pass

    def count_part(self, part: Part) -> int:
        pass


@dataclass(frozen=True, slots=True)
class HeuristicTokenEstimator:
    message_overhead_tokens: int = DEFAULT_MESSAGE_OVERHEAD_TOKENS
    reply_overhead_tokens: int = DEFAULT_REPLY_OVERHEAD_TOKENS
    chars_per_token: int = 4

    def __post_init__(self) -> None:
        require_positive_int(self.chars_per_token, "chars_per_token", error_cls=ValueError)

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        lexical_tokens = len(_TOKEN_PATTERN.findall(text))
        character_floor = math.ceil(len(text) / self.chars_per_token)
        return max(1, lexical_tokens, character_floor)

    def count_message(self, message: Message) -> int:
        content = str(getattr(message, "content", ""))
        role = str(getattr(message, "role", ""))
        return self.message_overhead_tokens + self.count_text(role) + self.count_text(content)

    def count_messages(self, messages: Sequence[Message]) -> int:
        return sum(self.count_message(message) for message in messages) + self.reply_overhead_tokens

    def count_part(self, part: Part) -> int:
        return self.count_text(str(getattr(part, "content", "")))


@dataclass(frozen=True, slots=True)
class CharacterTokenEstimator:
    chars_per_token: int = 1
    message_overhead_tokens: int = 0
    reply_overhead_tokens: int = 0

    def __post_init__(self) -> None:
        require_positive_int(self.chars_per_token, "chars_per_token", error_cls=ValueError)

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        return max(1, math.ceil(len(text) / self.chars_per_token))

    def count_message(self, message: Message) -> int:
        content = str(getattr(message, "content", ""))
        return self.message_overhead_tokens + self.count_text(content)

    def count_messages(self, messages: Sequence[Message]) -> int:
        return sum(self.count_message(message) for message in messages) + self.reply_overhead_tokens

    def count_part(self, part: Part) -> int:
        return self.count_text(str(getattr(part, "content", "")))


def build_estimator(config: PoolConfig) -> TokenEstimator:
    from lmpool.config import TokenizationKind
    from lmpool.planning.tiktoken_estimator import TiktokenEstimator

    if (
        config.tokenization.kind in {TokenizationKind.TIKTOKEN, TokenizationKind.HEURISTIC}
        and config.tokenization.options
    ):
        raise ConfigurationError(
            "built-in tokenization contains unsupported options: "
            + ", ".join(sorted(config.tokenization.options))
        )

    if config.tokenization.kind == TokenizationKind.TIKTOKEN:
        return TiktokenEstimator(
            encoding_name=config.tokenization.encoding,
            message_overhead_tokens=config.tokenization.message_overhead_tokens,
            reply_overhead_tokens=config.tokenization.reply_overhead_tokens,
        )
    if config.tokenization.kind == TokenizationKind.HEURISTIC:
        return HeuristicTokenEstimator(
            chars_per_token=config.tokenization.chars_per_token,
            message_overhead_tokens=config.tokenization.message_overhead_tokens,
            reply_overhead_tokens=config.tokenization.reply_overhead_tokens,
        )
    return _plugin_token_estimator(config.tokenization.kind, config.tokenization.options)


def _plugin_token_estimator(kind: str, options: Mapping[str, Any]) -> TokenEstimator:
    matches = [point for point in entry_points(group="lmpool.tokenizers") if point.name == kind]
    if not matches:
        raise ConfigurationError(f"No tokenizer plugin registered for kind {kind!r}")
    if len(matches) > 1:
        raise ConfigurationError(f"Multiple tokenizer plugins registered for kind {kind!r}")
    try:
        loaded = matches[0].load()
        estimator = loaded(options) if callable(loaded) else loaded
    except Exception as exc:
        raise ConfigurationError(f"Could not load tokenizer plugin {kind!r}: {exc}") from exc
    missing = [
        name
        for name in ("count_text", "count_message", "count_messages", "count_part")
        if not callable(getattr(estimator, name, None))
    ]
    if missing:
        raise ConfigurationError(
            f"Tokenizer plugin {kind!r} is missing callable methods: {', '.join(missing)}"
        )
    return cast(TokenEstimator, estimator)


__all__ = [
    "DEFAULT_MESSAGE_OVERHEAD_TOKENS",
    "DEFAULT_REPLY_OVERHEAD_TOKENS",
    "CharacterTokenEstimator",
    "HeuristicTokenEstimator",
    "TokenEstimator",
    "build_estimator",
]
