from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from lmpool.contracts import ProviderCall
from lmpool.errors import BackendError
from lmpool.response import Usage
from lmpool.structured import extract_finish_reason
from lmpool.telemetry import (
    extract_reasoning_tokens,
    sanitize_finish_reason,
    sanitize_reasoning_tokens,
    sanitize_response_metadata,
)

JsonMapping = Mapping[str, Any]

__all__ = [
    "Backend",
    "BackendError",
    "BackendResult",
    "JsonMapping",
    "StreamChunk",
    "StreamEnd",
    "StreamingBackend",
    "SupportsTracePayload",
    "create_usage",
]


@dataclass(frozen=True, slots=True)
class BackendResult:
    content: str
    usage: Usage
    model_name: str
    latency: float
    raw_metadata: JsonMapping = field(default_factory=dict)
    finish_reason: str | None = None
    reasoning_tokens: int | None = None

    def __post_init__(self) -> None:
        reason = sanitize_finish_reason(self.finish_reason) or extract_finish_reason(
            self.raw_metadata
        )
        count = sanitize_reasoning_tokens(self.reasoning_tokens)
        if count is None:
            count = extract_reasoning_tokens(self.raw_metadata)
        object.__setattr__(self, "finish_reason", reason)
        object.__setattr__(self, "reasoning_tokens", count)
        object.__setattr__(self, "raw_metadata", sanitize_response_metadata(self.raw_metadata))


@dataclass(frozen=True, slots=True)
class StreamChunk:
    text: str


@dataclass(frozen=True, slots=True)
class StreamEnd:
    usage: Usage | None = None
    model_name: str | None = None
    finish_reason: str | None = None
    raw_metadata: JsonMapping = field(default_factory=dict)
    reasoning_tokens: int | None = None


StreamEvent = StreamChunk | StreamEnd


@runtime_checkable
class Backend(Protocol):
    async def complete(self, call: ProviderCall) -> BackendResult: ...


@runtime_checkable
class StreamingBackend(Protocol):
    def stream(self, call: ProviderCall) -> AsyncIterator[StreamEvent]: ...


@runtime_checkable
class SupportsTracePayload(Protocol):
    def trace_payload(self, call: ProviderCall) -> JsonMapping: ...


def create_usage(
    input_tokens: int = 0,
    output_tokens: int = 0,
    cached_input_tokens: int = 0,
    cache_write_input_tokens: int = 0,
) -> Usage:
    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_input_tokens,
        cache_write_input_tokens=cache_write_input_tokens,
    )
