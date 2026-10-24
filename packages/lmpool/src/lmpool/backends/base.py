from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from lmpool.contracts import ProviderCall
from lmpool.errors import BackendError
from lmpool.response import Usage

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


@dataclass(frozen=True, slots=True)
class StreamChunk:
    text: str


@dataclass(frozen=True, slots=True)
class StreamEnd:
    usage: Usage | None = None
    model_name: str | None = None
    finish_reason: str | None = None
    raw_metadata: JsonMapping = field(default_factory=dict)


StreamEvent = StreamChunk | StreamEnd


@runtime_checkable
class Backend(Protocol):
    async def complete(self, call: ProviderCall) -> BackendResult:
        ...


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
