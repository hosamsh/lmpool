from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from lmpool.model import BatchLimits, ModelSpec
from lmpool.response import Usage

from .models import ProviderBatchListing, ProviderBatchRef, freeze

if TYPE_CHECKING:
    from lmpool.contracts import ProviderCall


@dataclass(frozen=True, slots=True)
class BatchItem:
    custom_id: str
    line: bytes
    work_unit_id: str
    estimated_input_tokens: int

    @property
    def wire_bytes(self) -> int:
        return len(self.line) + 1


@dataclass(frozen=True, slots=True)
class BatchProviderResult:
    custom_id: str
    content: str
    usage: Usage
    model_name: str
    raw_metadata: Mapping[str, Any] = field(default_factory=freeze)
    finish_reason: str | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class BatchProviderError:
    custom_id: str
    message: str
    usage: Usage | None = None
    finish_reason: str | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class BatchProviderResults:
    successes: tuple[BatchProviderResult, ...] = ()
    errors: tuple[BatchProviderError, ...] = ()


@runtime_checkable
class BatchBackend(Protocol):
    def encode_request_line(self, call: ProviderCall, *, custom_id: str) -> bytes: ...
    def effective_limits(self, model_spec: ModelSpec) -> BatchLimits: ...
    async def find_submission(
        self, submission_key: str, model_spec: ModelSpec
    ) -> ProviderBatchRef | None: ...
    async def submit(
        self, items: Sequence[BatchItem], model_spec: ModelSpec, *, submission_key: str
    ) -> ProviderBatchRef: ...
    async def refresh(self, ref: ProviderBatchRef, model_spec: ModelSpec) -> ProviderBatchRef: ...
    async def results(
        self, ref: ProviderBatchRef, model_spec: ModelSpec
    ) -> BatchProviderResults: ...
    async def cancel(self, ref: ProviderBatchRef, model_spec: ModelSpec) -> ProviderBatchRef: ...


@runtime_checkable
class BatchListingBackend(Protocol):
    async def list_recent_batches(
        self, *, created_since: datetime, max_batches: int
    ) -> tuple[ProviderBatchListing, ...]: ...

    async def cancel_listed_batch(self, batch: ProviderBatchListing) -> ProviderBatchListing: ...
