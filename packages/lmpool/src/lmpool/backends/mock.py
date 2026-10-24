from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from lmpool.backends.base import BackendError, BackendResult, create_usage
from lmpool.batch.protocol import BatchItem
from lmpool.contracts import ProviderCall
from lmpool.errors import FailureKind
from lmpool.model import ModelSpec
from lmpool.response import Usage

if TYPE_CHECKING:
    from lmpool.batch.models import ProviderBatchRef
    from lmpool.batch.protocol import BatchProviderResults
    from lmpool.model import BatchLimits

MockResponder = Callable[[ProviderCall], str | Awaitable[str]]
BatchMockResponder = Callable[[BatchItem, ModelSpec], str]


@dataclass(slots=True)
class MockCall:
    index: int
    part_id: str | None
    model_name: str


@dataclass(slots=True)
class MockBackend:
    content: str | None = None
    content_template: str = "mock:{model}:{part_id}:{index}"
    usage: Usage | None = None
    delay: float = 0.0
    failures_before_success: int = 0
    fail_for_part_ids: Iterable[str] = field(default_factory=tuple)
    failure_counts: Mapping[str, int] = field(default_factory=dict)
    responder: MockResponder | None = None
    batch_responder: BatchMockResponder | None = None
    _lock: asyncio.Lock = field(init=False, repr=False)
    _calls: list[MockCall] = field(init=False, repr=False)
    _fail_for_part_ids: set[str] = field(init=False, repr=False)
    _remaining_failures: dict[str, int] = field(init=False, repr=False)
    _batch_submissions: dict[str, tuple[ProviderBatchRef, tuple[BatchItem, ...], ModelSpec]] = (
        field(init=False, repr=False)
    )

    def __post_init__(self) -> None:
        self._lock = asyncio.Lock()
        self._calls: list[MockCall] = []
        self._fail_for_part_ids = set(self.fail_for_part_ids)
        self._remaining_failures = {"__all__": self.failures_before_success}
        self._remaining_failures.update(dict(self.failure_counts))
        self._batch_submissions = {}

    def encode_request_line(self, call: ProviderCall, *, custom_id: str) -> bytes:
        import json

        from lmpool.backends._openai_format import normalize_openai_request

        envelope = {
            "custom_id": custom_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": normalize_openai_request(call),
        }
        return json.dumps(envelope, separators=(",", ":"), ensure_ascii=False).encode()

    def effective_limits(self, model_spec: ModelSpec) -> BatchLimits:
        assert model_spec.batch is not None
        return model_spec.batch.limits

    async def find_submission(
        self, submission_key: str, model_spec: ModelSpec
    ) -> ProviderBatchRef | None:
        stored = self._batch_submissions.get(submission_key)
        return None if stored is None else stored[0]

    async def submit(
        self, items: Sequence[BatchItem], model_spec: ModelSpec, *, submission_key: str
    ) -> ProviderBatchRef:
        from lmpool.batch.models import ProviderBatchRef

        ref = ProviderBatchRef(
            provider="mock",
            pool_model_name=model_spec.name,
            provider_model=model_spec.model,
            submission_key=submission_key,
            external_batch_id=f"mock-{len(self._batch_submissions)}",
            input_file_id=None,
            status="queued",
            raw_status="queued",
            request_count=len(items),
        )
        self._batch_submissions[submission_key] = (ref, tuple(items), model_spec)
        return ref

    async def refresh(self, ref: ProviderBatchRef, model_spec: ModelSpec) -> ProviderBatchRef:
        return replace(ref, status="completed", raw_status="completed")

    async def results(self, ref: ProviderBatchRef, model_spec: ModelSpec) -> BatchProviderResults:
        from lmpool.batch.protocol import BatchProviderResult, BatchProviderResults

        stored = self._batch_submissions[ref.submission_key]
        results = []
        for index, item in enumerate(stored[1]):
            content = (
                self.batch_responder(item, model_spec)
                if self.batch_responder is not None
                else self.content
                if self.content is not None
                else self.content_template.format(
                    model=model_spec.model,
                    part_id=item.work_unit_id,
                    index=index,
                    chunk_index="",
                )
            )
            results.append(
                BatchProviderResult(
                    custom_id=item.custom_id,
                    content=content,
                    usage=self.usage or create_usage(),
                    model_name=model_spec.model,
                    raw_metadata={"backend": "mock", "work_unit_id": item.work_unit_id},
                )
            )
        return BatchProviderResults(successes=tuple(results))

    async def cancel(self, ref: ProviderBatchRef, model_spec: ModelSpec) -> ProviderBatchRef:
        return replace(ref, status="cancelled", raw_status="cancelled")

    def trace_payload(self, call: ProviderCall) -> Mapping[str, object]:
        from lmpool.backends._openai_format import normalize_openai_request

        return normalize_openai_request(call)

    async def complete(self, call: ProviderCall) -> BackendResult:
        started = time.perf_counter()
        part_id = call.part_id
        model_name = call.model
        mock_call = await self._start_call(part_id=part_id, model_name=model_name)
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        if self._should_fail(part_id):
            raise BackendError(
                f"Mock backend configured failure for part {part_id or '<single>'}",
                classification=FailureKind.TRANSIENT,
            )
        content = await self._content(call, mock_call)
        return BackendResult(
            content=content,
            usage=self.usage if self.usage is not None else create_usage(),
            model_name=model_name,
            latency=time.perf_counter() - started,
            raw_metadata={
                "backend": "mock",
                "call_index": mock_call.index,
                "part_id": part_id,
            },
        )

    async def _start_call(self, part_id: str | None, model_name: str) -> MockCall:
        async with self._lock:
            call = MockCall(
                index=len(self._calls),
                part_id=part_id,
                model_name=model_name,
            )
            self._calls.append(call)
            return call

    def _should_fail(self, part_id: str | None) -> bool:
        if part_id in self._fail_for_part_ids:
            return True
        keys = [part_id, "__all__"] if part_id is not None else ["__all__"]
        for key in keys:
            remaining = self._remaining_failures.get(key)
            if remaining is not None and remaining > 0:
                self._remaining_failures[key] = remaining - 1
                return True
        return False

    async def _content(self, call: ProviderCall, mock_call: MockCall) -> str:
        if self.responder is not None:
            value = self.responder(call)
            if inspect.isawaitable(value):
                return str(await value)
            return str(value)
        if self.content is not None:
            return self.content
        part_id = mock_call.part_id or "single"
        return self.content_template.format(
            model=mock_call.model_name,
            part_id=part_id,
            index=mock_call.index,
            chunk_index=call.chunk_index if call.chunk_index is not None else "",
        )
