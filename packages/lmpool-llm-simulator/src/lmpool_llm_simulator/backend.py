
from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any, cast

from lmpool.backends.base import BackendResult, StreamChunk, StreamEnd
from lmpool.batch.models import ProviderBatchRef
from lmpool.batch.protocol import (
    BatchItem,
    BatchProviderError,
    BatchProviderResult,
    BatchProviderResults,
)
from lmpool.contracts import ProviderCall
from lmpool.errors import BackendError, ConfigurationError, FailureKind
from lmpool.logging import get_logger
from lmpool.model import BatchLimits, ModelSpec
from lmpool.response import Usage
from lmpool.serialization import canonical_hash, json_value

from .faults import ScriptedFault
from .fixtures import ScenarioSelection, ScriptedCase, ScriptedFixture, request_document
from .state import StateStore


class ScriptedBackend:
    def __init__(self) -> None:
        self._fixtures: dict[tuple[str, str], ScriptedFixture] = {}
        self._closed = False
        self.calls: list[tuple[str, str]] = []
        self.stream_events: list[str] = []
        self.active_calls = 0
        self.peak_calls = 0
        self._logger = get_logger("scripted", {"execution_kind": "fake"})

    async def resolve(
        self,
        model: str,
        document: Mapping[str, object],
        operation: str,
        *,
        record: bool = True,
    ) -> tuple[ScenarioSelection, ScriptedFixture, ScriptedCase, Mapping[str, Any]]:
        if self._closed:
            raise BackendError("scripted backend is closed", classification=FailureKind.STRUCTURAL)
        try:
            selection = ScenarioSelection.parse(model)
            key = (selection.fixture_package, selection.name)
            fixture = self._fixtures.get(key)
            if fixture is None:
                fixture = await asyncio.to_thread(
                    ScriptedFixture.load, selection.name, fixture_package=selection.fixture_package
                )
                self._fixtures[key] = fixture
            if fixture.fingerprint != selection.fingerprint:
                raise ConfigurationError(f"scripted fixture digest mismatch for {selection.name!r}")
            fingerprint = canonical_hash(document)
            case = next(
                (item for item in fixture.cases if item.request_fingerprint == fingerprint), None
            )
            if case is None:
                raise ConfigurationError(
                    f"no scripted request match in {selection.name!r}: {fingerprint}; "
                    "update and explicitly repin the example fixture"
                )
            self.calls.append((fixture.name, case.name))
            faults = case.faults
            if faults and selection.state is None:
                raise ConfigurationError("scripted fault progress requires an explicit state store")
            ordinal = 1
            if selection.state is not None and record:
                ordinal = await asyncio.to_thread(
                    StateStore(selection.state).record_call,
                    selection.scope,
                    selection.fingerprint,
                    fingerprint,
                    operation,
                    case.name,
                    case.model_name,
                )
            if record and ordinal <= len(faults):
                raise faults[ordinal - 1].error()
            receipt = {
                "backend": "scripted",
                "execution_kind": "fake",
                "scenario": fixture.name,
                "fixture_package": selection.fixture_package,
                "scenario_fingerprint": fixture.fingerprint,
                "case": case.name,
                "request_fingerprint": fingerprint,
                "operation": operation,
                "ordinal": ordinal,
            }
            return selection, fixture, case, receipt
        except (ConfigurationError, ValueError) as exc:
            raise BackendError(str(exc), classification=FailureKind.STRUCTURAL) from exc

    async def complete(self, call: ProviderCall) -> BackendResult:
        _, _, case, receipt = await self.resolve(call.model, request_document(call), "complete")
        self.active_calls += 1
        self.peak_calls = max(self.peak_calls, self.active_calls)
        try:
            delay = float(case.extra.get("delay_seconds", 0))
            if not math.isfinite(delay) or delay < 0:
                raise ConfigurationError("scripted delay must be finite and non-negative")
            if delay:
                await asyncio.sleep(delay)
            return BackendResult(case.content, case.usage, case.model_name, delay, receipt)
        finally:
            self.active_calls -= 1

    async def stream(self, call: ProviderCall) -> AsyncIterator[StreamChunk | StreamEnd]:
        _, _, case, receipt = await self.resolve(call.model, request_document(call), "stream")
        chunks = case.extra.get("stream_chunks")
        if (
            not isinstance(chunks, tuple)
            or not chunks
            or not all(isinstance(x, str) for x in chunks)
        ):
            raise BackendError(
                "scripted streaming requires explicit chunks", classification=FailureKind.STRUCTURAL
            )
        if "".join(chunks) != case.content:
            raise BackendError(
                "stream chunks disagree with fixture content", classification=FailureKind.STRUCTURAL
            )
        chunks = cast(tuple[str, ...], chunks)
        for index, chunk in enumerate(chunks):
            if case.extra.get("stream_fault_after") == index:
                raise ScriptedFault.parse(case.extra.get("stream_fault")).error()
            await asyncio.sleep(0)
            self.stream_events.append("chunk")
            yield StreamChunk(chunk)
        if case.extra.get("stream_fault_after") == len(chunks):
            raise ScriptedFault.parse(case.extra.get("stream_fault")).error()
        self.stream_events.append("end")
        yield StreamEnd(
            case.usage, case.model_name, "stop", {**receipt, "stream_chunks": len(chunks)}
        )

    def encode_request_line(self, call: ProviderCall, *, custom_id: str) -> bytes:
        return json.dumps(
            json_value(
                {
                    "custom_id": custom_id,
                    "model": call.model,
                    "request": request_document(call),
                }
            ),
            ensure_ascii=False,
            sort_keys=True,
        ).encode()

    def effective_limits(self, model_spec: ModelSpec) -> BatchLimits:
        if model_spec.batch is None:
            raise ConfigurationError("scripted batch model requires batch limits")
        return model_spec.batch.limits

    @staticmethod
    def _store(model: ModelSpec) -> tuple[ScenarioSelection, StateStore]:
        selection = ScenarioSelection.parse(model.model)
        if selection.state is None:
            raise ConfigurationError("scripted batches require an explicit provider state store")
        return selection, StateStore(selection.state)

    async def find_submission(
        self, submission_key: str, model_spec: ModelSpec
    ) -> ProviderBatchRef | None:
        selection, store = self._store(model_spec)
        document = await asyncio.to_thread(
            store.batch, selection.scope, submission_key, model_spec.model
        )
        return None if document is None else ProviderBatchRef.from_dict(document["ref"])

    async def submit(
        self,
        items: Sequence[BatchItem],
        model_spec: ModelSpec,
        *,
        submission_key: str,
    ) -> ProviderBatchRef:
        selection, store = self._store(model_spec)
        if not items or not submission_key or len({item.custom_id for item in items}) != len(items):
            raise ConfigurationError("scripted batch requires non-empty unique items and key")
        payload = [
            {
                "line": item.line.decode(),
                "work_unit_id": item.work_unit_id,
                "estimated_input_tokens": item.estimated_input_tokens,
            }
            for item in items
        ]
        successes, errors = [], []
        faults = {}
        for item in items:
            encoded = json.loads(item.line)
            if encoded["model"] != model_spec.model or encoded["custom_id"] != item.custom_id:
                raise ConfigurationError("encoded batch item identity mismatch")
            _, fixture, case, receipt = await self.resolve(
                model_spec.model,
                encoded["request"],
                "batch",
                record=False,
            )
            faults[case.name] = case.faults
            if "batch_error" in case.extra:
                errors.append(
                    {
                        "custom_id": item.custom_id,
                        "message": str(case.extra["batch_error"]),
                        "raw_metadata": receipt,
                    }
                )
            else:
                successes.append(
                    {
                        "custom_id": item.custom_id,
                        "content": case.content,
                        "usage": json_value(case.usage),
                        "model_name": case.model_name,
                        "raw_metadata": receipt,
                    }
                )
        ref = ProviderBatchRef(
            provider=model_spec.provider,
            pool_model_name=model_spec.name,
            provider_model=model_spec.model,
            submission_key=submission_key,
            external_batch_id="scripted-"
            + canonical_hash((selection.scope, model_spec.model, submission_key)),
            input_file_id=None,
            status="queued",
            raw_status="queued",
            custom_ids=tuple(item.custom_id for item in items),
            request_count=len(items),
        )
        document = await asyncio.to_thread(
            store.submit,
            selection.scope,
            submission_key,
            model_spec.model,
            payload,
            {
                "ref": ref.to_dict(),
                "successes": successes,
                "errors": errors,
                "pending_polls": fixture.extra.get("batch_pending_polls", 1),
            },
            faults,
        )
        return ProviderBatchRef.from_dict(document["ref"])

    async def _batch(self, ref: ProviderBatchRef, model: ModelSpec, action: str) -> dict[str, Any]:
        if (
            ref.provider_model != model.model
            or ref.provider != model.provider
            or ref.pool_model_name != model.name
        ):
            raise ConfigurationError("scripted batch reference does not match model identity")
        selection, store = self._store(model)
        document = await asyncio.to_thread(
            store.batch, selection.scope, ref.submission_key, model.model
        )
        if document is None or document["ref"]["external_batch_id"] != ref.external_batch_id:
            raise ConfigurationError("scripted batch reference is absent or mismatched")
        if action != "read":
            document = await asyncio.to_thread(
                store.batch,
                selection.scope,
                ref.submission_key,
                model.model,
                action=action,
                pending_polls=document["pending_polls"],
            )
        assert document is not None
        return document

    async def refresh(self, ref: ProviderBatchRef, model_spec: ModelSpec) -> ProviderBatchRef:
        return ProviderBatchRef.from_dict((await self._batch(ref, model_spec, "refresh"))["ref"])

    async def cancel(self, ref: ProviderBatchRef, model_spec: ModelSpec) -> ProviderBatchRef:
        return ProviderBatchRef.from_dict((await self._batch(ref, model_spec, "cancel"))["ref"])

    async def results(self, ref: ProviderBatchRef, model_spec: ModelSpec) -> BatchProviderResults:
        document = await self._batch(ref, model_spec, "read")
        if document["ref"]["status"] != "completed":
            raise ConfigurationError("scripted batch results require completed state")
        return BatchProviderResults(
            successes=tuple(
                BatchProviderResult(
                    item["custom_id"],
                    item["content"],
                    Usage(**item["usage"]),
                    item["model_name"],
                    item["raw_metadata"],
                )
                for item in document["successes"]
            ),
            errors=tuple(
                BatchProviderError(item["custom_id"], item["message"])
                for item in document["errors"]
            ),
        )

    async def aclose(self) -> None:
        self._closed = True
