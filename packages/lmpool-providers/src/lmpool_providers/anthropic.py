from __future__ import annotations

import json
import math
import re
import threading
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

from lmpool.backends.base import BackendResult, StreamChunk, StreamEnd, create_usage
from lmpool.connections import ConnectionBinding, resolve_secret_env
from lmpool.contracts import ProviderCall
from lmpool.errors import (
    STRUCTURAL_STATUS_CODES,
    BackendError,
    ContentFilterError,
    FailureKind,
    InvalidModelConfigError,
    InvalidRequestError,
    RateLimitedError,
    StructuredOutputError,
)
from lmpool.request_options import clamp_reasoning_effort
from lmpool.response import Usage
from lmpool.structured import _parse_json_content, structured_spec_from_response_format
from lmpool.telemetry import extract_reasoning_tokens, sanitize_finish_reason
from lmpool.validation import field, mutable_json

from ._reasoning import effort_problem

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic
    from anthropic.types import Message as AnthropicMessage
    from anthropic.types.messages import MessageBatch
    from lmpool.batch.models import ProviderBatchListing, ProviderBatchRef, ProviderBatchStatus
    from lmpool.batch.protocol import BatchItem, BatchProviderResults
    from lmpool.model import BatchLimits, ModelSpec

_MAX_BATCH_REQUESTS = 100_000
_MAX_BATCH_BODY_BYTES = 256_000_000
_BATCH_BODY_PREFIX = b'{"requests":['
_BATCH_BODY_SUFFIX = b"]}"
_CUSTOM_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_ERROR_TYPE = re.compile(r"[a-z_]{1,64}")
_BATCH_STATUSES: dict[str, ProviderBatchStatus] = {
    "in_progress": "running",
    "canceling": "cancelling",
    "ended": "completed",
}
ANTHROPIC_EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
ANTHROPIC_CACHE_TTLS = ("5m", "1h")
_SUPPORTED_OPTIONS = frozenset({"effort", "supported_efforts", "prompt_cache"})
_UNSUCCESSFUL_RESULTS = {
    "canceled": "Anthropic batch request was canceled before processing.",
    "expired": "Anthropic batch request expired before processing.",
}


def _missing_sdk() -> BackendError:
    return BackendError(
        "Anthropic backend requires lmpool-providers[anthropic]; "
        "pip install 'lmpool-providers[anthropic]'.",
        classification=FailureKind.STRUCTURAL,
    )


class AnthropicBackend:
    def __init__(
        self,
        *,
        client: AsyncAnthropic | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        connection: ConnectionBinding | None = None,
    ) -> None:
        if connection is not None and any(
            value is not None for value in (client, api_key, timeout)
        ):
            raise ValueError(
                "connection must be supplied without direct client/connection settings"
            )
        self._client = client
        self._owns_client = client is None
        self._client_lock = threading.Lock()
        self._api_key = api_key
        self._timeout = timeout
        self._connection = connection

    @property
    def client(self) -> AsyncAnthropic:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = self._build_client()
                    self._owns_client = True
        return self._client

    def _build_client(self) -> AsyncAnthropic:
        try:
            from anthropic import AsyncAnthropic
        except ImportError as exc:
            raise _missing_sdk() from exc

        if self._connection is not None:
            binding = self._connection
            return AsyncAnthropic(
                api_key=binding.credential.resolve(),
                base_url=binding.endpoint,
                timeout=binding.timeout_seconds,
                max_retries=0,
            )

        api_key = (
            self._api_key
            or resolve_secret_env("ANTHR_API_KEY")
            or resolve_secret_env("ANTHROPIC_API_KEY")
        )
        if not api_key:
            raise BackendError(
                "Anthropic backend requires api_key, ANTHR_API_KEY or ANTHROPIC_API_KEY.",
                classification=FailureKind.STRUCTURAL,
            )
        options: dict[str, Any] = {"api_key": api_key, "max_retries": 0}
        resolved_base = resolve_secret_env("ANTHROPIC_BASE_URL")
        if resolved_base:
            options["base_url"] = resolved_base
        if self._timeout is not None:
            options["timeout"] = self._timeout
        return AsyncAnthropic(**options)

    async def aclose(self) -> None:
        with self._client_lock:
            if not self._owns_client:
                return
            client = self._client
            self._client = None
            self._owns_client = False
        if client is not None:
            await client.close()

    def trace_payload(self, call: ProviderCall) -> Mapping[str, Any]:
        return normalize_anthropic_request(call)

    async def complete(self, call: ProviderCall) -> BackendResult:
        try:
            from anthropic.types import TextBlock
        except ImportError as exc:
            raise _missing_sdk() from exc

        payload = normalize_anthropic_request(call)
        started = time.perf_counter()
        try:
            response = cast(
                "AnthropicMessage", await self.client.messages.create(**_sdk_options(payload))
            )
        except BackendError:
            raise
        except Exception as exc:
            raise _provider_error(exc, call.model) from None
        if _is_refusal(response):
            raise ContentFilterError(
                "refusal",
                response.model_dump(mode="json"),
                usage=_usage_from_response(response),
                reasoning_tokens=extract_reasoning_tokens(response.usage),
            )
        content = "".join(block.text for block in response.content if isinstance(block, TextBlock))
        if not content:
            raise _missing_text(
                "response",
                response.stop_reason,
                response.usage,
                billed=_usage_from_response(response),
            )
        return BackendResult(
            content=content,
            usage=_usage_from_response(response),
            model_name=response.model,
            latency=time.perf_counter() - started,
            raw_metadata=response.model_dump(mode="json"),
            finish_reason=sanitize_finish_reason(response.stop_reason),
            reasoning_tokens=extract_reasoning_tokens(response.usage),
        )

    def stream(self, call: ProviderCall) -> AsyncIterator[StreamChunk | StreamEnd]:
        return self._stream(call)

    async def _stream(self, call: ProviderCall) -> AsyncIterator[StreamChunk | StreamEnd]:
        try:
            from anthropic.types import RawContentBlockDeltaEvent, TextDelta
        except ImportError as exc:
            raise _missing_sdk() from exc

        payload = normalize_anthropic_request(call)
        try:
            async with self.client.messages.stream(**_sdk_options(payload)) as stream:
                stopped = False
                has_text = False
                async for event in stream:
                    if event.type == "message_stop":
                        stopped = True
                    elif isinstance(event, RawContentBlockDeltaEvent) and isinstance(
                        event.delta, TextDelta
                    ):
                        if event.delta.text:
                            has_text = True
                            yield StreamChunk(text=event.delta.text)
                if not stopped:
                    raise BackendError(
                        "Anthropic stream ended without a message_stop event.",
                        classification=FailureKind.TRANSIENT,
                    )
                response = await stream.get_final_message()
                refusal = _is_refusal(response)
                if not has_text and not refusal:
                    raise _missing_text(
                        "stream",
                        response.stop_reason,
                        response.usage,
                        billed=_usage_from_response(response),
                    )
                yield StreamEnd(
                    usage=_usage_from_response(response),
                    model_name=response.model,
                    finish_reason="content_filter"
                    if refusal
                    else sanitize_finish_reason(response.stop_reason),
                    reasoning_tokens=extract_reasoning_tokens(response.usage),
                    raw_metadata=response.model_dump(mode="json"),
                )
        except BackendError:
            raise
        except Exception as exc:
            raise _provider_error(exc, call.model) from None

    def encode_request_line(self, call: ProviderCall, *, custom_id: str) -> bytes:
        if not isinstance(custom_id, str) or _CUSTOM_ID.fullmatch(custom_id) is None:
            raise BackendError(
                "Anthropic batch custom_id must match ^[a-zA-Z0-9_-]{1,64}$.",
                classification=FailureKind.STRUCTURAL,
            )
        envelope = {"custom_id": custom_id, "params": normalize_anthropic_request(call)}
        return json.dumps(
            envelope, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()

    def effective_limits(self, model_spec: ModelSpec) -> BatchLimits:
        from lmpool.model import BatchLimits

        if model_spec.batch is None:
            raise BackendError(
                f"model {model_spec.name!r} has no batch configuration.",
                classification=FailureKind.STRUCTURAL,
            )
        configured = model_spec.batch.limits
        max_bytes = _MAX_BATCH_BODY_BYTES - len(_BATCH_BODY_PREFIX) - len(_BATCH_BODY_SUFFIX)
        return BatchLimits(
            max_enqueued_input_tokens=configured.max_enqueued_input_tokens,
            max_requests_per_batch=min(
                configured.max_requests_per_batch or _MAX_BATCH_REQUESTS, _MAX_BATCH_REQUESTS
            ),
            max_input_bytes=min(configured.max_input_bytes or max_bytes, max_bytes),
            max_active_batches=configured.max_active_batches,
        )

    async def find_submission(
        self, submission_key: str, model_spec: ModelSpec
    ) -> ProviderBatchRef | None:
        return None

    async def list_recent_batches(
        self, *, created_since: datetime, max_batches: int
    ) -> tuple[ProviderBatchListing, ...]:
        if created_since.tzinfo is None:
            raise ValueError("created_since must be timezone-aware")
        if type(max_batches) is not int or max_batches < 1:
            raise ValueError("max_batches must be a positive integer")
        boundary = created_since.astimezone(UTC)
        listings: list[ProviderBatchListing] = []
        seen: set[str] = set()
        previous_time: datetime | None = None
        cursor: str | None = None
        try:
            while True:
                options: dict[str, Any] = {"limit": min(max_batches, 1000)}
                if cursor is not None:
                    options["after_id"] = cursor
                page = await self.client.messages.batches.list(**options)
                for batch in page.data:
                    created_at = batch.created_at
                    if created_at.tzinfo is None:
                        raise BackendError(
                            "Anthropic batch listing returned a timezone-naive creation time.",
                            classification=FailureKind.STRUCTURAL,
                        )
                    if batch.id in seen or (
                        previous_time is not None and created_at > previous_time
                    ):
                        raise BackendError(
                            "Anthropic batch listing repeated an ID "
                            "or violated newest-first order.",
                            classification=FailureKind.STRUCTURAL,
                        )
                    seen.add(batch.id)
                    previous_time = created_at
                    if created_at.astimezone(UTC) < boundary:
                        return tuple(listings)
                    if len(listings) >= max_batches:
                        raise BackendError(
                            "Anthropic batch scan reached max_batches before the requested time "
                            "boundary; increase --max-batches or shorten --since.",
                            classification=FailureKind.STRUCTURAL,
                        )
                    listings.append(_batch_listing(batch))
                if not page.has_more:
                    return tuple(listings)
                if not page.data or not page.last_id or page.last_id != page.data[-1].id:
                    raise BackendError(
                        "Anthropic batch listing pagination did not advance.",
                        classification=FailureKind.STRUCTURAL,
                    )
                cursor = page.last_id
        except BackendError:
            raise
        except Exception as exc:
            raise _provider_error(exc, "batch listing") from None

    async def cancel_listed_batch(self, batch: ProviderBatchListing) -> ProviderBatchListing:
        if batch.provider != "anthropic":
            raise BackendError(
                f"Anthropic backend cannot cancel provider {batch.provider!r} batch listings.",
                classification=FailureKind.STRUCTURAL,
            )
        if batch.terminal:
            raise BackendError(
                f"Anthropic batch {batch.external_batch_id!r} is already terminal.",
                classification=FailureKind.STRUCTURAL,
            )
        try:
            current = await self.client.messages.batches.retrieve(batch.external_batch_id)
            if current.processing_status in {"ended", "canceling"}:
                return _batch_listing(current)
            cancelled = await self.client.messages.batches.cancel(batch.external_batch_id)
        except BackendError:
            raise
        except Exception as exc:
            raise _provider_error(exc, "batch listing") from None
        return _batch_listing(cancelled)

    async def submit(
        self, items: Sequence[BatchItem], model_spec: ModelSpec, *, submission_key: str
    ) -> ProviderBatchRef:
        try:
            from anthropic.types.messages import MessageBatch
        except ImportError as exc:
            raise _missing_sdk() from exc

        if not items:
            raise BackendError(
                "Anthropic batch submission requires at least one request.",
                classification=FailureKind.STRUCTURAL,
            )
        body = _BATCH_BODY_PREFIX + b",".join(item.line for item in items) + _BATCH_BODY_SUFFIX
        try:
            created = await self.client.post(
                "/v1/messages/batches", cast_to=MessageBatch, content=body
            )
        except BackendError:
            raise
        except Exception as exc:
            raise _provider_error(exc, model_spec.model) from None
        return _batch_ref(created, model_spec, submission_key=submission_key)

    async def refresh(self, ref: ProviderBatchRef, model_spec: ModelSpec) -> ProviderBatchRef:
        try:
            batch = await self.client.messages.batches.retrieve(ref.external_batch_id)
        except BackendError:
            raise
        except Exception as exc:
            raise _provider_error(exc, model_spec.model) from None
        return _batch_ref(batch, model_spec, submission_key=ref.submission_key, previous=ref)

    async def results(self, ref: ProviderBatchRef, model_spec: ModelSpec) -> BatchProviderResults:
        try:
            batch = await self.client.messages.batches.retrieve(ref.external_batch_id)
            if batch.processing_status != "ended" or not batch.results_url:
                raise BackendError(
                    "Anthropic batch results are not available until processing ends.",
                    classification=FailureKind.TRANSIENT,
                )
            raw = await self.client.get(
                batch.results_url,
                cast_to=bytes,
                options={"headers": {"Accept": "application/binary"}},
            )
        except BackendError:
            raise
        except Exception as exc:
            raise _provider_error(exc, model_spec.model) from None
        return _batch_results(raw)

    async def cancel(self, ref: ProviderBatchRef, model_spec: ModelSpec) -> ProviderBatchRef:
        try:
            batch = await self.client.messages.batches.cancel(ref.external_batch_id)
        except BackendError:
            raise
        except Exception as exc:
            raise _provider_error(exc, model_spec.model) from None
        return _batch_ref(batch, model_spec, submission_key=ref.submission_key, previous=ref)


def validate_anthropic_model(model: ModelSpec) -> None:
    problem = _option_problem(model.provider_options, model.supports_reasoning)
    if problem is not None:
        raise InvalidModelConfigError(f"model {model.name!r}: {problem}")
    if model.provider_options.get("prompt_cache") is None:
        return
    pricing = model.pricing
    if pricing.cache_write_input_per_1m is None:
        raise InvalidModelConfigError(
            f"model {model.name!r} sets prompt_cache, so pricing.cache_write_input_per_1m "
            "is required (Anthropic bills cache writes above input: 1.25x for 5m, 2x for 1h)"
        )
    if model.batch is not None and pricing.batch_cache_write_input_per_1m is None:
        raise InvalidModelConfigError(
            f"model {model.name!r} sets prompt_cache with batch enabled, so "
            "pricing.batch_cache_write_input_per_1m is required"
        )


def _option_problem(options: Mapping[str, Any], enabled: bool | None = None) -> str | None:
    unknown = sorted(set(options) - _SUPPORTED_OPTIONS)
    if unknown:
        return (
            "anthropic provider_options do not support "
            + ", ".join(unknown)
            + "; supported: "
            + ", ".join(sorted(_SUPPORTED_OPTIONS))
        )
    problem = effort_problem(
        options,
        pin="effort",
        subset="supported_efforts",
        levels=ANTHROPIC_EFFORT_LEVELS,
        enabled=enabled,
    )
    if problem:
        return "anthropic " + problem
    ttl = options.get("prompt_cache")
    if ttl is not None and ttl not in ANTHROPIC_CACHE_TTLS:
        return "anthropic provider_options.prompt_cache must be one of: " + ", ".join(
            ANTHROPIC_CACHE_TTLS
        )
    return None


def _cache_marker(options: Mapping[str, Any]) -> dict[str, str] | None:
    ttl = options.get("prompt_cache")
    if ttl is None:
        return None
    return {"type": "ephemeral"} if ttl == "5m" else {"type": "ephemeral", "ttl": ttl}


def normalize_anthropic_request(call: ProviderCall) -> dict[str, object]:
    problem = _option_problem(call.provider_options)
    if problem is not None:
        raise BackendError(problem, classification=FailureKind.STRUCTURAL)

    system: list[dict[str, object]] = [
        {"type": "text", "text": message.content}
        for message in call.messages
        if message.role == "system"
    ]
    messages: list[dict[str, object]] = [
        {"role": message.role, "content": message.content}
        for message in call.messages
        if message.role != "system"
    ]
    marker = _cache_marker(call.provider_options)
    if marker is not None:
        if call.content and messages:
            shared = messages[-1]
            shared["content"] = [
                {"type": "text", "text": shared["content"], "cache_control": marker}
            ]
        elif system:
            system[-1]["cache_control"] = marker
    if call.content:
        messages.append({"role": "user", "content": call.content})
    if not messages:
        raise BackendError(
            "Anthropic request must contain at least one user or assistant message.",
            classification=FailureKind.STRUCTURAL,
        )
    if call.max_output_tokens is None or call.max_output_tokens <= 0:
        raise BackendError(
            "Anthropic request requires a positive max_output_tokens budget.",
            classification=FailureKind.STRUCTURAL,
        )
    payload: dict[str, object] = {
        "model": call.model,
        "messages": messages,
        "max_tokens": call.max_output_tokens,
    }
    if system:
        payload["system"] = system
    if call.temperature is not None:
        payload["temperature"] = call.temperature
    output_config: dict[str, object] = {}
    spec = structured_spec_from_response_format(call.response_format)
    if spec is not None:
        output_config["format"] = {"type": "json_schema", "schema": mutable_json(spec.schema)}
    effort = call.provider_options.get("effort")
    if effort is None and call.reasoning_effort is not None:
        canonical = call.reasoning_effort
        effort = clamp_reasoning_effort(
            canonical,
            scale=ANTHROPIC_EFFORT_LEVELS,
            target="low" if canonical in ("none", "minimal") else canonical,
            supported=call.provider_options.get("supported_efforts"),
        )
    if effort is not None:
        output_config["effort"] = effort
    if output_config:
        payload["output_config"] = output_config
    return payload


def _sdk_options(payload: Mapping[str, object]) -> dict[str, Any]:
    options = dict(payload)
    if "temperature" in options:
        options["extra_body"] = {"temperature": options.pop("temperature")}
    return options


def _is_refusal(response: AnthropicMessage) -> bool:
    details = response.stop_details
    return response.stop_reason == "refusal" or (details is not None and details.type == "refusal")


def _usage_from_response(response: AnthropicMessage) -> Usage:
    usage = response.usage
    return _normalized_usage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_creation=usage.cache_creation_input_tokens or 0,
        cache_read=usage.cache_read_input_tokens or 0,
    )


def _normalized_usage(
    *, input_tokens: int, output_tokens: int, cache_creation: int, cache_read: int
) -> Usage:
    return create_usage(
        input_tokens=input_tokens + cache_creation + cache_read,
        output_tokens=output_tokens,
        cached_input_tokens=cache_read,
        cache_write_input_tokens=cache_creation,
    )


def _batch_results(raw: bytes) -> BatchProviderResults:
    from lmpool.batch.protocol import BatchProviderError, BatchProviderResult, BatchProviderResults

    successes: list[BatchProviderResult] = []
    errors: list[BatchProviderError] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        custom_id = ""
        try:
            entry = _parse_json_content(line.decode("utf-8"))
            if not isinstance(entry, Mapping):
                raise ValueError("batch result row must be an object")
            row = cast(Mapping[str, Any], entry)
            result_id = row.get("custom_id")
            if not isinstance(result_id, str) or not result_id:
                raise ValueError("batch custom_id must be a non-empty string")
            custom_id = result_id
            result = row.get("result")
            if not isinstance(result, Mapping):
                raise ValueError("batch result must be an object")
            outcome = cast(Mapping[str, Any], result)
            kind = outcome.get("type")
            if kind not in {"succeeded", "errored", "canceled", "expired"}:
                raise ValueError("unknown batch result type")
            message = outcome.get("message")
            if kind == "succeeded" and not isinstance(message, Mapping):
                raise ValueError("a succeeded batch result must carry a message")
        except (ValueError, TypeError, RecursionError, StructuredOutputError):
            errors.append(
                BatchProviderError(custom_id=custom_id, message="malformed batch result row")
            )
            continue
        if kind != "succeeded":
            errors.append(
                BatchProviderError(custom_id=custom_id, message=_unsuccessful_result(outcome))
            )
            continue
        message = cast(Mapping[str, Any], message)
        try:
            content, usage, model_name = _batch_message(message)
        except InvalidRequestError:
            errors.append(BatchProviderError(custom_id=custom_id, message="invalid batch usage"))
            continue
        except BackendError as rejected:
            errors.append(
                BatchProviderError(
                    custom_id=custom_id,
                    message=str(rejected),
                    usage=rejected.usage,
                    finish_reason=rejected.finish_reason
                    or sanitize_finish_reason(message.get("stop_reason")),
                    reasoning_tokens=extract_reasoning_tokens(message),
                )
            )
            continue
        successes.append(
            BatchProviderResult(
                custom_id=custom_id,
                content=content,
                usage=usage,
                model_name=model_name,
                raw_metadata=row,
                finish_reason=sanitize_finish_reason(message.get("stop_reason")),
                reasoning_tokens=extract_reasoning_tokens(message),
            )
        )
    return BatchProviderResults(successes=tuple(successes), errors=tuple(errors))


def _batch_message(message: Mapping[str, Any]) -> tuple[str, Usage, str]:
    usage = _batch_usage(message.get("usage"))
    model_name = message.get("model")
    if not isinstance(model_name, str) or not model_name:
        raise BackendError(
            "Anthropic batch message has no model identity.",
            classification=FailureKind.STRUCTURAL,
            usage=usage,
        )
    details = message.get("stop_details")
    if message.get("stop_reason") == "refusal" or (
        isinstance(details, Mapping) and details.get("type") == "refusal"
    ):
        raise ContentFilterError("refusal", usage=usage)
    blocks = message.get("content")
    if not isinstance(blocks, list):
        raise BackendError(
            "Anthropic batch message content must be a list.",
            classification=FailureKind.STRUCTURAL,
            usage=usage,
        )
    content = "".join(
        block["text"]
        for block in blocks
        if isinstance(block, Mapping)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    )
    if not content:
        raise _missing_text(
            "batch response", message.get("stop_reason"), message.get("usage"), billed=usage
        )
    return content, usage, model_name


def _missing_text(
    kind: str, stop_reason: object, usage: object, *, billed: Usage | None = None
) -> BackendError:
    if stop_reason != "max_tokens":
        return BackendError(
            f"Anthropic {kind} contains no text content.",
            classification=FailureKind.STRUCTURAL,
            usage=billed,
            finish_reason=sanitize_finish_reason(stop_reason),
            reasoning_tokens=extract_reasoning_tokens(usage),
        )
    output = _token_count(usage, "output_tokens")
    thinking = _token_count(field(usage, "output_tokens_details"), "thinking_tokens")
    detail = (
        f" ({thinking} thinking of {output} output tokens)"
        if output is not None and thinking is not None
        else ""
    )
    return BackendError(
        f"Anthropic {kind} reached max_tokens before any text{detail}; raise max_output_tokens.",
        classification=FailureKind.STRUCTURAL,
        usage=billed,
        finish_reason=sanitize_finish_reason(stop_reason),
        reasoning_tokens=extract_reasoning_tokens(usage),
    )


def _token_count(value: object, name: str) -> int | None:
    count = field(value, name)
    return count if isinstance(count, int) and not isinstance(count, bool) else None


def _batch_usage(value: object) -> Usage:
    if not isinstance(value, Mapping):
        raise InvalidRequestError("provider token usage must be an object")
    usage = cast(Mapping[str, Any], value)

    def count(name: str, *, required: bool) -> int:
        item = usage.get(name)
        if item is None and not required:
            return 0
        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
            raise InvalidRequestError("provider token usage must be a non-negative integer")
        return item

    return _normalized_usage(
        input_tokens=count("input_tokens", required=True),
        output_tokens=count("output_tokens", required=True),
        cache_creation=count("cache_creation_input_tokens", required=False),
        cache_read=count("cache_read_input_tokens", required=False),
    )


def _unsuccessful_result(outcome: Mapping[str, Any]) -> str:
    kind = outcome.get("type")
    if kind in _UNSUCCESSFUL_RESULTS:
        return _UNSUCCESSFUL_RESULTS[cast(str, kind)]
    envelope = outcome.get("error")
    detail = envelope.get("error") if isinstance(envelope, Mapping) else None
    error_type = detail.get("type") if isinstance(detail, Mapping) else None
    if isinstance(error_type, str) and _ERROR_TYPE.fullmatch(error_type):
        return f"Anthropic batch request failed ({error_type})."
    return "Anthropic batch request failed."


def _batch_ref(
    batch: MessageBatch,
    model_spec: ModelSpec,
    *,
    submission_key: str,
    previous: ProviderBatchRef | None = None,
) -> ProviderBatchRef:
    from lmpool.batch.models import ProviderBatchRef, normalize_provider_status

    raw_status = str(batch.processing_status)
    status = _BATCH_STATUSES.get(raw_status) or normalize_provider_status(raw_status)
    counts = batch.request_counts
    total = sum(
        getattr(counts, name, 0) or 0
        for name in ("processing", "succeeded", "errored", "canceled", "expired")
    )
    return ProviderBatchRef(
        provider=model_spec.provider,
        pool_model_name=model_spec.name,
        provider_model=model_spec.model,
        submission_key=submission_key,
        external_batch_id=str(batch.id),
        input_file_id=None,
        status=status,
        raw_status=raw_status,
        custom_ids=() if previous is None else previous.custom_ids,
        request_count=int(total),
        created_at=_timestamp(batch.created_at),
        completed_at=_timestamp(batch.ended_at),
        last_refreshed_at=str(int(time.time())),
        extra=batch.model_dump(mode="json"),
    )


def _batch_listing(batch: MessageBatch) -> ProviderBatchListing:
    from lmpool.batch.models import ProviderBatchListing, normalize_provider_status

    raw_status = str(batch.processing_status)
    status = _BATCH_STATUSES.get(raw_status) or normalize_provider_status(raw_status)
    counts = batch.request_counts
    request_count = sum(
        getattr(counts, name, 0) or 0
        for name in ("processing", "succeeded", "errored", "canceled", "expired")
    )
    return ProviderBatchListing(
        provider="anthropic",
        external_batch_id=str(batch.id),
        status=status,
        raw_status=raw_status,
        request_count=int(request_count),
        created_at=_timestamp(batch.created_at) or "",
        completed_at=_timestamp(batch.ended_at),
    )


def _timestamp(value: object) -> str | None:
    if value is None:
        return None
    return value.isoformat() if isinstance(value, datetime) else str(value)


def _provider_error(exc: Exception, model: str) -> BackendError:
    status = getattr(exc, "status_code", None)
    status = status if isinstance(status, int) else None
    body = getattr(exc, "body", None)
    provider_code: str | None = None
    if isinstance(body, Mapping):
        error = body.get("error", body)
        if isinstance(error, Mapping) and isinstance(error.get("type"), str):
            provider_code = error["type"]
    classification = (
        FailureKind.STRUCTURAL
        if status in STRUCTURAL_STATUS_CODES or isinstance(exc, (ValueError, TypeError))
        else FailureKind.TRANSIENT
    )
    retry_after: float | None = None
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is not None:
        try:
            seconds = float(headers.get("retry-after", "0"))
            if math.isfinite(seconds) and seconds > 0:
                retry_after = seconds
        except (TypeError, ValueError):
            pass
    detail = type(exc).__name__
    if status is not None:
        detail = f"{detail}, HTTP {status}"
    message = f"Anthropic backend failed for model {model} ({detail})."
    if status == 429:
        return RateLimitedError(
            message, status_code=status, provider_code=provider_code, retry_after=retry_after
        )
    return BackendError(
        message,
        status_code=status,
        provider_code=provider_code,
        retry_after=retry_after if classification is FailureKind.TRANSIENT else None,
        classification=classification,
    )
