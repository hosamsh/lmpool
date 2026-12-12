from __future__ import annotations

import inspect
import io
import json
import math
import threading
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from lmpool.backends._openai_format import OPENAI_REASONING_EFFORT_LEVELS, normalize_openai_request
from lmpool.backends.base import (
    BackendError,
    BackendResult,
    StreamChunk,
    StreamEnd,
    create_usage,
)
from lmpool.connections import ConnectionBinding, resolve_secret_env
from lmpool.contracts import ProviderCall
from lmpool.errors import (
    STRUCTURAL_STATUS_CODES,
    ContentFilterError,
    FailureKind,
    InvalidModelConfigError,
    InvalidRequestError,
    RateLimitedError,
    StructuredOutputError,
)
from lmpool.response import Usage
from lmpool.structured import _parse_json_content
from lmpool.telemetry import extract_reasoning_tokens, sanitize_finish_reason

from ._reasoning import effort_problem

if TYPE_CHECKING:
    from lmpool.batch.models import ProviderBatchRef
    from lmpool.batch.protocol import BatchItem, BatchProviderResults
    from lmpool.model import ModelSpec


def validate_openai_model(model: ModelSpec) -> None:
    unknown = set(model.provider_options) - {"reasoning_effort", "supported_reasoning_efforts"}
    if unknown:
        raise InvalidModelConfigError(
            f"model {model.name!r}: unsupported provider_options: {', '.join(sorted(unknown))}"
        )
    problem = effort_problem(
        model.provider_options,
        pin="reasoning_effort",
        subset="supported_reasoning_efforts",
        levels=OPENAI_REASONING_EFFORT_LEVELS,
        enabled=model.supports_reasoning,
    )
    if problem:
        raise InvalidModelConfigError(f"model {model.name!r}: {problem}")


def _finish_reason(response: object) -> str | None:
    choices = _field(response, "choices")
    if isinstance(choices, Sequence) and choices:
        return sanitize_finish_reason(_field(choices[0], "finish_reason"))
    return None


class _OpenAICompatibleBackend:
    provider_label = "OpenAI"

    def __init__(
        self,
        *,
        client: object | None = None,
        timeout: float | None = None,
    ) -> None:
        self._client = client
        self._owns_client = client is None
        self._client_lock = threading.Lock()
        self._timeout = timeout

    @property
    def client(self) -> Any:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = self._build_client()
                    self._owns_client = True
        return self._client

    def _build_client(self) -> Any:
        raise NotImplementedError

    async def aclose(self) -> None:
        with self._client_lock:
            if not self._owns_client:
                return
            client = self._client
            self._client = None
            self._owns_client = False
        if client is None:
            return
        closer = getattr(client, "aclose", None) or getattr(client, "close", None)
        if closer is None:
            return
        result = closer()
        if inspect.isawaitable(result):
            await result

    def trace_payload(self, call: ProviderCall) -> Mapping[str, Any]:
        return normalize_openai_request(call)

    async def complete(self, call: ProviderCall) -> BackendResult:
        payload = normalize_openai_request(call)
        started = time.perf_counter()
        try:
            chat = self.client.chat
            completions = chat.completions
            response = await completions.create(**payload)
        except BackendError:
            raise
        except Exception as exc:
            raise _provider_error(
                exc, self.provider_label, str(payload.get("model", "<unknown>"))
            ) from None

        usage = _usage_from_response(response)
        _raise_if_content_filtered(response, usage=usage)
        try:
            content = _content_from_response(response)
        except BackendError as malformed:
            malformed.usage = usage
            malformed.finish_reason = _finish_reason(response)
            malformed.reasoning_tokens = extract_reasoning_tokens(response)
            raise
        return BackendResult(
            content=content,
            usage=usage,
            model_name=str(getattr(response, "model", payload["model"])),
            latency=time.perf_counter() - started,
            raw_metadata=_raw_metadata(response),
            finish_reason=_finish_reason(response),
            reasoning_tokens=extract_reasoning_tokens(response),
        )

    def stream(self, call: ProviderCall) -> AsyncIterator[StreamChunk | StreamEnd]:
        return self._stream(call)

    async def _stream(
        self,
        call: ProviderCall,
    ) -> AsyncIterator[StreamChunk | StreamEnd]:
        payload = normalize_openai_request(call)
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
        try:
            response = await self.client.chat.completions.create(**payload)
        except BackendError:
            raise
        except Exception as exc:
            raise _provider_error(
                exc, self.provider_label, str(payload.get("model", "<unknown>"))
            ) from None

        finish_reason: str | None = None
        reasoning_tokens: int | None = None
        refused = False
        model_name = str(payload.get("model", call.model))
        usage: Usage | None = None
        try:
            async for chunk in response:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = _usage_from_response(chunk)
                    reasoning_tokens = extract_reasoning_tokens(chunk_usage)
                choices = getattr(chunk, "choices", None) or ()
                if choices:
                    choice = choices[0]
                    chunk_finish = getattr(choice, "finish_reason", None)
                    if chunk_finish is not None:
                        finish_reason = sanitize_finish_reason(chunk_finish)
                    delta = getattr(choice, "delta", None)
                    refused = refused or bool(getattr(delta, "refusal", None))
                    text = getattr(delta, "content", None)
                    if isinstance(text, str) and text:
                        yield StreamChunk(text=text)
                model_name = str(getattr(chunk, "model", model_name)) or model_name
        except BackendError:
            raise
        except Exception as exc:
            raise _provider_error(exc, self.provider_label, call.model) from None
        if refused:
            raise ContentFilterError("refusal", usage=usage, reasoning_tokens=reasoning_tokens)
        yield StreamEnd(
            usage=usage,
            model_name=model_name,
            finish_reason=finish_reason,
            raw_metadata={"streamed": True},
            reasoning_tokens=reasoning_tokens,
        )

    def effective_limits(self, model_spec: ModelSpec) -> object:
        from lmpool.model import BatchLimits

        assert model_spec.batch is not None
        configured = model_spec.batch.limits
        return BatchLimits(
            max_enqueued_input_tokens=configured.max_enqueued_input_tokens,
            max_requests_per_batch=min(configured.max_requests_per_batch or 50_000, 50_000),
            max_input_bytes=min(configured.max_input_bytes or 200_000_000, 200_000_000),
            max_active_batches=configured.max_active_batches,
        )

    async def find_submission(
        self, submission_key: str, model_spec: ModelSpec
    ) -> ProviderBatchRef | None:
        after: str | None = None
        seen_cursors: set[str] = set()
        while True:
            options: dict[str, object] = {"limit": 100}
            if after is not None:
                options["after"] = after
            try:
                page = await self.client.batches.list(**options)
            except BackendError:
                raise
            except Exception as exc:
                raise _provider_error(exc, self.provider_label, model_spec.model) from None
            batches = tuple(getattr(page, "data", ()))
            for batch in batches:
                metadata = _field(batch, "metadata", {})
                metadata_mapping = (
                    cast(Mapping[str, Any], metadata) if isinstance(metadata, Mapping) else {}
                )
                if metadata_mapping.get("submission_key") == submission_key:
                    return _batch_ref(batch, model_spec, submission_key=submission_key)
            if len(batches) < 100:
                return None
            cursor = str(_field(batches[-1], "id", ""))
            if not cursor or cursor in seen_cursors:
                raise BackendError(
                    "provider batch pagination did not advance",
                    classification=FailureKind.TRANSIENT,
                )
            seen_cursors.add(cursor)
            after = cursor

    def encode_request_line(self, call: ProviderCall, *, custom_id: str) -> bytes:
        envelope = {
            "custom_id": custom_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": normalize_openai_request(call),
        }
        return json.dumps(envelope, separators=(",", ":"), ensure_ascii=False).encode()

    async def submit(
        self, items: Sequence[BatchItem], model_spec: ModelSpec, *, submission_key: str
    ) -> ProviderBatchRef:
        content = b"\n".join(item.line for item in items) + b"\n"
        try:
            uploaded = await self.client.files.create(
                file=(
                    f"lmpool-{submission_key[:16]}.jsonl",
                    io.BytesIO(content),
                    "application/jsonl",
                ),
                purpose="batch",
            )
            created = await self.client.batches.create(
                input_file_id=str(_field(uploaded, "id")),
                endpoint="/v1/chat/completions",
                completion_window="24h",
                metadata={"submission_key": submission_key},
            )
        except BackendError:
            raise
        except Exception as exc:
            raise _provider_error(exc, self.provider_label, model_spec.model) from None
        return _batch_ref(created, model_spec, submission_key=submission_key)

    async def refresh(self, ref: ProviderBatchRef, model_spec: ModelSpec) -> ProviderBatchRef:
        try:
            batch = await self.client.batches.retrieve(ref.external_batch_id)
        except BackendError:
            raise
        except Exception as exc:
            raise _provider_error(exc, self.provider_label, model_spec.model) from None
        return _batch_ref(batch, model_spec, submission_key=ref.submission_key, previous=ref)

    async def results(self, ref: ProviderBatchRef, model_spec: ModelSpec) -> BatchProviderResults:
        from lmpool.batch.protocol import (
            BatchProviderError,
            BatchProviderResult,
            BatchProviderResults,
        )

        successes = []
        errors = []
        for file_id in (ref.output_file_id, ref.error_file_id):
            if file_id is None:
                continue
            try:
                response = await self.client.files.content(file_id)
                raw = getattr(response, "content", None)
                if raw is None:
                    text_value = getattr(response, "text", "")
                    raw = await text_value if inspect.isawaitable(text_value) else text_value
                text = raw.decode() if isinstance(raw, bytes) else str(raw)
            except BackendError:
                raise
            except Exception as exc:
                raise _provider_error(exc, self.provider_label, model_spec.model) from None
            for line in text.splitlines():
                if not line.strip():
                    continue
                custom_id = ""
                try:
                    entry = _parse_json_content(line)
                    if not isinstance(entry, Mapping):
                        raise ValueError("batch result must be an object")
                    result_id = entry.get("custom_id")
                    if not isinstance(result_id, str) or not result_id:
                        raise ValueError("batch custom_id must be a non-empty string")
                    custom_id = result_id
                    error = entry.get("error")
                    provider_response = entry.get("response")
                    if provider_response is None and error:
                        provider_response = {}
                    if not isinstance(provider_response, Mapping):
                        raise ValueError("batch response must be an object")
                    body = provider_response.get("body", {})
                    if not isinstance(body, Mapping):
                        raise ValueError("batch response body must be an object")
                    status_code = provider_response.get("status_code", 200)
                    if not isinstance(status_code, int) or isinstance(status_code, bool):
                        raise ValueError("batch response status_code must be an integer")
                    model_name = body.get("model", model_spec.model)
                    if not isinstance(model_name, str) or not model_name:
                        raise ValueError("batch response model must be a non-empty string")
                except (ValueError, TypeError, RecursionError, StructuredOutputError):
                    errors.append(
                        BatchProviderError(
                            custom_id=custom_id, message="malformed batch result row"
                        )
                    )
                    continue
                if error or status_code >= 400:
                    detail = f" (HTTP {status_code})" if "status_code" in provider_response else ""
                    errors.append(
                        BatchProviderError(
                            custom_id=custom_id,
                            message=f"{self.provider_label} batch request failed{detail}.",
                        )
                    )
                    continue
                try:
                    usage = _usage_from_response(body)
                except InvalidRequestError:
                    errors.append(
                        BatchProviderError(custom_id=custom_id, message="invalid batch usage")
                    )
                    continue
                try:
                    _raise_if_content_filtered(body, usage=usage)
                    content = _content_from_response(body)
                except BackendError as rejected:
                    errors.append(
                        BatchProviderError(
                            custom_id=custom_id,
                            message=str(rejected),
                            usage=usage,
                            finish_reason=rejected.finish_reason or _finish_reason(body),
                            reasoning_tokens=extract_reasoning_tokens(body),
                        )
                    )
                    continue
                successes.append(
                    BatchProviderResult(
                        custom_id=custom_id,
                        content=content,
                        usage=usage,
                        model_name=model_name,
                        raw_metadata=entry,
                        finish_reason=_finish_reason(body),
                        reasoning_tokens=extract_reasoning_tokens(body),
                    )
                )
        return BatchProviderResults(successes=tuple(successes), errors=tuple(errors))

    async def cancel(self, ref: ProviderBatchRef, model_spec: ModelSpec) -> ProviderBatchRef:
        try:
            batch = await self.client.batches.cancel(ref.external_batch_id)
        except BackendError:
            raise
        except Exception as exc:
            raise _provider_error(exc, self.provider_label, model_spec.model) from None
        return _batch_ref(batch, model_spec, submission_key=ref.submission_key, previous=ref)


class OpenAIBackend(_OpenAICompatibleBackend):
    def __init__(
        self,
        *,
        client: object | None = None,
        api_key: str | None = None,
        organization: str | None = None,
        timeout: float | None = None,
        connection: ConnectionBinding | None = None,
    ) -> None:
        if connection is not None and any(
            value is not None for value in (client, api_key, organization, timeout)
        ):
            raise ValueError(
                "connection must be supplied without direct client/connection settings"
            )
        super().__init__(client=client, timeout=timeout)
        self._api_key = api_key
        self._organization = organization
        self._connection = connection

    def _build_client(self) -> Any:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise BackendError(
                "OpenAI backend requires lmpool-providers[openai]; "
                "pip install 'lmpool-providers[openai]'.",
                classification=FailureKind.STRUCTURAL,
            ) from exc
        kwargs: dict[str, Any] = {"max_retries": 0}
        if self._connection is not None:
            binding = self._connection
            return AsyncOpenAI(
                api_key=binding.credential.resolve(),
                base_url=binding.endpoint,
                organization=binding.options.get("organization", ""),
                project=binding.options.get("project", ""),
                timeout=binding.timeout_seconds,
                max_retries=0,
            )
        resolved_key = (
            self._api_key if self._api_key is not None else resolve_secret_env("OPENAI_API_KEY")
        )
        if resolved_key is not None:
            kwargs["api_key"] = resolved_key
        resolved_base = resolve_secret_env("OPENAI_BASE_URL")
        if resolved_base:
            kwargs["base_url"] = resolved_base
        if self._organization is not None:
            kwargs["organization"] = self._organization
        if self._timeout is not None:
            kwargs["timeout"] = self._timeout
        return AsyncOpenAI(**kwargs)


class AzureOpenAIBackend(_OpenAICompatibleBackend):
    provider_label = "Azure OpenAI"

    def __init__(
        self,
        *,
        client: object | None = None,
        azure_endpoint: str | None = None,
        api_key: str | None = None,
        api_version: str | None = None,
        timeout: float | None = None,
        connection: ConnectionBinding | None = None,
    ) -> None:
        if connection is not None and any(
            value is not None for value in (client, azure_endpoint, api_key, api_version, timeout)
        ):
            raise ValueError(
                "connection must be supplied without direct client/connection settings"
            )
        super().__init__(client=client, timeout=timeout)
        self._azure_endpoint = azure_endpoint
        self._api_key = api_key
        self._api_version = api_version
        self._connection = connection

    def _build_client(self) -> Any:
        try:
            from openai import AsyncAzureOpenAI, AsyncOpenAI
        except ImportError as exc:
            raise BackendError(
                "Azure OpenAI backend requires lmpool-providers[openai]; "
                "pip install 'lmpool-providers[openai]'.",
                classification=FailureKind.STRUCTURAL,
            ) from exc

        if self._connection is not None:
            binding = self._connection
            if binding.endpoint is None:
                raise BackendError(
                    "Captured Azure connection has no endpoint; supply an explicit pool revision.",
                    classification=FailureKind.STRUCTURAL,
                )
            if not binding.endpoint.endswith("/openai/v1") and binding.api_version is None:
                raise BackendError(
                    "Captured Azure connection has no API version; "
                    "supply an explicit pool revision.",
                    classification=FailureKind.STRUCTURAL,
                )
            api_key = binding.credential.resolve()
            if binding.endpoint.endswith("/openai/v1"):
                return AsyncOpenAI(
                    base_url=binding.endpoint + "/",
                    api_key=api_key,
                    organization="",
                    project="",
                    timeout=binding.timeout_seconds,
                    max_retries=0,
                )

            class CapturedApiKeyAzureClient(AsyncAzureOpenAI):
                async def _get_azure_ad_token(self) -> None:
                    return None

            return CapturedApiKeyAzureClient(
                azure_endpoint=_sanitize_azure_endpoint(binding.endpoint) or binding.endpoint,
                api_key=api_key,
                api_version=binding.api_version,
                azure_ad_token="",
                organization="",
                project="",
                timeout=binding.timeout_seconds,
                max_retries=0,
            )
        configured_endpoint = self._azure_endpoint or resolve_secret_env("AZURE_OPENAI_ENDPOINT")
        azure_endpoint = _sanitize_azure_endpoint(configured_endpoint)
        if not azure_endpoint:
            raise BackendError(
                "Azure OpenAI backend requires azure_endpoint or AZURE_OPENAI_ENDPOINT.",
                classification=FailureKind.STRUCTURAL,
            )
        api_key = self._api_key or resolve_secret_env("AZURE_OPENAI_API_KEY")
        if not api_key:
            raise BackendError(
                "Azure OpenAI backend requires api_key or AZURE_OPENAI_API_KEY.",
                classification=FailureKind.STRUCTURAL,
            )

        if configured_endpoint and configured_endpoint.rstrip("/").endswith("/openai/v1"):
            kwargs_v1: dict[str, Any] = {
                "base_url": configured_endpoint.rstrip("/") + "/",
                "api_key": api_key,
                "max_retries": 0,
            }
            if self._timeout is not None:
                kwargs_v1["timeout"] = self._timeout
            return AsyncOpenAI(**kwargs_v1)

        kwargs: dict[str, Any] = {
            "azure_endpoint": azure_endpoint,
            "api_key": api_key,
            "max_retries": 0,
            "api_version": (
                self._api_version
                or resolve_secret_env("AZURE_OPENAI_API_VERSION")
                or "2024-05-01-preview"
            ),
        }
        if self._timeout is not None:
            kwargs["timeout"] = self._timeout
        return AsyncAzureOpenAI(**kwargs)


_STRUCTURAL_ERROR_TYPES = frozenset(
    {
        "BadRequestError",
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "UnprocessableEntityError",
    }
)


def _provider_error(exc: Exception, provider_label: str, model_name: str) -> Exception:
    status_code = getattr(exc, "status_code", None)
    status_code = status_code if isinstance(status_code, int) else None
    classification = _classify_openai_error(exc, status_code)
    provider_code = _provider_code_from(exc)
    retry_after = _retry_after_seconds(exc) if classification is FailureKind.TRANSIENT else None
    detail = type(exc).__name__
    if status_code is not None:
        detail = f"{detail}, HTTP {status_code}"
    if status_code == 429:
        return RateLimitedError(
            f"{provider_label} backend rate limited model {model_name} ({detail}).",
            status_code=status_code,
            provider_code=provider_code,
            retry_after=retry_after,
        )
    return BackendError(
        f"{provider_label} backend failed for model {model_name} ({detail}).",
        status_code=status_code,
        provider_code=provider_code,
        retry_after=retry_after,
        classification=classification,
    )


def _classify_openai_error(exc: Exception, status_code: int | None) -> FailureKind:
    if type(exc).__name__ in _STRUCTURAL_ERROR_TYPES:
        return FailureKind.STRUCTURAL
    if status_code is not None and status_code in STRUCTURAL_STATUS_CODES:
        return FailureKind.STRUCTURAL
    return FailureKind.TRANSIENT


def _retry_after_seconds(exc: Exception) -> float | None:
    headers = getattr(exc, "headers", None)
    if headers is None:
        headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        return None
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        try:
            value = headers.get(name)
        except Exception:
            return None
        if value is None:
            continue
        try:
            seconds = float(value) * scale
        except (TypeError, ValueError):
            continue
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    return None


def _provider_code_from(exc: Exception) -> str | None:
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code:
        return code
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        body_code = body.get("code")
        if isinstance(body_code, str) and body_code:
            return body_code
    return None


def _raise_if_content_filtered(response: object, *, usage: Usage | None = None) -> None:
    choices = _field(response, "choices")
    if not isinstance(choices, Sequence) or not choices:
        return
    finish_reason = _field(choices[0], "finish_reason")
    message = _field(choices[0], "message")
    if _field(message, "refusal"):
        raise ContentFilterError(
            "refusal", usage=usage, reasoning_tokens=extract_reasoning_tokens(response)
        )
    if finish_reason != "content_filter":
        return
    annotation = _field(message, "content_filter_results")
    raise ContentFilterError(
        "content_filter",
        dict(annotation) if isinstance(annotation, Mapping) else None,
        usage=usage,
        reasoning_tokens=extract_reasoning_tokens(response),
    )


def _content_from_response(response: object) -> str:
    choices = _field(response, "choices")
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)) or not choices:
        raise BackendError(
            "OpenAI response has no valid choices.", classification=FailureKind.STRUCTURAL
        )
    message = _field(choices[0], "message")
    if message is None:
        raise BackendError(
            "OpenAI response choice has no message.", classification=FailureKind.STRUCTURAL
        )
    content = _field(message, "content")
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        parts: list[str] = []
        for block in content:
            text = _field(block, "text")
            if text is not None:
                parts.append(str(text))
        return "".join(parts)
    if content is None:
        raise BackendError(
            "OpenAI response message has no content.", classification=FailureKind.STRUCTURAL
        )
    return str(content)


def _usage_from_response(response: object) -> Usage:
    usage = _field(response, "usage")
    input_tokens = _int_field(usage, ("prompt_tokens", "input_tokens"))
    output_tokens = _int_field(usage, ("completion_tokens", "output_tokens"))
    cached = _int_field(
        usage,
        ("cached_input_tokens", "cached_prompt_tokens", "cache_read_input_tokens"),
    )
    if cached == 0:
        details = _field(usage, "prompt_tokens_details")
        cached = _int_field(details, ("cached_tokens",))
    if cached == 0:
        details = _field(usage, "input_tokens_details")
        cached = _int_field(details, ("cached_tokens",))
    return create_usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached,
    )


def _raw_metadata(response: object) -> Mapping[str, Any]:
    model_dump = getattr(response, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(mode="json")
        if isinstance(dumped, Mapping):
            return dict(dumped)
    if isinstance(response, Mapping):
        mapping = cast(Mapping[str, Any], response)
        return dict(mapping)
    return {}


def _field(
    value: object | None,
    name: str,
    default: object | None = None,
) -> object | None:
    if value is None:
        return default
    if isinstance(value, Mapping):
        mapping = cast(Mapping[str, Any], value)
        return mapping.get(name, default)
    return getattr(value, name, default)


def _int_field(value: object | None, names: tuple[str, ...]) -> int:
    for name in names:
        field_value = _field(value, name)
        if field_value is not None:
            return _to_int(field_value)
    return 0


def _to_int(value: object) -> int:
    if isinstance(value, int):
        return value
    try:
        return int(str(value))
    except (TypeError, ValueError, OverflowError):
        raise InvalidRequestError("provider token usage must be an integer") from None


def _sanitize_azure_endpoint(endpoint: str | None) -> str | None:
    if endpoint is None:
        return None
    if endpoint.endswith("/openai/v1"):
        return endpoint[:-10]
    if endpoint.endswith("/openai/v1/"):
        return endpoint[:-11]
    return endpoint


def _batch_ref(
    batch: object,
    model_spec: ModelSpec,
    *,
    submission_key: str,
    previous: ProviderBatchRef | None = None,
) -> ProviderBatchRef:
    from lmpool.batch.models import ProviderBatchRef, normalize_provider_status

    raw_status = str(_field(batch, "status", ""))
    status = normalize_provider_status(raw_status)
    counts = _field(batch, "request_counts", {})
    total = _int_field(counts, ("total",))
    metadata = dict(_raw_metadata(batch))
    if metadata.get("errors") is not None:
        errors = _field(metadata["errors"], "data")
        metadata["errors"] = {
            "count": len(errors)
            if isinstance(errors, Sequence) and not isinstance(errors, (str, bytes))
            else None
        }
    return ProviderBatchRef(
        provider=model_spec.provider,
        pool_model_name=model_spec.name,
        provider_model=model_spec.model,
        submission_key=submission_key,
        external_batch_id=str(_field(batch, "id")),
        input_file_id=_optional_batch_field(batch, "input_file_id"),
        status=status,
        raw_status=raw_status,
        custom_ids=() if previous is None else previous.custom_ids,
        output_file_id=_optional_batch_field(batch, "output_file_id"),
        error_file_id=_optional_batch_field(batch, "error_file_id"),
        request_count=total,
        created_at=_timestamp_field(batch, "created_at"),
        completed_at=_timestamp_field(batch, "completed_at"),
        last_refreshed_at=str(int(time.time())),
        extra=metadata,
    )


def _optional_batch_field(value: object, name: str) -> str | None:
    item = _field(value, name)
    return None if item is None else str(item)


def _timestamp_field(value: object, name: str) -> str | None:
    item = _field(value, name)
    return None if item is None else str(item)
