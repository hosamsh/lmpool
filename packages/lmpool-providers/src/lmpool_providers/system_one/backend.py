
from __future__ import annotations

import asyncio
import math
import os
import time
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit

from lmpool.connections import ConnectionBinding, normalize_endpoint
from lmpool.decision.types import (
    BooleanAnswer,
    BooleanQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionCall,
    DecisionQuestion,
    DecisionResult,
    ScoreAnswer,
    ScoreQuestion,
)
from lmpool.errors import (
    STRUCTURAL_STATUS_CODES,
    BackendError,
    ConfigurationError,
    FailureKind,
    RateLimitedError,
)
from lmpool.logging import get_logger
from lmpool.response import Usage

if TYPE_CHECKING:
    import httpx

logger = get_logger("system_one")

API_KEY_ENV = "SYSTEM_ONE_API_KEY"
ENDPOINT_ENV = "SYSTEM_ONE_ENDPOINT"
AUTH_ENV = "SYSTEM_ONE_AUTH"
DEFAULT_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
DEFAULT_TIMEOUT_SECONDS = 60.0

_ANSWER_TYPES: dict[type, str] = {
    BooleanQuestion: "noul",
    ChoiceQuestion: "choice",
    ScoreQuestion: "score",
}
_STATUS_HINTS = {
    401: "check the credential and authentication scheme",
    403: "check the identity's access to the model or deployment",
    404: f"check {ENDPOINT_ENV} against the deployment details page",
    422: "check the model or deployment name and question definitions",
}


def _configuration_error(message: str) -> BackendError:
    return BackendError(message, classification=FailureKind.STRUCTURAL)


def _malformed(detail: str) -> BackendError:
    return BackendError(
        f"System One response is malformed: {detail}",
        classification=FailureKind.STRUCTURAL,
    )


def system_one_url(endpoint: str) -> str:
    try:
        return normalize_endpoint(endpoint)
    except ConfigurationError:
        raise _configuration_error(
            f"{ENDPOINT_ENV} (or endpoint=) must be an absolute http(s) URL "
            "without credentials, a query string or fragment"
        ) from None


def _authentication(value: str) -> str:
    if not isinstance(value, str) or value not in {"bearer", "api_key"}:
        raise _configuration_error("System One auth must be 'bearer' or 'api_key'")
    return value


def _resolve_url(endpoint: str | None) -> str:
    value = os.environ.get(ENDPOINT_ENV, DEFAULT_ENDPOINT) if endpoint is None else endpoint
    return system_one_url(value)


def _resolve_api_key(api_key: str | None) -> str:
    key = (os.environ.get(API_KEY_ENV, "") if api_key is None else api_key).strip()
    if not key:
        raise _configuration_error(f"System One backend requires api_key or {API_KEY_ENV}")
    if urlsplit(key).scheme in {"http", "https"}:
        raise _configuration_error(
            f"{API_KEY_ENV} (or api_key=) holds a URL, not an API key; copy the key "
            "from your service's credential settings"
        )
    if any(character.isspace() or not character.isascii() for character in key):
        raise _configuration_error("System One credentials must be ASCII without whitespace")
    return key


def _question_payload(question: DecisionQuestion) -> dict[str, Any]:
    if isinstance(question, BooleanQuestion):
        return {"type": "noul", "instructions": question.instructions}
    if isinstance(question, ChoiceQuestion):
        return {
            "type": "choice",
            "instructions": question.instructions,
            "criteria": dict.fromkeys(question.options),
        }
    if isinstance(question, ScoreQuestion):
        return {
            "type": "score",
            "instructions": question.instructions,
            "criteria": list(question.levels),
        }
    raise BackendError(
        f"unsupported question type for System One: {type(question).__name__}",
        classification=FailureKind.STRUCTURAL,
    )


def _probability(value: object, question_id: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise _malformed(f"question {question_id!r} reported a probability outside [0, 1]")
    return float(value)


def _probabilities(value: object, keys: Sequence[str], question_id: str) -> dict[str, float]:
    if not isinstance(value, Mapping) or set(value) != set(keys):
        raise _malformed(
            f"question {question_id!r} probabilities do not cover exactly the declared values"
        )
    probabilities = cast(Mapping[str, object], value)
    return {key: _probability(probabilities[key], question_id) for key in keys}


def _score_level(answer: Mapping[str, Any], question: ScoreQuestion) -> str:
    indexes = [str(index) for index in range(len(question.levels))]
    legend = answer.get("legend")
    if not isinstance(legend, Mapping) or dict(legend) != dict(
        zip(indexes, question.levels, strict=True)
    ):
        raise _malformed(
            f"score question {question.question_id!r} legend does not match the declared rubric"
        )
    probabilities = _probabilities(answer.get("probabilities"), indexes, question.question_id)
    if not any(probabilities.values()):
        raise _malformed(f"score question {question.question_id!r} has no level probability")
    return question.levels[int(max(indexes, key=probabilities.__getitem__))]


def _answer(question: DecisionQuestion, answers: Mapping[str, Any]) -> DecisionAnswer:
    question_id = question.question_id
    expected = _ANSWER_TYPES[type(question)]
    answer = answers.get(question_id)
    if not isinstance(answer, Mapping) or answer.get("type") != expected:
        raise _malformed(f"question {question_id!r} has no {expected} answer")
    if isinstance(question, BooleanQuestion):
        return BooleanAnswer(probability_true=_probability(answer.get("noul"), question_id))
    if isinstance(question, ChoiceQuestion):
        choice = answer.get("choice")
        if not isinstance(choice, str) or choice not in question.options:
            raise _malformed(f"choice question {question_id!r} selected an undeclared option")
        distribution = _probabilities(answer.get("probabilities"), question.options, question_id)
        return ChoiceAnswer(choice=choice, distribution=distribution)
    return ScoreAnswer(level=_score_level(answer, question))


def _usage(payload: Mapping[str, Any]) -> Usage:
    usage = payload.get("usage")
    if not isinstance(usage, Mapping):
        raise _malformed("response has no token usage")
    counts: dict[str, int] = {}
    for name in ("input_tokens", "output_tokens"):
        value = usage.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise _malformed(f"usage {name} is not a non-negative integer")
        counts[name] = value
    if "cached_input_tokens" in usage:
        cached = usage["cached_input_tokens"]
        if isinstance(cached, bool) or not isinstance(cached, int) or cached < 0:
            raise _malformed("usage cached_input_tokens is not a non-negative integer")
        counts["cached_input_tokens"] = cached
    return Usage(**counts)


def _payload(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        raise _malformed("response body is not JSON") from None
    if not isinstance(payload, dict) or not isinstance(payload.get("answers"), Mapping):
        raise _malformed("response has no answers object")
    return payload


def _retry_after(headers: Mapping[str, str]) -> float | None:
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            seconds = float(value) * scale
        except ValueError:
            continue
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    return None


def _provider_code(response: httpx.Response) -> str | None:
    try:
        body = response.json()
    except ValueError:
        return None
    error = body.get("error") if isinstance(body, Mapping) else None
    code = error.get("code") if isinstance(error, Mapping) else None
    return code if isinstance(code, str) and code else None


def _status_error(response: httpx.Response, deployment: str) -> BackendError:
    status = response.status_code
    request_id = (
        response.headers.get("apim-request-id")
        or response.headers.get("x-typesafe-request-id")
        or response.headers.get("x-request-id")
    )
    detail = f"HTTP {status}" + (f", request id {request_id}" if request_id else "")
    provider_code = _provider_code(response)
    if status == 429:
        return RateLimitedError(
            f"System One rate limited model {deployment!r} ({detail})",
            status_code=status,
            provider_code=provider_code,
            retry_after=_retry_after(response.headers),
        )
    structural = status in STRUCTURAL_STATUS_CODES
    hint = _STATUS_HINTS.get(status)
    return BackendError(
        f"System One request for model {deployment!r} failed ({detail})"
        + (f"; {hint}" if hint else ""),
        status_code=status,
        provider_code=provider_code,
        retry_after=None if structural else _retry_after(response.headers),
        classification=FailureKind.STRUCTURAL if structural else FailureKind.TRANSIENT,
    )


class SystemOneBackend:
    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        endpoint: str | None = None,
        api_key: str | None = None,
        auth: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        connection: ConnectionBinding | None = None,
    ) -> None:
        if client is not None and (api_key is not None or auth is not None or timeout is not None):
            raise ValueError(
                "api_key, auth and timeout configure the backend's own client; an injected "
                "client must carry its own authentication and timeout"
            )
        if model is not None and (not isinstance(model, str) or not model):
            raise ValueError("model must be a non-empty model or deployment name")
        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a finite number of seconds greater than zero")
        self._client = client
        self._owns_client = client is None
        self._client_lock = asyncio.Lock()
        self._closed = False
        self._endpoint = endpoint
        self._url: str | None = None
        self._api_key = api_key
        selected_auth = auth
        if connection is not None:
            selected_auth = connection.options.get("auth") or "bearer"
        elif selected_auth is None:
            selected_auth = "bearer" if client is not None else os.environ.get(AUTH_ENV, "bearer")
        self._auth = _authentication(selected_auth)
        self._model = model
        self._timeout = DEFAULT_TIMEOUT_SECONDS if timeout is None else float(timeout)
        self._connection = connection
        if connection is not None:
            if (
                client is not None
                or endpoint is not None
                or api_key is not None
                or auth is not None
                or timeout is not None
            ):
                raise ValueError(
                    "connection must be supplied without direct client/connection settings"
                )
            self._endpoint = connection.endpoint or ""
            self._timeout = connection.timeout_seconds

    def _build_client(self) -> httpx.AsyncClient:
        try:
            import httpx
        except ImportError as exc:
            raise BackendError(
                "System One requires lmpool-providers[system-one]; "
                "pip install 'lmpool-providers[system-one]'.",
                classification=FailureKind.STRUCTURAL,
            ) from exc

        key = _resolve_api_key(
            self._api_key if self._connection is None else self._connection.credential.resolve()
        )
        headers = {"Accept": "application/json"}
        if self._auth == "bearer":
            headers["Authorization"] = f"Bearer {key}"
        else:
            headers["api-key"] = key
        return httpx.AsyncClient(
            headers=headers,
            timeout=self._timeout,
        )

    async def _resolve(self) -> tuple[str, httpx.AsyncClient]:
        async with self._client_lock:
            if self._closed:
                raise BackendError(
                    "System One backend is closed",
                    classification=FailureKind.STRUCTURAL,
                )
            if self._url is None:
                self._url = _resolve_url(self._endpoint)
            if self._client is None:
                building = asyncio.create_task(asyncio.to_thread(self._build_client))
                try:
                    self._client = await asyncio.shield(building)
                except asyncio.CancelledError as cancelled:
                    try:
                        self._client = await building
                    finally:
                        raise cancelled
                logger.info("lmpool.system_one.client_built")
            return self._url, self._client

    async def aclose(self) -> None:
        async with self._client_lock:
            if self._closed:
                return
            self._closed = True
            if self._owns_client and self._client is not None:
                await self._client.aclose()

    async def decide(self, call: DecisionCall) -> DecisionResult:
        started = time.monotonic()
        if call.model is not None and self._model is not None and call.model != self._model:
            raise BackendError(
                f"System One backend is bound to model {self._model!r} but "
                f"the pool dispatched {call.model!r}; configure the pool model as "
                f"{self._model!r} or construct SystemOneBackend without a model",
                classification=FailureKind.STRUCTURAL,
            )
        deployment = call.model if call.model is not None else self._model
        if deployment is None:
            raise BackendError(
                "System One calls need a model or deployment name: set the pool model's "
                "`model` or construct SystemOneBackend(model=...)",
                classification=FailureKind.STRUCTURAL,
            )
        url, client = await self._resolve()
        body = {
            "model": deployment,
            "state": call.state,
            "questions": {
                question.question_id: _question_payload(question) for question in call.questions
            },
        }
        try:
            import httpx
        except ImportError as exc:
            raise BackendError(
                "System One requires lmpool-providers[system-one]; "
                "pip install 'lmpool-providers[system-one]'.",
                classification=FailureKind.STRUCTURAL,
            ) from exc

        try:
            response = await client.post(url, json=body)
        except httpx.TimeoutException:
            raise BackendError(
                f"System One request for model {deployment!r} timed out",
                classification=FailureKind.TRANSIENT,
            ) from None
        except httpx.HTTPError as exc:
            raise BackendError(
                f"System One request for model {deployment!r} failed "
                f"({type(exc).__name__})",
                classification=FailureKind.TRANSIENT,
            ) from None
        if not response.is_success:
            raise _status_error(response, deployment)
        payload = _payload(response)
        answers = {
            question.question_id: _answer(question, payload["answers"])
            for question in call.questions
        }
        model_name = payload.get("model")
        return DecisionResult(
            answers=answers,
            model_name=model_name if isinstance(model_name, str) and model_name else deployment,
            usage=_usage(payload),
            cost=Decimal("0"),
            latency=time.monotonic() - started,
            raw_metadata=payload,
        )
