
from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import replace

from lmpool_resilience.health import HealthRegistry

from lmpool.decision.types import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionBackend,
    DecisionCall,
    DecisionResult,
    ScoreQuestion,
)
from lmpool.errors import (
    BackendError,
    CapacityTimeoutError,
    FailureKind,
    InvalidRequestError,
    LMPoolError,
    ModelUnavailableError,
    ProviderCapabilityError,
    StructuredOutputError,
)
from lmpool.execution.failures import classify_failure
from lmpool.execution.retry import RetryPolicy, retry_with_failover
from lmpool.execution.units import cost_for
from lmpool.logging import get_logger
from lmpool.model import ModelSpec
from lmpool.planning.estimator import TokenEstimator
from lmpool.scheduling.capacity import CapacityState
from lmpool.validation import require_finite_number

logger = get_logger("decision")

DECISION_OUTPUT_RESERVE_TOKENS = 256

__all__ = ["DECISION_OUTPUT_RESERVE_TOKENS", "DecisionExecutor"]


class DecisionExecutor:
    def __init__(
        self,
        *,
        models: Sequence[ModelSpec],
        backends: Mapping[str, DecisionBackend],
        health: HealthRegistry,
        capacity_state: CapacityState,
        estimator: TokenEstimator,
        retry_policy: RetryPolicy | None = None,
        capacity_timeout_seconds: float = 60.0,
        output_reserve_tokens: int = DECISION_OUTPUT_RESERVE_TOKENS,
    ) -> None:
        self._models = tuple(models)
        self._backends = dict(backends)
        self._health = health
        self._capacity_state = capacity_state
        self._estimator = estimator
        self._retry_policy = retry_policy
        self._capacity_timeout_seconds = capacity_timeout_seconds
        self._output_reserve_tokens = output_reserve_tokens

    async def decide(
        self,
        call: DecisionCall,
        *,
        timeout_seconds: float | None = None,
        max_attempts: int | None = None,
    ) -> DecisionResult:
        if call.model is not None:
            raise InvalidRequestError(
                "DecisionCall.model is set by the pool for each candidate; select "
                "models through the pool configuration instead"
            )
        if timeout_seconds is not None:
            require_finite_number(
                timeout_seconds,
                "timeout_seconds",
                error_cls=InvalidRequestError,
                exclusive_minimum=0,
            )
        estimated = await asyncio.to_thread(_estimate_decision_tokens, self._estimator, call)
        candidates = self._candidates(estimated)
        policy = self._retry_policy
        if max_attempts is not None:
            policy = (
                RetryPolicy(max_attempts=max_attempts)
                if policy is None
                else replace(policy, max_attempts=max_attempts)
            )

        async def attempt(model: ModelSpec, _index: int) -> DecisionResult:
            return await self._decide_on_one(
                model, call, estimated=estimated, timeout_seconds=timeout_seconds
            )

        return await retry_with_failover(
            candidates,
            attempt,
            policy=policy,
            operation_name="decision call",
        )

    def _backend_for(self, model: ModelSpec) -> DecisionBackend | None:
        backend = self._backends.get(model.name) or self._backends.get(model.provider)
        return backend if isinstance(backend, DecisionBackend) else None

    def _candidates(self, estimated: int) -> tuple[ModelSpec, ...]:
        required = estimated + self._output_reserve_tokens
        candidates: list[ModelSpec] = []
        capable: list[str] = []
        for model in self._models:
            if self._backend_for(model) is None:
                continue
            capable.append(model.name)
            limits = model.limits
            if required > limits.effective_context_window:
                continue
            if limits.tokens_per_minute is not None and required > limits.tokens_per_minute:
                continue
            if self._output_reserve_tokens > limits.max_output_tokens:
                continue
            candidates.append(model)
        if not candidates:
            if capable:
                raise CapacityTimeoutError(
                    "no decision-capable model fits the input plus output reserve "
                    "within its context, TPM and max_output_tokens limits "
                    f"(estimated input {estimated} tokens + "
                    f"{self._output_reserve_tokens} reserve); decision-capable "
                    f"models: {', '.join(capable)}"
                )
            raise ProviderCapabilityError(
                "no model in this pool resolves a decision backend; inject "
                "decision_backends or use a provider whose adapter declares the "
                "'decisions' capability"
            )
        return tuple(sorted(candidates, key=lambda model: (-model.quality, model.name)))

    async def _decide_on_one(
        self,
        model: ModelSpec,
        call: DecisionCall,
        *,
        estimated: int,
        timeout_seconds: float | None,
    ) -> DecisionResult:
        backend = self._backend_for(model)
        if backend is None:
            raise ModelUnavailableError(f"no decision backend for model {model.name!r}")
        admission = self._health.try_admit(model.name)
        if not admission.allowed:
            raise ModelUnavailableError(
                f"model {model.name!r} is not admitting decision calls right now"
            )
        reservation = None
        reported_usage = None
        started = time.monotonic()
        try:
            async with AsyncExitStack() as stack:
                if admission.probe:
                    stack.callback(self._health.release_probe, model.name)
                reservation = await self._reserve_with_wait(model, estimated)
                if reservation is None:
                    raise CapacityTimeoutError(
                        f"timed out waiting for decision capacity on {model.name!r}"
                    )
                dispatched = replace(call, model=model.model)
                try:
                    if timeout_seconds is None:
                        result = await backend.decide(dispatched)
                    else:
                        result = await asyncio.wait_for(
                            backend.decide(dispatched), timeout=timeout_seconds
                        )
                except TimeoutError as exc:
                    raise BackendError(
                        f"decision call on {model.name!r} timed out",
                        classification=FailureKind.TRANSIENT,
                    ) from exc
                except BackendError:
                    raise
                except Exception as exc:
                    raise BackendError(
                        f"decision call on {model.name!r} failed: {exc}",
                        classification=classify_failure(exc),
                    ) from exc
                reported_usage = result.usage
                answers = _validated_answers(call, result)
                cost = cost_for(model, result.usage)
                self._health.record_success(model.name)
                return DecisionResult(
                    answers=answers,
                    model_name=result.model_name or model.name,
                    usage=result.usage,
                    cost=cost,
                    latency=time.monotonic() - started,
                    raw_metadata=result.raw_metadata,
                )
        except LMPoolError as exc:
            if not isinstance(exc, ModelUnavailableError):
                self._health.record_failure(
                    model.name,
                    classify_failure(exc),
                    retry_after=getattr(exc, "retry_after", None),
                )
            logger.info(
                "lmpool.decision.attempt_failed",
                extra={"model": model.name, "error": type(exc).__name__},
            )
            raise
        finally:
            if reservation is not None:
                await self._capacity_state.release(reservation, usage=reported_usage)

    async def _reserve_with_wait(self, model: ModelSpec, estimated: int):
        deadline = time.monotonic() + self._capacity_timeout_seconds
        capacity = self._capacity_state.capacities.get(model.name)
        if capacity is None:
            return None
        tokens = estimated + self._output_reserve_tokens
        while True:
            reservation = await capacity.reserve(tokens=tokens, requests=1)
            if reservation is not None:
                return reservation
            if time.monotonic() >= deadline:
                return None
            await asyncio.sleep(0.05)


def _estimate_decision_tokens(estimator: TokenEstimator, call: DecisionCall) -> int:
    texts = [call.state]
    for question in call.questions:
        texts.extend((question.question_id, question.instructions))
        if isinstance(question, ChoiceQuestion):
            texts.extend(question.options)
        elif isinstance(question, ScoreQuestion):
            texts.extend(question.levels)
    return sum(estimator.count_text(text) for text in texts)


def _validated_answers(call: DecisionCall, result: DecisionResult) -> Mapping[str, DecisionAnswer]:
    expected = {question.question_id: question for question in call.questions}
    answers = dict(result.answers)
    missing = sorted(set(expected) - set(answers))
    unknown = sorted(set(answers) - set(expected))
    if missing or unknown:
        raise StructuredOutputError(
            "decision answers do not match the asked questions "
            f"(missing: {missing or '-'}, unknown: {unknown or '-'})"
        )
    for question_id, question in expected.items():
        answer = answers[question_id]
        if isinstance(question, ChoiceQuestion) and isinstance(answer, ChoiceAnswer):
            if answer.choice not in question.options:
                raise StructuredOutputError(
                    f"decision answer {question_id!r} chose {answer.choice!r}, "
                    "which is not one of the declared options"
                )
    return answers
