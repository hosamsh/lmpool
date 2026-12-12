from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, runtime_checkable

from lmpool.decision.types import DecisionCall, DecisionResult
from lmpool.planning.budget import AdditionalInputCapacity, output_token_reservation
from lmpool.planning.estimator import TokenEstimator
from lmpool.planning.plan import ExecutionPlan
from lmpool.request import CompletionRequest, Message
from lmpool.request_options import ReasoningEffort
from lmpool.response import CompletionResponse, Usage
from lmpool.structured import ResponseFormat

if TYPE_CHECKING:
    from lmpool.backends.base import BackendResult
    from lmpool.execution.budget_guard import CostBudgetGuard
    from lmpool.execution.units import ExecutionObserver, ResultValidator
    from lmpool.model import ModelSpec, PoolPolicy
    from lmpool.planning.plan import ReduceRequest, WorkUnit
    from lmpool.tracing.recorder import JobTrace

SnapshotT = TypeVar("SnapshotT")
OperationT = TypeVar("OperationT")

__all__ = [
    "AcceptedUnit",
    "DiagnosticSink",
    "ProviderCall",
    "SupportsBatchOperations",
    "SupportsBudgeting",
    "SupportsCheckpoints",
    "SupportsCompletion",
    "SupportsDecisions",
    "SupportsOnlineExecution",
    "SupportsProviderCall",
    "build_provider_call",
]


@dataclass(frozen=True, slots=True)
class ProviderCall:
    model: str
    messages: tuple[Message, ...] = ()
    content: str | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    reasoning_effort: ReasoningEffort | None = None
    response_format: ResponseFormat | None = None
    unit_id: str | None = None
    part_id: str | None = None
    chunk_index: int | None = None
    pool_model: str | None = None
    provider_options: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}), hash=False
    )


@dataclass(frozen=True, slots=True)
class AcceptedUnit:
    unit_id: str
    model_name: str
    provider_model: str
    provider: str
    content: str
    usage: Usage
    cost: Decimal
    part_id: str | None = None
    chunk_index: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    semantic_identity: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "model_name": self.model_name,
            "provider_model": self.provider_model,
            "provider": self.provider,
            "content": self.content,
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "output_tokens": self.usage.output_tokens,
                "cached_input_tokens": self.usage.cached_input_tokens,
                "cache_write_input_tokens": self.usage.cache_write_input_tokens,
            },
            "cost": str(self.cost),
            "part_id": self.part_id,
            "chunk_index": self.chunk_index,
            "metadata": dict(self.metadata),
            "semantic_identity": self.semantic_identity,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AcceptedUnit:
        usage = value.get("usage", {})
        return cls(
            unit_id=str(value["unit_id"]),
            model_name=str(value["model_name"]),
            provider_model=str(value["provider_model"]),
            provider=str(value["provider"]),
            content=str(value["content"]),
            usage=Usage(
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
                cached_input_tokens=int(usage.get("cached_input_tokens", 0)),
                cache_write_input_tokens=int(usage.get("cache_write_input_tokens", 0)),
            ),
            cost=Decimal(str(value.get("cost", "0"))),
            part_id=None if value.get("part_id") is None else str(value["part_id"]),
            chunk_index=None if value.get("chunk_index") is None else int(value["chunk_index"]),
            metadata=dict(value.get("metadata", {})),
            semantic_identity=None
            if value.get("semantic_identity") is None
            else str(value["semantic_identity"]),
        )


AcceptanceCallback = Callable[[AcceptedUnit], Awaitable[None]]


def build_provider_call(
    work_unit: WorkUnit | ReduceRequest,
    model_spec: Any,
    request: CompletionRequest | None = None,
) -> ProviderCall:
    messages = work_unit.messages
    if not messages and request is not None:
        messages = request.messages
    requested_output_tokens = (
        work_unit.requested_output_tokens
        if work_unit.requested_output_tokens is not None
        else (None if request is None else request.max_output_tokens)
    )
    supports_reasoning = getattr(model_spec, "supports_reasoning", None)
    reasoning_effort = (
        None if supports_reasoning is False or request is None else request.reasoning_effort
    )
    return ProviderCall(
        model=model_spec.model,
        messages=tuple(messages),
        content=work_unit.content or None,
        max_output_tokens=output_token_reservation(model_spec, requested_output_tokens),
        temperature=None if request is None else request.temperature,
        reasoning_effort=reasoning_effort,
        response_format=None if request is None else request.response_format,
        unit_id=work_unit.id,
        part_id=work_unit.part_id,
        chunk_index=getattr(work_unit, "chunk_index", None),
        pool_model=model_spec.name,
        provider_options=getattr(model_spec, "provider_options", MappingProxyType({})),
    )


@runtime_checkable
class SupportsCompletion(Protocol):
    async def complete(
        self,
        request: CompletionRequest,
        *,
        validate_result: ResultValidator | None = None,
    ) -> CompletionResponse: ...


@runtime_checkable
class SupportsBudgeting(Protocol):
    @property
    def estimator(self) -> TokenEstimator: ...

    def additional_input_capacity(
        self,
        *,
        fixed_messages: Sequence[Message],
        max_output_tokens: int | None = None,
    ) -> AdditionalInputCapacity: ...


@runtime_checkable
class SupportsOnlineExecution(Protocol):
    def plan(self, request: CompletionRequest) -> ExecutionPlan: ...

    async def execute_plan(
        self,
        request: CompletionRequest,
        plan: ExecutionPlan,
        *,
        validate_result: ResultValidator | None = None,
        on_accepted: AcceptanceCallback | None = None,
        observer: ExecutionObserver | None = None,
        initial_completed: Sequence[AcceptedUnit] = (),
        max_attempts: int | None = None,
        cost_budget_guard: CostBudgetGuard | None = None,
    ) -> CompletionResponse: ...


@runtime_checkable
class SupportsBatchOperations(Protocol):
    def prepare_submission(
        self,
        request: CompletionRequest,
        *,
        validate_result: ResultValidator | None = None,
        validator_id: str | None = None,
    ) -> OperationT: ...

    def attach(
        self,
        snapshot: SnapshotT,
        *,
        validate_result: ResultValidator | None = None,
        validator_id: str | None = None,
    ) -> OperationT: ...

    def attach_for_cancellation(self, snapshot: SnapshotT) -> OperationT: ...


@runtime_checkable
class SupportsProviderCall(Protocol):
    async def complete(self, call: ProviderCall) -> BackendResult: ...


@runtime_checkable
class SupportsDecisions(Protocol):
    async def decide(
        self,
        call: DecisionCall,
        *,
        timeout_seconds: float | None = None,
        max_attempts: int | None = None,
    ) -> DecisionResult: ...


@runtime_checkable
class SupportsCheckpoints(Protocol):
    def on_accepted(self, unit: AcceptedUnit) -> Awaitable[None]: ...


@runtime_checkable
class DiagnosticSink(Protocol):
    async def start_job(
        self,
        *,
        request: CompletionRequest,
        plan: ExecutionPlan,
        models: Sequence[ModelSpec],
        policy: PoolPolicy | None,
    ) -> JobTrace: ...
