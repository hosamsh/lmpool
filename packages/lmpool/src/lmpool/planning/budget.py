
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lmpool.model import ModelSpec

DEFAULT_OUTPUT_TOKENS = 1024


def output_token_reservation(model: ModelSpec, requested: int | None) -> int:
    return (
        min(DEFAULT_OUTPUT_TOKENS, int(model.limits.max_output_tokens))
        if requested is None
        else requested
    )


REASON_OUTPUT_EXCEEDS_MODEL_MAX = "requested_output_tokens_exceeds_model_max"
REASON_NO_CONTEXT_AFTER_OUTPUT = "no_context_after_output_reservation"
REASON_FIXED_INPUT_EXCEEDS_CONTEXT = "fixed_input_exceeds_effective_context"
REASON_FIXED_INPUT_EXCEEDS_CONTEXT_AFTER_OUTPUT = (
    "fixed_input_exceeds_context_after_output_reservation"
)
REASON_TPM_BELOW_REQUEST_SHAPE = "tokens_per_minute_below_request_shape"


@dataclass(frozen=True, slots=True)
class ModelAdditionalInputCapacity:
    model_name: str
    hard_tokens: int
    throughput_optimized_tokens: int
    reserved_output_tokens: int
    eligible: bool
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.hard_tokens < 0 or self.throughput_optimized_tokens < 0:
            raise ValueError("capacity tokens cannot be negative")
        if self.throughput_optimized_tokens > self.hard_tokens:
            raise ValueError("throughput capacity cannot exceed the hard ceiling")
        if self.eligible and self.reasons:
            raise ValueError("eligible models do not carry ineligibility reasons")
        if not self.eligible and not self.reasons:
            raise ValueError("ineligible models must carry at least one reason")


@dataclass(frozen=True, slots=True)
class AdditionalInputCapacity:
    fixed_input_tokens: int
    max_output_tokens: int
    per_model: tuple[ModelAdditionalInputCapacity, ...]

    def __post_init__(self) -> None:
        if self.fixed_input_tokens < 0:
            raise ValueError("fixed_input_tokens cannot be negative")
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")

    @property
    def eligible_models(self) -> tuple[str, ...]:
        return tuple(entry.model_name for entry in self.per_model if entry.eligible)

    @property
    def failover_safe_tokens(self) -> int:
        return min((entry.hard_tokens for entry in self.per_model if entry.eligible), default=0)

    @property
    def throughput_optimized_tokens(self) -> int:
        return min(
            (entry.throughput_optimized_tokens for entry in self.per_model if entry.eligible),
            default=0,
        )

    @property
    def largest_model_tokens(self) -> int:
        return max((entry.hard_tokens for entry in self.per_model), default=0)

    @property
    def by_model(self) -> tuple[ModelAdditionalInputCapacity, ...]:
        return self.per_model


def compute_additional_input_capacity(
    models: Sequence[ModelSpec],
    *,
    fixed_input_tokens: int,
    max_output_tokens: int | None,
    max_subrequests: int,
) -> AdditionalInputCapacity:
    if fixed_input_tokens < 0:
        raise ValueError("fixed_input_tokens cannot be negative")
    if max_output_tokens is not None and max_output_tokens <= 0:
        raise ValueError("max_output_tokens must be positive")

    subrequests = max(1, max_subrequests)
    entries: list[ModelAdditionalInputCapacity] = []
    for model in models:
        limits = model.limits
        resolved_output = output_token_reservation(model, max_output_tokens)
        if resolved_output > limits.max_output_tokens:
            entries.append(
                ModelAdditionalInputCapacity(
                    model_name=str(model.name),
                    hard_tokens=0,
                    throughput_optimized_tokens=0,
                    reserved_output_tokens=resolved_output,
                    eligible=False,
                    reasons=(REASON_OUTPUT_EXCEEDS_MODEL_MAX,),
                )
            )
            continue
        preferred_total, hard_total = limits.context_input_limits(
            output_tokens=resolved_output,
            max_subrequests=subrequests,
        )
        hard = max(0, hard_total - fixed_input_tokens)
        preferred = max(0, min(preferred_total - fixed_input_tokens, hard))
        reasons: list[str] = []
        if hard == 0:
            context_window = limits.effective_context_window
            output_consumes_window = resolved_output >= context_window
            input_consumes_window = fixed_input_tokens >= context_window
            if output_consumes_window:
                reasons.append(REASON_NO_CONTEXT_AFTER_OUTPUT)
            if input_consumes_window:
                reasons.append(REASON_FIXED_INPUT_EXCEEDS_CONTEXT)
            if not output_consumes_window and not input_consumes_window:
                if fixed_input_tokens + resolved_output > context_window:
                    reasons.append(REASON_FIXED_INPUT_EXCEEDS_CONTEXT_AFTER_OUTPUT)
            tokens_per_minute = limits.tokens_per_minute
            if tokens_per_minute is not None and (
                tokens_per_minute - resolved_output <= fixed_input_tokens
            ):
                reasons.append(REASON_TPM_BELOW_REQUEST_SHAPE)
            if not reasons:
                reasons.append(REASON_FIXED_INPUT_EXCEEDS_CONTEXT)
        entries.append(
            ModelAdditionalInputCapacity(
                model_name=str(model.name),
                hard_tokens=hard,
                throughput_optimized_tokens=preferred,
                reserved_output_tokens=resolved_output,
                eligible=hard > 0 and not reasons,
                reasons=tuple(reasons),
            )
        )
    return AdditionalInputCapacity(
        fixed_input_tokens=fixed_input_tokens,
        max_output_tokens=(
            DEFAULT_OUTPUT_TOKENS if max_output_tokens is None else int(max_output_tokens)
        ),
        per_model=tuple(entries),
    )


__all__ = [
    "DEFAULT_OUTPUT_TOKENS",
    "REASON_FIXED_INPUT_EXCEEDS_CONTEXT",
    "REASON_FIXED_INPUT_EXCEEDS_CONTEXT_AFTER_OUTPUT",
    "REASON_NO_CONTEXT_AFTER_OUTPUT",
    "REASON_OUTPUT_EXCEEDS_MODEL_MAX",
    "REASON_TPM_BELOW_REQUEST_SHAPE",
    "AdditionalInputCapacity",
    "ModelAdditionalInputCapacity",
    "compute_additional_input_capacity",
]
