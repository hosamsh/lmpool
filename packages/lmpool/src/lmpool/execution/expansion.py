from __future__ import annotations

import math
from collections.abc import Hashable
from dataclasses import dataclass, replace
from decimal import Decimal

from lmpool.costing import estimate_cost
from lmpool.errors import BackendError, ContentFilterError, StreamInterruptedError
from lmpool.execution.budget_guard import CostBudgetGuard
from lmpool.execution.units import Assignment
from lmpool.request import OutputTokenExpansion

__all__ = ["TRUNCATION_FINISH_REASONS", "UnitExpansion", "is_length_truncation"]

TRUNCATION_FINISH_REASONS = frozenset({"length", "max_tokens"})


def is_length_truncation(error: BackendError) -> bool:
    return (
        error.finish_reason in TRUNCATION_FINISH_REASONS
        and not isinstance(error, StreamInterruptedError | ContentFilterError)
        and (error.status_code is None or error.status_code < 400)
    )


@dataclass(slots=True)
class UnitExpansion:
    """Bounded output-token expansion state for one executable unit."""

    policy: OutputTokenExpansion
    unit_key: Hashable
    unit_baseline: Decimal
    guard: CostBudgetGuard | None = None
    wasted_cost: Decimal = Decimal("0")
    last_truncation: BackendError | None = None
    truncated_output_tokens: int = 0

    def reserve(self, candidate: Assignment) -> bool:
        return self.guard is None or self.guard.try_reserve(
            self.unit_key,
            unit_baseline=self.unit_baseline,
            wasted_cost=self.wasted_cost,
            expanded_attempt_cost=candidate.assignment.estimated_cost_cold,
        )

    def grow(self, current: Assignment) -> Assignment | None:
        """Size a retry or failover above the last truncated cap."""
        model = current.model_spec
        planned = current.assignment
        limit = model.limits.max_output_tokens
        ceiling = limit if self.policy.max_tokens is None else min(self.policy.max_tokens, limit)
        target = math.ceil(self.truncated_output_tokens * self.policy.multiplier)
        next_output = min(target, ceiling)
        if (
            planned.estimated_output_tokens > self.truncated_output_tokens
            and planned.estimated_output_tokens >= next_output
        ):
            return current
        if next_output <= self.truncated_output_tokens:
            return None
        new_total = planned.estimated_input_tokens + next_output
        if model.limits.fit(
            total_reserved_tokens=new_total, output_tokens=next_output, check_output=True
        ):
            return None
        cold = estimate_cost(
            model.pricing,
            input_tokens=planned.estimated_input_tokens,
            output_tokens=next_output,
            cached_input_tokens=planned.estimated_cached_input_tokens,
            assume_cached=False,
        )
        warm = estimate_cost(
            model.pricing,
            input_tokens=planned.estimated_input_tokens,
            output_tokens=next_output,
            cached_input_tokens=planned.estimated_cached_input_tokens,
            assume_cached=True,
        )
        return Assignment(
            work_unit=replace(current.work_unit, requested_output_tokens=next_output),
            model_spec=model,
            assignment=replace(
                planned,
                estimated_output_tokens=next_output,
                estimated_cost_cold=cold,
                estimated_cost_warm=warm,
                total_reserved_tokens=new_total,
            ),
            original=None,
        )
