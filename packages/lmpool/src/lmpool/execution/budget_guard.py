from __future__ import annotations

import threading
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from lmpool.model import CostBound, PoolPolicy
from lmpool.planning.plan import ExecutionPlan, ModelAssignment

__all__ = ["CostBudgetGuard", "unit_baseline_cost"]

_ZERO = Decimal("0")


def unit_baseline_cost(
    candidates: Sequence[ModelAssignment], cost_bound: CostBound
) -> Decimal:
    """Planned cold-cost contribution of one unit under the policy's cost bound."""
    costs = [item.estimated_cost_cold for item in candidates]
    if not costs:
        return _ZERO
    return min(costs) if cost_bound == CostBound.OPTIMISTIC else max(costs)


@dataclass(slots=True)
class CostBudgetGuard:
    """Shared plan-wide budget for spend beyond each unit's planned baseline.

    One guard may be shared by concurrent units of a plan, or by every part of a
    durable run, so that bounded output expansion can never collectively push
    the run past ``PoolPolicy.max_estimated_cost``.
    """

    max_estimated_cost: Decimal | None
    baseline_plan_cost: Decimal
    committed_extra_cost: Decimal = _ZERO
    _unit_extra: dict[Hashable, Decimal] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def from_plan(cls, plan: ExecutionPlan, policy: PoolPolicy) -> CostBudgetGuard:
        return cls(
            max_estimated_cost=policy.max_estimated_cost,
            baseline_plan_cost=policy.enforced_cost(
                estimated_cost_min=plan.estimated_cost_min,
                estimated_cost_max=plan.estimated_cost_max,
            ),
        )

    def try_reserve(
        self,
        unit_key: Hashable,
        *,
        unit_baseline: Decimal,
        wasted_cost: Decimal,
        expanded_attempt_cost: Decimal,
    ) -> bool:
        """Atomically commit the unit's projected overspend, or refuse it."""
        required = max(_ZERO, wasted_cost + expanded_attempt_cost - unit_baseline)
        with self._lock:
            previous = self._unit_extra.get(unit_key, _ZERO)
            committed = self.committed_extra_cost - previous + required
            if (
                self.max_estimated_cost is not None
                and self.baseline_plan_cost + committed > self.max_estimated_cost
            ):
                return False
            self._unit_extra[unit_key] = required
            self.committed_extra_cost = committed
            return True
