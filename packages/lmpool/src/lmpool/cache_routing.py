"""Optional cost comparison for repeated online prompts."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType

from lmpool.planning.plan import ExecutionPlan, ModelAssignment
from lmpool.request import Message


@dataclass(frozen=True, slots=True)
class CacheComparison:
    """Estimated plan totals assuming available capacity and no retries."""

    baseline_cost: Decimal
    proposed_cost: Decimal
    preferred_models: Mapping[str, str]

    @property
    def estimated_savings(self) -> Decimal:
        return self.baseline_cost - self.proposed_cost


@dataclass(frozen=True, slots=True)
class CacheRouting:
    """Expected prefix hit rate after the first call, by pool model name."""

    hit_rates: Mapping[str, Decimal]

    def __post_init__(self) -> None:
        rates = dict(self.hit_rates)
        for name, rate in rates.items():
            if not isinstance(rate, Decimal) or not rate.is_finite() or not 0 <= rate <= 1:
                raise ValueError(f"hit rate for {name!r} must be a finite Decimal from 0 to 1")
        object.__setattr__(self, "hit_rates", MappingProxyType(rates))

    def _cost(self, assignment: ModelAssignment, seen: set[str]) -> Decimal:
        cold = assignment.estimated_cost_cold
        name = assignment.model_name
        if name not in seen:
            seen.add(name)
            return cold
        return cold + self.hit_rates.get(name, Decimal(0)) * (assignment.estimated_cost_warm - cold)

    def compare(
        self, plan: ExecutionPlan, *, completed_unit_ids: Collection[str] = ()
    ) -> CacheComparison:
        """Compare cheapest cold assignments with one deployment per shared prefix.

        Partition by eligible models so a cheaper group never relaxes a part's
        requirements. Leave single requests and reductions at their cold prices.
        Exclude checkpoints from both totals and assume a cold start on resume.
        """
        groups: dict[
            tuple[tuple[Message, ...], frozenset[str]], list[dict[str, ModelAssignment]]
        ] = defaultdict(list)
        baseline = proposed = Decimal(0)
        preferred: dict[str, str] = {}
        completed = set(completed_unit_ids)
        for unit in (*plan.work_units, *plan.reduce_units):
            if unit.id in completed:
                continue
            choices = {a.model_name: a for a in unit.candidate_assignments}
            if not choices:
                raise ValueError(f"missing candidates for {unit.id!r}")
            if unit.kind in ("part", "chunk") and unit.messages:
                groups[unit.messages, frozenset(choices)].append(choices)
            else:
                cost = min(a.estimated_cost_cold for a in choices.values())
                baseline += cost
                proposed += cost

        for rows in groups.values():
            seen: set[str] = set()
            default_cost = sum(
                (
                    self._cost(min(row.values(), key=lambda a: a.estimated_cost_cold), seen)
                    for row in rows
                ),
                start=Decimal(0),
            )
            baseline += default_cost
            best_cost = default_cost
            best_name = None
            for name in rows[0]:
                seen = set()
                cost = sum((self._cost(row[name], seen) for row in rows), start=Decimal(0))
                if cost < best_cost:
                    best_cost, best_name = cost, name
            proposed += best_cost
            if best_name is not None:
                for row in rows:
                    preferred[row[best_name].unit_id] = best_name
        return CacheComparison(baseline, proposed, MappingProxyType(preferred))
