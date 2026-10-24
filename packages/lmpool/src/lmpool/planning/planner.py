
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import TYPE_CHECKING

from lmpool.costing import estimate_cost
from lmpool.errors import (
    CostPolicyError,
    InvalidRequestError,
    ModelFitError,
    NoModelsConfiguredError,
    RequestTooLargeError,
)
from lmpool.logging import get_logger
from lmpool.model import PoolPolicy
from lmpool.planning.budget import DEFAULT_OUTPUT_TOKENS, output_token_reservation
from lmpool.planning.estimator import HeuristicTokenEstimator, TokenEstimator
from lmpool.planning.explanation import PartDecision, PlanPreview, build_plan_preview
from lmpool.planning.plan import (
    ExecutionPlan,
    ModelAssignment,
    ReduceUnit,
    RejectedModel,
    UnitKind,
    WorkUnit,
)
from lmpool.pool_options import PoolPlanningConfig
from lmpool.reduction import reduce_header
from lmpool.scoring import PolicyObjective, static_score
from lmpool.splitting import infer_split_kind, parse_split_spec, split_content
from lmpool.validation import require_finite_number

if TYPE_CHECKING:
    from lmpool.model import ModelSpec
    from lmpool.request import CompletionRequest, Message, Part


MIN_THROUGHPUT_SPLIT_TOKENS = 4096

THROUGHPUT_SPLIT_MIN_IMPROVEMENT_RATIO = Decimal("0.75")

_THROUGHPUT_PARALLELISM_DISCOUNT_THRESHOLD = 4
_THROUGHPUT_PARALLELISM_DISCOUNT_RATIO = 0.75


MIN_REDUCE_GROUP_SIZE = 2

logger = get_logger("planning")


@dataclass(frozen=True, slots=True)
class _PlanContext:
    request: CompletionRequest
    messages: tuple[Message, ...]
    shared_tokens: int
    candidate_models: Sequence[ModelSpec]
    preferred_model_names: tuple[str, ...] = ()

    @property
    def requested_output_tokens(self) -> int | None:
        return self.request.max_output_tokens


@dataclass(frozen=True, slots=True)
class _PartPlan:
    work_units: tuple[WorkUnit, ...]
    reduce_units: tuple[ReduceUnit, ...] = ()


@dataclass(frozen=True, slots=True)
class _ModelEvaluation:
    model_name: str
    assignment: ModelAssignment | None
    rejection_reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _ContentChunk:
    chunk_index: int
    content: str
    token_count: int


@dataclass(frozen=True, slots=True)
class Planner:
    models: Sequence[ModelSpec]
    policy: PoolPolicy | None = None
    estimator: TokenEstimator = field(default_factory=HeuristicTokenEstimator)
    planning: PoolPlanningConfig = field(default_factory=PoolPlanningConfig)

    def __post_init__(self) -> None:
        self.planning.require_supported()

    @property
    def _policy(self) -> PoolPolicy:
        return self.policy if self.policy is not None else PoolPolicy()

    def plan(self, request: CompletionRequest) -> ExecutionPlan:
        plan, _ = self._plan_with_decisions(request)
        return plan

    def explain(self, request: CompletionRequest) -> PlanPreview:
        plan, decisions = self._plan_with_decisions(request)
        return build_plan_preview(
            plan=plan,
            decisions=decisions,
            cost_bound=self._policy.cost_bound,
            parallel_waves=self._expected_parallel_waves,
            tokenization_basis=self._tokenization_basis(),
        )

    def _tokenization_basis(self) -> str:
        encoding = getattr(self.estimator, "encoding_name", None)
        if isinstance(encoding, str):
            return f"tiktoken/{encoding} (encoding-exact)"
        chars = getattr(self.estimator, "chars_per_token", None)
        if isinstance(chars, int):
            return f"heuristic/{chars} chars-per-token (approximate)"
        return f"plugin/{type(self.estimator).__name__}"

    def _plan_with_decisions(
        self,
        request: CompletionRequest,
    ) -> tuple[ExecutionPlan, tuple[PartDecision, ...]]:
        if not tuple(self.models):
            raise NoModelsConfiguredError("at least one model must be configured")

        messages = tuple(request.messages)
        preferred_model_names = tuple(request.preferences.preferred_model_names)
        self._validate_preferred_models(preferred_model_names)
        context = _PlanContext(
            request=request,
            messages=messages,
            shared_tokens=self.estimator.count_messages(messages),
            candidate_models=self.models,
            preferred_model_names=preferred_model_names,
        )

        parts = tuple(request.parts)
        if not parts:
            plan = self._plan_simple(context)
            self._log_plan(plan=plan, part_count=0)
            return plan, (
                PartDecision(part_id=None, strategy="whole_fit", reason_code="single_request"),
            )

        work_units: list[WorkUnit] = []
        reduce_units: list[ReduceUnit] = []
        decisions: list[PartDecision] = []
        for part in parts:
            part_plan, decision = self._plan_part(context, part)
            work_units.extend(part_plan.work_units)
            reduce_units.extend(part_plan.reduce_units)
            decisions.append(decision)

        cost_min, cost_max = self._total_cost_range(work_units, reduce_units)
        self._enforce_total_cost(cost_min, cost_max)
        plan = ExecutionPlan(
            work_units=tuple(work_units),
            reduce_units=tuple(reduce_units),
            assignments=self._collect_assignments(work_units, reduce_units),
            estimated_cost_min=cost_min,
            estimated_cost_max=cost_max,
        )
        self._log_plan(plan=plan, part_count=len(parts))
        return plan, tuple(decisions)

    def _plan_simple(self, context: _PlanContext) -> ExecutionPlan:
        unit = self._with_assignments(
            WorkUnit(
                id="single",
                kind="single",
                messages=context.messages,
                input_tokens=context.shared_tokens,
                content_tokens=0,
                requested_output_tokens=context.requested_output_tokens,
            ),
            context,
            cached_input_tokens=0,
        )
        cost_min, cost_max = self._assignment_cost_range(unit.candidate_assignments)
        self._enforce_total_cost(cost_min, cost_max)
        return ExecutionPlan(
            work_units=(unit,),
            assignments=unit.candidate_assignments,
            estimated_cost_min=cost_min,
            estimated_cost_max=cost_max,
        )

    def _plan_part(self, context: _PlanContext, part: Part) -> tuple[_PartPlan, PartDecision]:
        context = self._context_for_part(context, part)
        part_id = str(part.id)
        part_tokens = self.estimator.count_part(part)
        whole_plan = self._plan_whole_part(context, part, part_id, part_tokens)

        if whole_plan is None:
            split_plan = self._plan_required_split_part(context, part, part_id)
            self._log_part(
                "lmpool.part.split_required",
                part_id=part_id,
                part_tokens=part_tokens,
                chunk_count=len(split_plan.work_units),
            )
            return split_plan, PartDecision(part_id, "split_required", "split_required")

        skip_reason = self._throughput_split_skip_reason(context, part, part_tokens)
        metrics: dict[str, object] = {}
        if skip_reason is None:
            split_plan, split_skip_reason = self._try_plan_optional_split_part(
                context, part, part_id
            )
            if split_plan is None:
                skip_reason = split_skip_reason or "model_fit_error"
            else:
                use_split, skip_reason, metrics = self._should_use_throughput_split(
                    whole_plan, split_plan
                )
                if use_split:
                    self._log_part(
                        "lmpool.part.throughput_split_selected",
                        part_id=part_id,
                        part_tokens=part_tokens,
                        chunk_count=len(split_plan.work_units),
                        **metrics,
                    )
                    return split_plan, PartDecision(part_id, "throughput_split", "throughput_split")

        self._log_part(
            "lmpool.part.throughput_split_skipped",
            part_id=part_id,
            part_tokens=part_tokens,
            reason=skip_reason,
            **metrics,
        )
        return whole_plan, PartDecision(part_id, "whole_fit", skip_reason)

    def _plan_whole_part(
        self,
        context: _PlanContext,
        part: Part,
        part_id: str,
        part_tokens: int,
    ) -> _PartPlan | None:
        whole_unit = WorkUnit(
            id=f"part:{part_id}",
            kind="part",
            messages=context.messages,
            content=part.content,
            part_id=part_id,
            input_tokens=context.shared_tokens + part_tokens,
            content_tokens=part_tokens,
            requested_output_tokens=context.requested_output_tokens,
            metadata=dict(part.metadata),
        )
        assignments, rejected = self._evaluate_unit(
            context,
            unit_id=whole_unit.id,
            unit_kind=whole_unit.kind,
            input_tokens=whole_unit.input_tokens,
            cached_input_tokens=context.shared_tokens,
        )
        if not assignments:
            return None
        return _PartPlan(
            work_units=(
                replace(whole_unit, candidate_assignments=assignments, rejected_models=rejected),
            ),
        )

    def _plan_required_split_part(
        self,
        context: _PlanContext,
        part: Part,
        part_id: str,
    ) -> _PartPlan:
        if not bool(part.splittable):
            raise RequestTooLargeError(
                f"non-splittable part cannot fit any eligible model: part_id={part_id!r}"
            )
        if not self._policy.allow_splitting:
            raise RequestTooLargeError(
                f"part requires splitting but policy disallows splitting: part_id={part_id!r}"
            )
        return self._plan_split_part(context, part, part_id)

    def _try_plan_optional_split_part(
        self,
        context: _PlanContext,
        part: Part,
        part_id: str,
    ) -> tuple[_PartPlan | None, str | None]:
        try:
            plan = self._plan_split_part(context, part, part_id)
        except ModelFitError as exc:
            return None, type(exc).__name__
        if len(plan.work_units) <= 1:
            return None, "single_chunk"
        return plan, None

    def _plan_split_part(self, context: _PlanContext, part: Part, part_id: str) -> _PartPlan:
        preferred_content_tokens, hard_content_tokens = self._chunk_token_budgets(context)
        spec = parse_split_spec(part.metadata.get("split"), inferred_kind=infer_split_kind(part.id))
        contents = split_content(
            part_id=part.id,
            content=part.content,
            spec=spec,
            token_limit=min(preferred_content_tokens, hard_content_tokens),
            estimator=self.estimator,
        )
        chunks = tuple(
            _ContentChunk(
                chunk_index=index,
                content=content,
                token_count=self.estimator.count_text(content),
            )
            for index, content in enumerate(contents)
        )

        work_units: list[WorkUnit] = []
        for chunk in chunks:
            unit = WorkUnit(
                id=f"part:{part_id}:chunk:{chunk.chunk_index}",
                kind="chunk",
                messages=context.messages,
                content=chunk.content,
                part_id=part_id,
                chunk_index=chunk.chunk_index,
                input_tokens=context.shared_tokens + chunk.token_count,
                content_tokens=chunk.token_count,
                requested_output_tokens=context.requested_output_tokens,
                metadata=dict(part.metadata),
            )
            work_units.append(
                self._with_assignments(unit, context, cached_input_tokens=context.shared_tokens)
            )

        chunk_output_tokens = max(
            (self._minimum_output_tokens(unit.candidate_assignments) for unit in work_units),
            default=self._requested_output_for_any_model(context),
        )
        return _PartPlan(
            work_units=tuple(work_units),
            reduce_units=self._plan_reduce_tree(
                context,
                part_id=part_id,
                input_unit_ids=tuple(unit.id for unit in work_units),
                per_input_output_tokens=chunk_output_tokens,
            ),
        )

    def _plan_reduce_tree(
        self,
        context: _PlanContext,
        *,
        part_id: str,
        input_unit_ids: tuple[str, ...],
        per_input_output_tokens: int,
    ) -> tuple[ReduceUnit, ...]:
        units: list[ReduceUnit] = []
        current_ids = input_unit_ids
        for level in range(1, self.planning.max_reduce_levels + 1):
            group_size = self._reduce_group_size(
                context,
                part_id=part_id,
                per_input_output_tokens=per_input_output_tokens,
                input_count=len(current_ids),
            )
            is_final_level = group_size >= len(current_ids)
            if not is_final_level and level == self.planning.max_reduce_levels:
                break

            groups = (
                [current_ids]
                if is_final_level
                else [
                    current_ids[start : start + group_size]
                    for start in range(0, len(current_ids), group_size)
                ]
            )
            level_units = tuple(
                self._build_reduce_unit(
                    context,
                    part_id=part_id,
                    unit_id=(
                        f"part:{part_id}:reduce"
                        if is_final_level
                        else f"part:{part_id}:reduce:{level}:{index}"
                    ),
                    input_unit_ids=group,
                    per_input_output_tokens=per_input_output_tokens,
                    level=level,
                    is_final=is_final_level,
                )
                for index, group in enumerate(groups)
            )
            units.extend(level_units)
            if is_final_level:
                return tuple(units)
            current_ids = tuple(unit.id for unit in level_units)

        raise RequestTooLargeError(
            f"reduce step for split part cannot fit any eligible model even after "
            f"{self.planning.max_reduce_levels} levels of reduction: part_id={part_id!r}"
        )

    def _reduce_group_size(
        self,
        context: _PlanContext,
        *,
        per_input_output_tokens: int,
        input_count: int,
        part_id: str,
    ) -> int:
        _, budget = self._available_input_budgets(context)
        if budget <= 0 or per_input_output_tokens <= 0:
            raise RequestTooLargeError("shared request context leaves no room for a reduce step")
        group_size = min(input_count, budget // per_input_output_tokens)
        while group_size >= MIN_REDUCE_GROUP_SIZE:
            overhead = self._reduce_overhead(context, part_id=part_id, input_count=group_size)
            smaller = min(group_size, (budget - overhead) // per_input_output_tokens)
            if smaller == group_size:
                break
            group_size = smaller
        if group_size < MIN_REDUCE_GROUP_SIZE:
            raise RequestTooLargeError(
                "reduce step cannot combine even two chunk results on any eligible model: "
                f"reduce_input_capacity={budget}, tokens_per_result={per_input_output_tokens}"
            )
        return min(group_size, input_count)

    def _reduce_instructions(self, context: _PlanContext, part_id: str) -> str | None:
        part = next((part for part in context.request.parts if part.id == part_id), None)
        options = (None if part is None else part.reduction) or context.request.reduction
        return None if options is None else options.instructions

    def _reduce_overhead(self, context: _PlanContext, *, part_id: str, input_count: int) -> int:
        header = reduce_header(part_id, self._reduce_instructions(context, part_id))
        labels = "\n\n".join(f"Chunk {index}:\n" for index in range(input_count))
        return self.estimator.count_text(header + "\n\n" + labels)

    def _build_reduce_unit(
        self,
        context: _PlanContext,
        *,
        part_id: str,
        unit_id: str,
        input_unit_ids: tuple[str, ...],
        per_input_output_tokens: int,
        level: int,
        is_final: bool,
    ) -> ReduceUnit:
        input_tokens = (
            context.shared_tokens
            + per_input_output_tokens * len(input_unit_ids)
            + self._reduce_overhead(context, part_id=part_id, input_count=len(input_unit_ids))
        )
        assignments, rejected = self._evaluate_unit(
            context,
            unit_id=unit_id,
            unit_kind="reduce",
            input_tokens=input_tokens,
            cached_input_tokens=context.shared_tokens,
        )
        if not assignments:
            raise RequestTooLargeError(
                f"reduce step for split part cannot fit any eligible model: part_id={part_id!r}"
            )
        return ReduceUnit(
            id=unit_id,
            kind="reduce",
            part_id=part_id,
            chunk_unit_ids=input_unit_ids,
            messages=context.messages,
            input_tokens=input_tokens,
            requested_output_tokens=context.requested_output_tokens,
            level=level,
            is_final=is_final,
            candidate_assignments=assignments,
            rejected_models=rejected,
            instructions=self._reduce_instructions(context, part_id),
        )

    def _throughput_split_skip_reason(
        self,
        context: _PlanContext,
        part: Part,
        part_tokens: int,
    ) -> str | None:
        if not self._policy.allow_splitting:
            return "splitting_disabled"
        if self._policy.split_strategy != "throughput":
            return "split_strategy_fit_only"
        if not bool(part.splittable):
            return "part_not_splittable"
        if context.request.response_format is not None:
            return "structured_response_format"
        if part_tokens < MIN_THROUGHPUT_SPLIT_TOKENS:
            return "below_min_tokens"
        if self._policy.max_parallel_subrequests <= 1:
            return "parallelism_disabled"
        if self._policy.objective == "cheapest":
            return "objective_cheapest"
        return None

    def _should_use_throughput_split(
        self,
        whole_plan: _PartPlan,
        split_plan: _PartPlan,
    ) -> tuple[bool, str, dict[str, object]]:
        whole_cost = self._part_plan_cost(whole_plan)
        split_cost = self._part_plan_cost(split_plan)
        costs: dict[str, object] = {
            "estimated_whole_cost": str(whole_cost),
            "estimated_split_cost": str(split_cost),
        }
        max_estimated_cost = self._policy.max_estimated_cost
        if max_estimated_cost is not None and split_cost > whole_cost:
            return (
                False,
                "split_cost_above_whole_with_budget",
                {**costs, "max_estimated_cost": str(max_estimated_cost)},
            )
        if self._policy.objective == "balanced" and split_cost > whole_cost:
            return False, "split_cost_above_whole", costs

        if not split_plan.reduce_units:
            return False, "missing_reduce_unit", costs

        whole_score = self._minimum_reserved_tokens(whole_plan.work_units[0].candidate_assignments)
        largest_chunk_tokens = max(
            self._minimum_reserved_tokens(unit.candidate_assignments)
            for unit in split_plan.work_units
        )
        reduce_tokens = sum(
            self._minimum_reserved_tokens(unit.candidate_assignments)
            for unit in split_plan.reduce_units
        )
        effective_parallelism = self._effective_parallelism(split_plan.work_units)
        split_waves = math.ceil(len(split_plan.work_units) / max(1, effective_parallelism))
        split_score = split_waves * largest_chunk_tokens + reduce_tokens
        metrics: dict[str, object] = {
            **costs,
            "estimated_whole_score": whole_score,
            "estimated_split_score": split_score,
            "effective_parallelism": effective_parallelism,
            "split_waves": split_waves,
        }
        if Decimal(split_score) > Decimal(whole_score) * THROUGHPUT_SPLIT_MIN_IMPROVEMENT_RATIO:
            return False, "heuristic_not_clear_win", metrics
        return True, "selected", metrics

    def _effective_parallelism(self, work_units: Sequence[WorkUnit]) -> int:
        eligible_model_names = {
            assignment.model_name
            for unit in work_units
            for assignment in unit.candidate_assignments
        }
        available_parallelism = sum(
            int(model.limits.max_parallel_requests)
            for model in self.models
            if str(model.name) in eligible_model_names
        )
        raw_parallelism = min(
            self._policy.max_parallel_subrequests,
            len(work_units),
            max(1, available_parallelism),
        )
        if raw_parallelism >= _THROUGHPUT_PARALLELISM_DISCOUNT_THRESHOLD:
            return max(1, math.floor(raw_parallelism * _THROUGHPUT_PARALLELISM_DISCOUNT_RATIO))
        return max(1, raw_parallelism)

    def _expected_parallel_waves(self, work_units: Sequence[WorkUnit]) -> int:
        if len(work_units) <= 1:
            return 1
        return math.ceil(len(work_units) / max(1, self._effective_parallelism(work_units)))

    def _with_assignments(
        self,
        unit: WorkUnit,
        context: _PlanContext,
        *,
        cached_input_tokens: int,
    ) -> WorkUnit:
        assignments, rejected = self._evaluate_unit(
            context,
            unit_id=unit.id,
            unit_kind=unit.kind,
            input_tokens=unit.input_tokens,
            cached_input_tokens=cached_input_tokens,
        )
        if not assignments:
            raise RequestTooLargeError(
                f"work unit cannot fit any eligible model: unit_id={unit.id!r}"
            )
        return replace(unit, candidate_assignments=assignments, rejected_models=rejected)

    def _evaluate_unit(
        self,
        context: _PlanContext,
        *,
        unit_id: str,
        unit_kind: UnitKind,
        input_tokens: int,
        cached_input_tokens: int,
    ) -> tuple[tuple[ModelAssignment, ...], tuple[RejectedModel, ...]]:
        evaluations = self._evaluate_models_for_unit(
            context,
            unit_id=unit_id,
            unit_kind=unit_kind,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
        )
        assignments = self._rank_candidates(
            tuple(
                evaluation.assignment
                for evaluation in evaluations
                if evaluation.assignment is not None
            ),
            unit_id=unit_id,
            preferred_model_names=context.preferred_model_names,
        )
        rejected = tuple(
            RejectedModel(model_name=evaluation.model_name, reasons=evaluation.rejection_reasons)
            for evaluation in evaluations
            if evaluation.assignment is None
        )
        return assignments, rejected

    def _evaluate_models_for_unit(
        self,
        context: _PlanContext,
        *,
        unit_id: str,
        unit_kind: UnitKind,
        input_tokens: int,
        cached_input_tokens: int,
    ) -> tuple[_ModelEvaluation, ...]:
        requested_output_tokens = context.requested_output_tokens
        evaluations: list[_ModelEvaluation] = []
        for model in context.candidate_models:
            output_tokens = self._output_tokens_for_model(model, requested_output_tokens)
            total_reserved_tokens = input_tokens + output_tokens
            reasons = model.limits.fit(
                total_reserved_tokens=total_reserved_tokens,
                output_tokens=output_tokens,
                check_output=requested_output_tokens is not None,
            )
            if reasons:
                evaluations.append(
                    _ModelEvaluation(
                        model_name=str(model.name),
                        assignment=None,
                        rejection_reasons=reasons,
                    )
                )
                continue

            evaluations.append(
                _ModelEvaluation(
                    model_name=str(model.name),
                    assignment=ModelAssignment(
                        unit_id=unit_id,
                        unit_kind=unit_kind,
                        model_name=str(model.name),
                        estimated_input_tokens=input_tokens,
                        estimated_output_tokens=output_tokens,
                        estimated_cached_input_tokens=cached_input_tokens,
                        estimated_cost_cold=self._estimate_cost(
                            model,
                            input_tokens,
                            output_tokens,
                            cached_input_tokens,
                            assume_cached=False,
                        ),
                        estimated_cost_warm=self._estimate_cost(
                            model,
                            input_tokens,
                            output_tokens,
                            cached_input_tokens,
                            assume_cached=True,
                        ),
                        total_reserved_tokens=total_reserved_tokens,
                    ),
                )
            )
        return tuple(evaluations)

    def _rank_candidates(
        self,
        assignments: tuple[ModelAssignment, ...],
        *,
        unit_id: str,
        preferred_model_names: tuple[str, ...] = (),
    ) -> tuple[ModelAssignment, ...]:
        objective = self._policy.objective
        quality_by_name = {str(model.name): float(model.quality) for model in self.models}
        preferred = set(preferred_model_names)
        ranked = tuple(
            sorted(
                assignments,
                key=lambda assignment: (
                    static_score(
                        objective=objective,
                        estimated_cost=assignment.estimated_cost_cold,
                        model_quality=quality_by_name.get(assignment.model_name, 1.0),
                    )
                    + (1_000_000 if assignment.model_name in preferred else 0)
                ),
                reverse=True,
            )
        )
        if objective is PolicyObjective.ROUND_ROBIN and not preferred and len(ranked) > 1:
            digest = hashlib.sha256(unit_id.encode("utf-8")).digest()
            offset = int.from_bytes(digest[:8], "big") % len(ranked)
            ranked = ranked[offset:] + ranked[:offset]
        return ranked

    def _validate_preferred_models(self, preferred_model_names: tuple[str, ...]) -> None:
        if not preferred_model_names:
            return
        known_names = {m.name for m in self.models}
        unknown = tuple(name for name in preferred_model_names if name not in known_names)
        if unknown:
            raise InvalidRequestError(
                f"preferred_model_names reference models not in the pool: {', '.join(unknown)}"
            )

    def _context_for_part(self, context: _PlanContext, part: Part) -> _PlanContext:
        requirements = part.metadata.get("requirements", {})
        preferences = part.metadata.get("preferences", {})
        if not isinstance(requirements, Mapping) or not isinstance(preferences, Mapping):
            raise InvalidRequestError("part requirements and preferences must be mappings")
        minimum_quality = requirements.get("minimum_quality")
        if minimum_quality is not None:
            require_finite_number(
                minimum_quality,
                "part requirements.minimum_quality",
                error_cls=InvalidRequestError,
            )
        allowed = requirements.get("allowed_model_names")
        if allowed is not None:
            if (
                not isinstance(allowed, Sequence)
                or isinstance(allowed, (str, bytes))
                or not allowed
                or any(not isinstance(name, str) or not name for name in allowed)
            ):
                raise InvalidRequestError(
                    "part requirements.allowed_model_names must be a non-empty string sequence"
                )
            unknown = set(allowed) - {model.name for model in self.models}
            if unknown:
                raise InvalidRequestError(
                    "part requirements.allowed_model_names contains unknown models: "
                    f"{sorted(unknown)}"
                )
        candidates = tuple(
            model
            for model in context.candidate_models
            if (minimum_quality is None or model.quality >= float(minimum_quality))
            and (allowed is None or model.name in allowed)
        )
        if not candidates:
            raise ModelFitError(f"part {part.id!r} has no model satisfying its requirements")
        preferred_value = preferences.get("preferred_model_names", ())
        if not isinstance(preferred_value, Sequence) or isinstance(preferred_value, (str, bytes)):
            raise InvalidRequestError("part preferences.preferred_model_names must be a sequence")
        preferred = tuple(str(item) for item in preferred_value) or context.preferred_model_names
        self._validate_preferred_models(preferred)
        return replace(
            context,
            candidate_models=candidates,
            preferred_model_names=preferred,
        )

    def _available_input_budgets(self, context: _PlanContext) -> tuple[int, int]:
        preferred = hard = 0
        max_subrequests = max(1, self._policy.max_parallel_subrequests)
        for model in context.candidate_models:
            output_tokens = self._output_tokens_for_model(model, context.requested_output_tokens)
            preferred_input, hard_input = model.limits.context_input_limits(
                output_tokens=output_tokens,
                max_subrequests=max_subrequests,
            )
            preferred = max(preferred, preferred_input - context.shared_tokens)
            hard = max(hard, hard_input - context.shared_tokens)
        return preferred, hard

    def _chunk_token_budgets(self, context: _PlanContext) -> tuple[int, int]:
        preferred, hard = self._available_input_budgets(context)
        if hard <= 0:
            raise RequestTooLargeError("shared request context leaves no room for chunks")
        if preferred <= 0:
            preferred = hard
        return min(preferred, hard), hard

    def _output_tokens_for_model(
        self,
        model: ModelSpec,
        requested_output_tokens: int | None,
    ) -> int:
        return output_token_reservation(model, requested_output_tokens)

    def _requested_output_for_any_model(self, context: _PlanContext) -> int:
        return min(
            self._output_tokens_for_model(model, context.requested_output_tokens)
            for model in context.candidate_models
        )

    @staticmethod
    def _estimate_cost(
        model: ModelSpec,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int,
        *,
        assume_cached: bool,
    ) -> Decimal:
        return estimate_cost(
            model.pricing,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            assume_cached=assume_cached,
        )

    def _part_plan_cost(self, plan: _PartPlan) -> Decimal:
        cost_min, cost_max = self._total_cost_range(plan.work_units, plan.reduce_units)
        return self._policy.enforced_cost(
            estimated_cost_min=cost_min,
            estimated_cost_max=cost_max,
        )

    def _total_cost_range(
        self,
        work_units: Iterable[WorkUnit],
        reduce_units: Iterable[ReduceUnit],
    ) -> tuple[Decimal, Decimal]:
        total_min = Decimal("0")
        total_max = Decimal("0")
        for unit in (*tuple(work_units), *tuple(reduce_units)):
            unit_min, unit_max = self._assignment_cost_range(unit.candidate_assignments)
            total_min += unit_min
            total_max += unit_max
        return total_min, total_max

    @staticmethod
    def _assignment_cost_range(assignments: Sequence[ModelAssignment]) -> tuple[Decimal, Decimal]:
        if not assignments:
            raise CostPolicyError("no model assignments are available to estimate cost")
        costs = [assignment.estimated_cost_cold for assignment in assignments]
        return min(costs), max(costs)

    @staticmethod
    def _minimum_reserved_tokens(assignments: Sequence[ModelAssignment]) -> int:
        if not assignments:
            raise CostPolicyError("no model assignments are available to estimate throughput")
        return min(assignment.total_reserved_tokens for assignment in assignments)

    @staticmethod
    def _minimum_output_tokens(assignments: Sequence[ModelAssignment]) -> int:
        if not assignments:
            return DEFAULT_OUTPUT_TOKENS
        return min(assignment.estimated_output_tokens for assignment in assignments)

    @staticmethod
    def _collect_assignments(
        work_units: Iterable[WorkUnit],
        reduce_units: Iterable[ReduceUnit],
    ) -> tuple[ModelAssignment, ...]:
        assignments: list[ModelAssignment] = []
        for unit in work_units:
            assignments.extend(unit.candidate_assignments)
        for unit in reduce_units:
            assignments.extend(unit.candidate_assignments)
        return tuple(assignments)

    def _enforce_total_cost(self, estimated_cost_min: Decimal, estimated_cost_max: Decimal) -> None:
        policy = self._policy
        enforced = policy.enforced_cost(
            estimated_cost_min=estimated_cost_min,
            estimated_cost_max=estimated_cost_max,
        )
        if policy.violates_cost(enforced):
            raise CostPolicyError(
                "estimated request cost exceeds policy: "
                f"estimated_cost={enforced} ({policy.cost_bound} bound over "
                f"[{estimated_cost_min}, {estimated_cost_max}]), "
                f"max_estimated_cost={policy.max_estimated_cost}"
            )

    @staticmethod
    def _log_plan(*, plan: ExecutionPlan, part_count: int) -> None:
        logger.info(
            "lmpool.plan.created",
            extra={
                "part_count": part_count,
                "work_units": len(plan.work_units),
                "reduce_units": len(plan.reduce_units),
                "estimated_cost_min": str(plan.estimated_cost_min),
                "estimated_cost_max": str(plan.estimated_cost_max),
            },
        )

    @staticmethod
    def _log_part(event: str, **extra: object) -> None:
        level = logger.info if event.endswith(("_required", "_selected")) else logger.debug
        level(event, extra=extra)


__all__ = ["Planner"]
