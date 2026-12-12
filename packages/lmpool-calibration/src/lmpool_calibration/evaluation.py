
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence

from lmpool_adjudication import BallotEvidence, PresentationOrder

from ._evidence import (
    JoinedEvidence,
    OrderMap,
    classify_orders,
    join_evidence,
    match_protocols,
    stable_decision,
)
from .benchmark import Benchmark
from .cases import BenchmarkCase
from .evaluation_spec import EvaluationSpec
from .metrics import cohen_kappa, confusion_counts
from .report import (
    ComparisonReport,
    EvaluationReport,
    JudgeEvaluation,
    MetricValue,
    OrderMetric,
    SliceMetric,
)
from .schema import PairwiseLabel
from .uncertainty import grouped_interval


def evaluate_judgments(
    benchmark: Benchmark,
    evidence: Sequence[BallotEvidence],
    spec: EvaluationSpec | None = None,
) -> EvaluationReport:
    spec = spec or EvaluationSpec()
    join = join_evidence(benchmark, evidence, spec)
    by_judge: dict[str, list[tuple[BenchmarkCase, str, OrderMap]]] = defaultdict(list)
    for (case_id, judge_id, trial_id), orders in join.units.items():
        by_judge[judge_id].append((join.case_by_id[case_id], trial_id, orders))
    slice_totals: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for case in join.cases:
        for key in spec.slices:
            slice_totals[(key, case.slices.get(key, "<missing>"))]
    judges = tuple(
        _evaluate_judge(benchmark, judge_id, items, join, spec, slice_totals)
        for judge_id, items in sorted(by_judge.items())
    )
    slices = tuple(
        SliceMetric(key, value, MetricValue(correct, total))
        for (key, value), (correct, total) in sorted(slice_totals.items())
    )
    unresolved = tuple(
        sorted(case.id for case in join.cases if not benchmark.reference_for(case.id).resolved)
    )
    case_results = []
    bootstrap: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (case_id, judge_id, trial_id), orders in sorted(join.units.items()):
        case = join.case_by_id[case_id]
        kind, ab, ba = classify_orders(case, orders)
        if (case_id, judge_id, trial_id) in join.ineligible:
            kind = join.ineligible[(case.id, judge_id, trial_id)]
        decision = stable_decision(ab, ba) if kind == "eligible" else None
        reference = benchmark.reference_for(case_id)
        matched_reference = decision is not None and decision.value == reference.label
        case_results.append(
            {
                "case_id": case_id,
                "judge_id": judge_id,
                "trial_id": trial_id,
                "group_id": case.group_id,
                "reference": reference.document(),
                "decision": None if decision is None else decision.value,
                "ab": None if ab is None else ab.value,
                "ba": None if ba is None else ba.value,
                "status": kind,
                "correct": (
                    matched_reference
                    if (kind == "eligible" and decision is not None and reference.resolved)
                    else None
                ),
                "protocol_identities": [
                    {
                        "panel": None if ballot.panel is None else ballot.panel.document(),
                        "actual_models": list(ballot.actual_models),
                        "probability_contract": ballot.probability_contract,
                        "source_run_id": ballot.raw.get("source_run_id"),
                        "trial_id": ballot.raw.get("trial_id"),
                    }
                    for values in orders.values()
                    for ballot in values.values()
                ],
                "evidence_ids": sorted(
                    ballot.ballot_id for values in orders.values() for ballot in values.values()
                ),
            }
        )
        if kind == "eligible":
            bootstrap[judge_id].append((case.group_id, float(matched_reference)))
    human_pairs = []
    for case in join.cases:
        humans = [
            judgment
            for judgment in benchmark.judgments
            if judgment.case_id == case.id and judgment.usable
        ]
        for i, first in enumerate(humans):
            for second in humans[i + 1 :]:
                human_pairs.append((str(first.observation()), str(second.observation())))
    reason = _report_reason(join, judges)
    return EvaluationReport(
        benchmark_id=benchmark.id,
        benchmark_fingerprint=benchmark.fingerprint,
        split=None if spec.split is None else spec.split.value,
        cases_evaluated=len(join.cases),
        matched_evidence=join.matched,
        excluded_evidence=dict(join.excluded),
        judges=judges,
        slices=slices,
        unresolved_cases=unresolved,
        reason=reason,
        metadata={
            "spec": spec.document(),
            "case_results": case_results,
            "human_human": {
                "paired_annotations": len(human_pairs),
                "agreement": MetricValue(
                    sum(a == b for a, b in human_pairs), len(human_pairs)
                ).document(),
            },
            "grouped_intervals": {}
            if spec.resampling is None
            else {
                judge_id: grouped_interval(rows, spec.resampling)
                for judge_id, rows in bootstrap.items()
            },
        },
    )


def _report_reason(join: JoinedEvidence, judges: Sequence[JudgeEvaluation]) -> str:
    if not join.cases:
        return "benchmark has no pairwise cases in the selected scope"
    if join.matched == 0:
        return "no saved evidence matched a benchmark case"
    if not any(judge.references_available for judge in judges):
        return "no eligible evidence has a resolved reference"
    return ""


def _evaluate_judge(
    benchmark: Benchmark,
    judge_id: str,
    items: Sequence[tuple[BenchmarkCase, str, OrderMap]],
    join: JoinedEvidence,
    spec: EvaluationSpec,
    slice_totals: dict[tuple[str, str], list[int]],
) -> JudgeEvaluation:
    counts = Counter[str]()
    references_available = 0
    decided_with_reference = 0
    correct = 0
    tie_decisions = 0
    tie_references = 0
    pairs: list[tuple[str, str]] = []
    order_answered: dict[PresentationOrder, int] = {
        PresentationOrder.AB: 0,
        PresentationOrder.BA: 0,
    }
    order_with_reference = {PresentationOrder.AB: 0, PresentationOrder.BA: 0}
    order_correct = {PresentationOrder.AB: 0, PresentationOrder.BA: 0}
    for case, trial_id, orders in items:
        kind, ab_pref, ba_pref = classify_orders(case, orders)
        if (case.id, judge_id, trial_id) in join.ineligible:
            kind = join.ineligible[(case.id, judge_id, trial_id)]
        if kind == "duplicate":
            counts["duplicate"] += 1
            continue
        if kind in {"recused", "ineligible"}:
            counts[kind] += 1
            continue
        counts["eligible"] += 1
        reference = benchmark.reference_for(case.id)
        has_reference = reference.resolved
        if has_reference:
            references_available += 1
        for order_key, pref in (
            (PresentationOrder.AB, ab_pref),
            (PresentationOrder.BA, ba_pref),
        ):
            if pref is None:
                continue
            order_answered[order_key] += 1
            if has_reference:
                order_with_reference[order_key] += 1
                if pref.value == reference.label:
                    order_correct[order_key] += 1
        decision = stable_decision(ab_pref, ba_pref)
        if ab_pref is None or ba_pref is None:
            counts["incomplete"] += 1
            continue
        if decision is None:
            counts["unstable"] += 1
            continue
        counts["decided"] += 1
        if not has_reference:
            continue
        decided_with_reference += 1
        pairs.append((reference.label or "", decision.value))
        matched_reference = decision.value == reference.label
        if matched_reference:
            correct += 1
        if decision is PairwiseLabel.TIE:
            tie_decisions += 1
        if reference.label == "tie":
            tie_references += 1
        for key in spec.slices:
            if key in case.slices:
                totals = slice_totals[(key, case.slices[key])]
                totals[1] += 1
                if matched_reference:
                    totals[0] += 1
    kappa = cohen_kappa(pairs)
    kappa_reason = (
        ""
        if kappa is not None
        else ("no paired decisions" if not pairs else "degenerate marginals")
    )
    confusion = {
        f"{reference}>{predicted}": count
        for (reference, predicted), count in confusion_counts(pairs).items()
    }
    return JudgeEvaluation(
        judge_id=judge_id,
        identity=join.identities[judge_id],
        actual_models=tuple(sorted(join.actual_models[judge_id])),
        eligible_units=counts["eligible"],
        recused_units=counts["recused"],
        incomplete_units=counts["incomplete"],
        unstable_units=counts["unstable"],
        decided_units=counts["decided"],
        duplicate_units=counts["duplicate"],
        references_available=references_available,
        stable_agreement=MetricValue(
            correct,
            decided_with_reference,
            reason=""
            if decided_with_reference
            else "no stable decisions with a resolved reference",
        ),
        eligible_coverage=MetricValue(
            counts["decided"],
            counts["eligible"],
            reason=(
                "unknown expected coverage"
                if not join.coverage_known
                else ""
                if counts["eligible"]
                else "no eligible cases"
            ),
            known=join.coverage_known,
        ),
        stable_correct_fraction=MetricValue(
            correct,
            counts["eligible"],
            reason=(
                "unknown expected coverage"
                if not join.coverage_known
                else ""
                if counts["eligible"]
                else "no eligible cases"
            ),
            known=join.coverage_known,
        ),
        per_order=tuple(
            OrderMetric(
                order.value,
                order_answered[order],
                MetricValue(order_correct[order], order_with_reference[order]),
            )
            for order in (PresentationOrder.AB, PresentationOrder.BA)
        ),
        confusion=confusion,
        cohen_kappa=kappa,
        kappa_reason=kappa_reason,
        tie_decisions=tie_decisions,
        tie_references=tie_references,
        ineligible_units=counts["ineligible"],
    )


def compare_protocols(
    benchmark: Benchmark,
    left: Sequence[BallotEvidence],
    right: Sequence[BallotEvidence],
    spec: EvaluationSpec | None = None,
) -> ComparisonReport:
    spec = spec or EvaluationSpec()
    prepared = match_protocols(benchmark, left, right, spec)
    left_cases = set(prepared.left) & prepared.references.keys()
    right_cases = set(prepared.right) & prepared.references.keys()
    matched = prepared.matched
    left_correct = prepared.correct(prepared.left, matched)
    right_correct = prepared.correct(prepared.right, matched)
    return ComparisonReport(
        benchmark_id=benchmark.id,
        benchmark_fingerprint=benchmark.fingerprint,
        policy="unanimous_stable",
        matched_cases=matched,
        left=MetricValue(left_correct, len(matched)),
        right=MetricValue(right_correct, len(matched)),
        left_only_cases=tuple(sorted(left_cases - right_cases)),
        right_only_cases=tuple(sorted(right_cases - left_cases)),
        reason=""
        if matched
        else "no cases were decided by both protocols with a resolved reference",
    )


__all__ = ["EvaluationSpec", "compare_protocols", "evaluate_judgments"]
