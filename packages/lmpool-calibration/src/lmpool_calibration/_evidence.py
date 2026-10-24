
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from lmpool.validation import required_string
from lmpool_adjudication import BallotEvidence, ModelIdentity, PresentationOrder, Verdict

from .benchmark import Benchmark
from .cases import BenchmarkCase
from .errors import CalibrationError
from .evaluation_spec import EvaluationSpec
from .manifest import EvidenceManifest
from .matching import canonical_preference
from .matching import verify_candidate_content as _verify
from .resolution import ResolvedReference
from .schema import PairwiseLabel, ReferenceKind
from .splits import assert_no_guidance_leakage

OrderMap = dict[PresentationOrder, dict[str, BallotEvidence]]


@dataclass
class JoinedEvidence:
    cases: tuple[BenchmarkCase, ...]
    case_by_id: dict[str, BenchmarkCase]
    units: dict[tuple[str, str, str], OrderMap]
    excluded: Counter[str]
    matched: int
    identities: dict[str, ModelIdentity]
    actual_models: dict[str, set[str]]
    coverage_known: bool
    ineligible: dict[tuple[str, str, str], str]


def _candidate_key(receipts: Sequence[tuple[str, str]]) -> frozenset[tuple[str, str]]:
    return frozenset(receipts)


_CaseExclusion = Literal[
    "no_content_receipt", "no_matching_case", "content_mismatch", "ambiguous_case"
]
_CaseIndex = dict[frozenset[tuple[str, str]], list[BenchmarkCase]]
_UnitKey = tuple[str, str, str]


def _unique_evidence(evidence: Sequence[BallotEvidence]) -> Iterator[BallotEvidence]:
    seen: dict[tuple[Any, ...], BallotEvidence] = {}
    for ballot in evidence:
        accepted_id = (
            ballot.raw.get("source_run_id"),
            ballot.raw.get("trial_id"),
            ballot.raw.get("output_revision"),
            ballot.raw.get("output_hash"),
            ballot.ballot_id,
        )
        prior_ballot = seen.get(accepted_id)
        if prior_ballot is not None:
            prior_raw = {
                key: value for key, value in prior_ballot.raw.items() if key != "generation"
            }
            current_raw = {key: value for key, value in ballot.raw.items() if key != "generation"}
            if replace(prior_ballot, raw=prior_raw) != replace(ballot, raw=current_raw):
                raise CalibrationError("conflicting duplicate ballot evidence")
            continue
        seen[accepted_id] = ballot
        yield ballot


def _matches_case_context(case: BenchmarkCase, ballot: BallotEvidence) -> bool:
    return (
        ballot.task_receipt == case.input_hash
        and (ballot.raw.get("case_id") is None or ballot.raw["case_id"] == case.id)
        and ballot.raw.get("dimension", "overall") == case.schema.dimension
        and (
            case.schema.rubric_fingerprint is None
            or ballot.raw.get("rubric_receipt") == case.schema.rubric_fingerprint
        )
    )


def _match_case(ballot: BallotEvidence, index: _CaseIndex) -> BenchmarkCase | _CaseExclusion:
    receipt_a = ballot.candidate_receipts.get(ballot.candidate_a)
    receipt_b = ballot.candidate_receipts.get(ballot.candidate_b)
    if receipt_a is None or receipt_b is None:
        return "no_content_receipt"
    found = index.get(
        _candidate_key([(ballot.candidate_a, receipt_a), (ballot.candidate_b, receipt_b)])
    )
    if not found:
        return "no_matching_case"
    found = [case for case in found if _matches_case_context(case, ballot)]
    if not found:
        return "content_mismatch"
    if len(found) > 1:
        return "ambiguous_case"
    case = found[0]
    try:
        _verify(case, ballot)
    except CalibrationError:
        return "content_mismatch"
    return case


def _record_observation(
    join: JoinedEvidence,
    signatures: dict[_UnitKey, tuple[Any, ...]],
    case: BenchmarkCase,
    ballot: BallotEvidence,
) -> None:
    prior = join.identities.setdefault(ballot.judge_id, ballot.judge_identity)
    if prior != ballot.judge_identity:
        join.excluded["judge_identity_conflict"] += 1
        return
    trial_id = required_string(
        ballot.raw.get("trial_id", "default"), "trial_id", error_cls=CalibrationError
    )
    key = (case.id, ballot.judge_id, trial_id)
    signature = (
        ballot.panel,
        tuple(sorted(ballot.actual_models)),
        ballot.probability_contract,
        ballot.judge_pool_model,
        ballot.raw.get("source_run_id"),
        ballot.raw.get("generation"),
        ballot.raw.get("trial_id"),
    )
    if signatures.setdefault(key, signature) != signature:
        join.excluded["protocol_identity_conflict"] += 1
        return
    if join.units[key][ballot.order]:
        raise CalibrationError(
            "duplicate logical observation; independent trials require separate evaluations"
        )
    join.units[key][ballot.order][ballot.ballot_id] = ballot
    join.actual_models[ballot.judge_id].update(ballot.actual_models)


def _include_manifest(
    benchmark: Benchmark, manifest: EvidenceManifest, join: JoinedEvidence
) -> None:
    manifest.validate(benchmark, tuple(join.case_by_id))
    slots = {
        (slot.case_id, slot.judge_id, slot.order, slot.trial_id): slot for slot in manifest.slots
    }
    for (case_id, judge_id, trial_id), orders in join.units.items():
        for order, ballots in orders.items():
            slot = slots.get((case_id, judge_id, order, trial_id))
            if slot is None or any(
                ballot.judge_identity != slot.identity or ballot.recused == slot.eligible
                for ballot in ballots.values()
            ):
                raise CalibrationError("observed ballot conflicts with expected manifest")
    for slot in manifest.slots:
        if slot.case_id not in join.case_by_id:
            continue
        key = (slot.case_id, slot.judge_id, slot.trial_id)
        join.units.setdefault(key, defaultdict(dict))
        prior_identity = join.identities.setdefault(slot.judge_id, slot.identity)
        if prior_identity != slot.identity:
            raise CalibrationError("manifest judge identity conflict")
        if not slot.eligible:
            join.ineligible[key] = slot.status


def join_evidence(
    benchmark: Benchmark, evidence: Sequence[BallotEvidence], spec: EvaluationSpec
) -> JoinedEvidence:
    cases = tuple(
        case
        for case in benchmark.cases
        if spec.split is None or benchmark.splits.split_of(case.group_id) is spec.split
    )
    pairwise = tuple(case for case in cases if case.schema.kind is ReferenceKind.PAIRWISE)
    index: _CaseIndex = {}
    for case in pairwise:
        key = _candidate_key([(r.id, r.content_hash) for r in case.candidates])
        index.setdefault(key, []).append(case)
    join = JoinedEvidence(
        cases=pairwise,
        case_by_id={case.id: case for case in pairwise},
        units=defaultdict(lambda: defaultdict(dict)),
        excluded=Counter(),
        matched=0,
        identities={},
        actual_models=defaultdict(set),
        coverage_known=spec.manifest is not None,
        ineligible={},
    )
    signatures: dict[_UnitKey, tuple[Any, ...]] = {}
    for ballot in _unique_evidence(evidence):
        guidance = ballot.raw.get("guidance_receipts", ())
        if isinstance(guidance, (str, bytes)) or not isinstance(guidance, Sequence):
            raise CalibrationError("guidance_receipts must be a sequence")
        assert_no_guidance_leakage(cases, guidance)
        matched = _match_case(ballot, index)
        if isinstance(matched, str):
            join.excluded[matched] += 1
        else:
            _record_observation(join, signatures, matched, ballot)
    if spec.manifest is not None:
        _include_manifest(benchmark, spec.manifest, join)
    join.matched = sum(len(order) for unit in join.units.values() for order in unit.values())
    return join


def _order_preference(case: BenchmarkCase, ballot: BallotEvidence | None) -> PairwiseLabel | None:
    if ballot is None or ballot.recused or ballot.verdict is Verdict.ABSTAIN:
        return None
    return canonical_preference(case, ballot)


def classify_orders(
    case: BenchmarkCase, orders: OrderMap
) -> tuple[str, PairwiseLabel | None, PairwiseLabel | None]:
    ab_map = orders.get(PresentationOrder.AB, {})
    ba_map = orders.get(PresentationOrder.BA, {})
    if len(ab_map) > 1 or len(ba_map) > 1:
        return ("duplicate", None, None)
    ab = next(iter(ab_map.values()), None)
    ba = next(iter(ba_map.values()), None)
    if (ab is not None and ab.recused) or (ba is not None and ba.recused):
        return ("recused", None, None)
    return ("eligible", _order_preference(case, ab), _order_preference(case, ba))


def stable_decision(
    ab_pref: PairwiseLabel | None, ba_pref: PairwiseLabel | None
) -> PairwiseLabel | None:
    if ab_pref is None or ba_pref is None or ab_pref is not ba_pref:
        return None
    return ab_pref


def protocol_decisions(
    benchmark: Benchmark, evidence: Sequence[BallotEvidence], spec: EvaluationSpec
) -> dict[str, PairwiseLabel]:
    join = join_evidence(benchmark, evidence, spec)
    per_case: dict[str, set[PairwiseLabel]] = defaultdict(set)
    for (case_id, _judge_id, _trial_id), orders in join.units.items():
        kind, ab_pref, ba_pref = classify_orders(join.case_by_id[case_id], orders)
        if kind != "eligible":
            continue
        decision = stable_decision(ab_pref, ba_pref)
        if decision is not None:
            per_case[case_id].add(decision)
    return {case_id: next(iter(labels)) for case_id, labels in per_case.items() if len(labels) == 1}


@dataclass(frozen=True, slots=True)
class MatchedProtocols:
    left: Mapping[str, PairwiseLabel]
    right: Mapping[str, PairwiseLabel]
    references: Mapping[str, ResolvedReference]
    cases: Mapping[str, BenchmarkCase]
    matched: tuple[str, ...]

    def correct(self, decisions: Mapping[str, PairwiseLabel], ids: Sequence[str]) -> int:
        return sum(decisions[case_id].value == self.references[case_id].label for case_id in ids)


def match_protocols(
    benchmark: Benchmark,
    left: Sequence[BallotEvidence],
    right: Sequence[BallotEvidence],
    left_spec: EvaluationSpec,
    right_spec: EvaluationSpec | None = None,
) -> MatchedProtocols:
    left_decisions = protocol_decisions(benchmark, left, left_spec)
    right_decisions = protocol_decisions(benchmark, right, right_spec or left_spec)
    cases: dict[str, BenchmarkCase] = {}
    references: dict[str, ResolvedReference] = {}
    for case in benchmark.cases:
        if case.schema.kind is not ReferenceKind.PAIRWISE:
            continue
        if (
            left_spec.split is not None
            and benchmark.splits.split_of(case.group_id) is not left_spec.split
        ):
            continue
        reference = benchmark.reference_for(case.id)
        if reference.resolved:
            cases[case.id] = case
            references[case.id] = reference
    matched = tuple(sorted(set(left_decisions) & set(right_decisions) & references.keys()))
    return MatchedProtocols(left_decisions, right_decisions, references, cases, matched)
