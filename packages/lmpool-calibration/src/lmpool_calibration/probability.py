
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

from lmpool.decision.types import BooleanAnswer, ChoiceAnswer
from lmpool.serialization import canonical_hash, json_value
from lmpool.validation import freeze_mapping, require_finite_number, required_string
from lmpool_adjudication import (
    BallotEvidence,
    ModelIdentity,
    PresentationOrder,
    ProbabilityContract,
    Verdict,
)

from ._configuration import _owned, configuration_schema
from ._evidence import classify_orders, join_evidence
from ._scoring import (
    ProbabilityScore,
    binary_squared_error,
    multiclass_squared_error,
    negative_log_probability,
    weighted_mean,
)
from .benchmark import Benchmark
from .cases import BenchmarkCase
from .corrections import DEFAULT_SUM_TOLERANCE, validate_distribution
from .errors import CalibrationError
from .evaluation_spec import EvaluationSpec
from .manifest import EvidenceManifest
from .matching import verify_candidate_content
from .report import MetricValue
from .splits import Split

CANONICAL_CLASSES: tuple[str, ...] = ("candidate_a", "candidate_b", "tie")
_DEFAULT_CONTRACT = ProbabilityContract()


def _declared_contract(ballot: BallotEvidence) -> ProbabilityContract:
    if ballot.probability_policy is not None:
        return ballot.probability_policy
    if ballot.probability_contract in {None, _DEFAULT_CONTRACT.identity}:
        return _DEFAULT_CONTRACT
    raise CalibrationError(
        f"probability evidence declares contract {ballot.probability_contract!r} without its "
        "contract document; supply probability_contract_document so its tolerance can be "
        "verified"
    )




@dataclass(frozen=True, slots=True)
class ClippingPolicy:
    name: str = "none"
    epsilon: float = 0.0

    def __post_init__(self) -> None:
        require_finite_number(
            self.epsilon, "clipping.epsilon", error_cls=CalibrationError, minimum=0
        )
        if self.name not in {"none", "epsilon"}:
            raise CalibrationError("clipping policy name must be none or epsilon")
        if self.name == "none" and self.epsilon != 0.0:
            raise CalibrationError("the none clipping policy forbids an epsilon")
        if self.name == "epsilon" and not 0.0 < self.epsilon < 0.5:
            raise CalibrationError("epsilon clipping requires 0 < epsilon < 0.5")

    def clip(self, probability: float) -> float:
        if self.name == "none":
            return probability
        return min(max(probability, self.epsilon), 1.0 - self.epsilon)

    def document(self) -> dict[str, Any]:
        return {"name": self.name, "epsilon": self.epsilon}


_BINNING_ALGORITHMS = frozenset({"equal_width"})


@dataclass(frozen=True, slots=True)
class BinningPolicy:
    bins: int = 10
    name: str = "equal_width"

    def __post_init__(self) -> None:
        if not isinstance(self.bins, int) or isinstance(self.bins, bool) or self.bins < 1:
            raise CalibrationError("binning requires a positive bin count")
        if not isinstance(self.name, str) or self.name not in _BINNING_ALGORITHMS:
            raise CalibrationError(
                f"binning.name {self.name!r} is not implemented; supported: "
                + ", ".join(sorted(_BINNING_ALGORITHMS))
            )

    def index(self, value: float) -> int:
        return min(int(value * self.bins), self.bins - 1)

    def document(self) -> dict[str, Any]:
        return {"bins": self.bins, "name": self.name}




@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    weight: float
    mean_confidence: float | None
    observed_frequency: float | None

    def document(self) -> dict[str, Any]:
        return {
            "lower": self.lower,
            "upper": self.upper,
            "count": self.count,
            "weight": self.weight,
            "mean_confidence": self.mean_confidence,
            "observed_frequency": self.observed_frequency,
        }


@dataclass(frozen=True, slots=True)
class _Prediction:
    distribution: tuple[float, float, float]
    reference: str
    weight: float
    order: str


def _brier(predictions: Sequence[_Prediction]) -> ProbabilityScore:
    return weighted_mean(
        (
            multiclass_squared_error(row.distribution, CANONICAL_CLASSES.index(row.reference)),
            row.weight,
        )
        for row in predictions
    )


def _log_loss(predictions: Sequence[_Prediction], clipping: ClippingPolicy) -> ProbabilityScore:
    return weighted_mean(
        (
            negative_log_probability(
                clipping.clip(row.distribution[CANONICAL_CLASSES.index(row.reference)])
            ),
            row.weight,
        )
        for row in predictions
    )


def _reliability(
    points: Sequence[tuple[float, bool, float]], binning: BinningPolicy
) -> tuple[ReliabilityBin, ...]:
    weights = [0.0] * binning.bins
    confidence_sums = [0.0] * binning.bins
    correct_sums = [0.0] * binning.bins
    counts = [0] * binning.bins
    for confidence, correct, weight in points:
        index = binning.index(confidence)
        weights[index] += weight
        confidence_sums[index] += weight * confidence
        correct_sums[index] += weight * (1.0 if correct else 0.0)
        counts[index] += 1
    bins: list[ReliabilityBin] = []
    for index in range(binning.bins):
        weight = weights[index]
        has_data = weight > 0
        bins.append(
            ReliabilityBin(
                lower=index / binning.bins,
                upper=(index + 1) / binning.bins,
                count=counts[index],
                weight=weight,
                mean_confidence=confidence_sums[index] / weight if has_data else None,
                observed_frequency=correct_sums[index] / weight if has_data else None,
            )
        )
    return tuple(bins)


def _expected_calibration_error(bins: Sequence[ReliabilityBin]) -> float | None:
    total = sum(bin_.weight for bin_ in bins)
    if total <= 0:
        return None
    error = 0.0
    for bin_ in bins:
        if (
            bin_.weight > 0
            and bin_.mean_confidence is not None
            and bin_.observed_frequency is not None
        ):
            error += bin_.weight * abs(bin_.observed_frequency - bin_.mean_confidence)
    return error / total




@dataclass(frozen=True, slots=True)
class ProbabilityEvidence:
    case_id: str
    judge_id: str
    classes: tuple[str, ...]
    distribution: tuple[float, ...]
    source_kind: str
    source_contract: str | None = None
    order: str | None = None
    input_hash: str | None = None
    schema_fingerprint: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    sum_tolerance: float = DEFAULT_SUM_TOLERANCE

    def __post_init__(self) -> None:
        required_string(self.case_id, "evidence.case_id", error_cls=CalibrationError)
        required_string(self.judge_id, "evidence.judge_id", error_cls=CalibrationError)
        required_string(self.source_kind, "evidence.source_kind", error_cls=CalibrationError)
        classes = tuple(self.classes)
        if len(classes) < 2 or len(set(classes)) != len(classes):
            raise CalibrationError("probability evidence needs >=2 unique classes")
        distribution = validate_distribution(self.distribution, sum_tolerance=self.sum_tolerance)
        if len(distribution) != len(classes):
            raise CalibrationError("distribution length must match the class count")
        object.__setattr__(self, "sum_tolerance", float(self.sum_tolerance))
        object.__setattr__(self, "classes", classes)
        object.__setattr__(self, "distribution", distribution)
        if self.source_contract is not None:
            required_string(
                self.source_contract, "evidence.source_contract", error_cls=CalibrationError
            )
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "evidence.metadata", error_cls=CalibrationError),
        )

    def probability_of(self, class_name: str) -> float:
        return self.distribution[self.classes.index(class_name)]

    def document(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "judge_id": self.judge_id,
            "classes": list(self.classes),
            "distribution": list(self.distribution),
            "source_kind": self.source_kind,
            "source_contract": self.source_contract,
            "order": self.order,
            "input_hash": self.input_hash,
            "schema_fingerprint": self.schema_fingerprint,
            "sum_tolerance": self.sum_tolerance,
            "metadata": json_value(self.metadata),
        }


def probability_evidence_from_ballot(
    case: BenchmarkCase, evidence: BallotEvidence
) -> ProbabilityEvidence | None:
    if evidence.probabilities is None or evidence.recused or evidence.verdict is Verdict.ABSTAIN:
        return None
    verify_candidate_content(case, evidence)
    contract = _declared_contract(evidence)
    canonical = evidence.probabilities.canonical(evidence.order)
    if evidence.candidate_a != case.candidate_order()[0]:
        canonical = canonical.canonical(PresentationOrder.BA)
    return ProbabilityEvidence(
        case_id=case.id,
        judge_id=evidence.judge_id,
        classes=CANONICAL_CLASSES,
        distribution=(canonical.p_a, canonical.p_b, canonical.p_tie),
        source_kind="judge_reported",
        source_contract=evidence.probability_contract,
        order=evidence.order.value,
        sum_tolerance=contract.sum_tolerance,
    )


def probability_evidence_from_boolean(
    case_id: str,
    judge_id: str,
    answer: BooleanAnswer,
    *,
    classes: tuple[str, str] = ("false", "true"),
    source_contract: str | None = None,
    case: BenchmarkCase | None = None,
) -> ProbabilityEvidence:
    probability = float(answer.probability_true)
    return ProbabilityEvidence(
        case_id=case_id,
        judge_id=judge_id,
        classes=classes,
        distribution=(1.0 - probability, probability),
        source_kind="decision_boolean",
        input_hash=None if case is None else case.input_hash,
        schema_fingerprint=None if case is None else canonical_hash(case.schema.document()),
        source_contract=source_contract,
    )


def probability_evidence_from_choice(
    case_id: str,
    judge_id: str,
    answer: ChoiceAnswer,
    classes: Sequence[str],
    *,
    source_contract: str | None = None,
    case: BenchmarkCase | None = None,
) -> ProbabilityEvidence:
    distribution = answer.distribution
    if distribution is None:
        raise CalibrationError("choice answer has no distribution to import")
    missing = set(classes) - set(distribution)
    if missing:
        raise CalibrationError(f"choice distribution missing classes: {sorted(missing)}")
    return ProbabilityEvidence(
        case_id=case_id,
        judge_id=judge_id,
        classes=tuple(classes),
        distribution=tuple(float(distribution[name]) for name in classes),
        source_kind="decision_choice",
        input_hash=None if case is None else case.input_hash,
        schema_fingerprint=None if case is None else canonical_hash(case.schema.document()),
        source_contract=source_contract,
    )




@dataclass(frozen=True, slots=True)
class ProbabilityJudge:
    judge_id: str
    identity: ModelIdentity
    observations: int
    source_kinds: tuple[str, ...]
    contracts: tuple[str, ...]
    multiclass_brier: ProbabilityScore
    multiclass_log_loss: ProbabilityScore
    reliability_bins: tuple[ReliabilityBin, ...]
    expected_calibration_error: float | None
    binary_conditioned: int
    binary_brier: ProbabilityScore
    binary_log_loss: ProbabilityScore
    order_counts: Mapping[str, int]
    order_scores: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("order_counts", "order_scores"):
            object.__setattr__(
                self,
                name,
                freeze_mapping(
                    getattr(self, name),
                    name,
                    error_cls=CalibrationError,
                ),
            )

    def summary(self) -> dict[str, Any]:
        return {
            "judge_id": self.judge_id,
            "observations": self.observations,
            "multiclass_brier": self.multiclass_brier.document(),
            "multiclass_log_loss": self.multiclass_log_loss.document(),
            "expected_calibration_error": self.expected_calibration_error,
            "binary_conditioned": self.binary_conditioned,
            "binary_brier": self.binary_brier.document(),
            "binary_log_loss": self.binary_log_loss.document(),
        }

    def document(self) -> dict[str, Any]:
        return {
            "judge_id": self.judge_id,
            "identity": {"provider": self.identity.provider, "model": self.identity.model},
            "observations": self.observations,
            "source_kinds": list(self.source_kinds),
            "contracts": list(self.contracts),
            "multiclass_brier": self.multiclass_brier.document(),
            "multiclass_log_loss": self.multiclass_log_loss.document(),
            "reliability_bins": [bin_.document() for bin_ in self.reliability_bins],
            "expected_calibration_error": self.expected_calibration_error,
            "binary_conditioning": "non_tie_references",
            "binary_conditioned": self.binary_conditioned,
            "binary_brier": self.binary_brier.document(),
            "binary_log_loss": self.binary_log_loss.document(),
            "order_counts": dict(sorted(self.order_counts.items())),
            "per_order": json_value(self.order_scores),
        }


@dataclass(frozen=True, slots=True)
class ProbabilityReport:
    benchmark_id: str
    benchmark_fingerprint: str
    split: str | None
    clipping: ClippingPolicy
    binning: BinningPolicy
    judges: tuple[ProbabilityJudge, ...]
    excluded: Mapping[str, int]
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "excluded",
            freeze_mapping(
                self.excluded,
                "probability.excluded",
                error_cls=CalibrationError,
            ),
        )

    def summary(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_fingerprint": self.benchmark_fingerprint,
            "split": self.split,
            "judges": [judge.summary() for judge in self.judges],
            "excluded": dict(sorted(self.excluded.items())),
            "coverage": MetricValue(
                0,
                0,
                "probability coverage is not measured; consult the agreement report",
                known=False,
            ).document(),
            "clipping": self.clipping.document(),
            "binning": self.binning.document(),
            "reason": self.reason,
        }

    def document(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_fingerprint": self.benchmark_fingerprint,
            "split": self.split,
            "clipping": self.clipping.document(),
            "binning": self.binning.document(),
            "judges": [judge.document() for judge in self.judges],
            "excluded": dict(sorted(self.excluded.items())),
            "reason": self.reason,
        }

    @property
    def usable(self) -> bool:
        return not self.reason

    def fingerprint(self) -> str:
        return canonical_hash(self.document())


@dataclass(frozen=True, slots=True)
class ImportedProbabilityJudge:
    judge_id: str
    classes: tuple[str, ...]
    observations: int
    multiclass_brier: ProbabilityScore
    multiclass_log_loss: ProbabilityScore
    reliability_bins: tuple[ReliabilityBin, ...]
    expected_calibration_error: float | None
    source_kinds: tuple[str, ...]
    contracts: tuple[str, ...]

    def summary(self) -> dict[str, Any]:
        return {
            "judge_id": self.judge_id,
            "classes": list(self.classes),
            "observations": self.observations,
            "multiclass_brier": self.multiclass_brier.document(),
            "multiclass_log_loss": self.multiclass_log_loss.document(),
            "expected_calibration_error": self.expected_calibration_error,
        }

    def document(self) -> dict[str, Any]:
        return {
            **self.summary(),
            "reliability_bins": [bin_.document() for bin_ in self.reliability_bins],
            "source_kinds": list(self.source_kinds),
            "contracts": list(self.contracts),
        }


@dataclass(frozen=True, slots=True)
class ImportedProbabilityReport:
    benchmark_fingerprint: str
    judges: tuple[ImportedProbabilityJudge, ...]
    excluded: Mapping[str, int]
    split: str | None
    clipping: ClippingPolicy
    binning: BinningPolicy
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "excluded",
            freeze_mapping(
                self.excluded,
                "probability.excluded",
                error_cls=CalibrationError,
            ),
        )

    @property
    def coverage(self) -> MetricValue:
        return MetricValue(0, 0, "no expected population for imported observations", known=False)

    @property
    def usable(self) -> bool:
        return not self.reason

    def summary(self) -> dict[str, Any]:
        return {
            "benchmark_fingerprint": self.benchmark_fingerprint,
            "split": self.split,
            "judges": [judge.summary() for judge in self.judges],
            "excluded": dict(sorted(self.excluded.items())),
            "coverage": self.coverage.document(),
            "clipping": self.clipping.document(),
            "binning": self.binning.document(),
            "reason": self.reason,
        }

    def document(self) -> dict[str, Any]:
        return {**self.summary(), "judges": [judge.document() for judge in self.judges]}


@dataclass(frozen=True, slots=True)
class ProbabilityEvalSpec:
    split: Split | None = None
    clipping: ClippingPolicy = field(default_factory=ClippingPolicy)
    binning: BinningPolicy = field(default_factory=BinningPolicy)
    manifest: EvidenceManifest | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.clipping, ClippingPolicy) or not isinstance(
            self.binning, BinningPolicy
        ):
            raise CalibrationError(
                "probability evaluation requires typed clipping and binning policies"
            )
        self.evaluation_spec()

    def document(self) -> dict[str, Any]:
        return {
            "split": None if self.split is None else self.split.value,
            "clipping": self.clipping.document(),
            "binning": self.binning.document(),
            "manifest": None if self.manifest is None else self.manifest.document(),
        }

    @classmethod
    def from_mapping(cls, value: object) -> Self:
        data = _owned(value, cls)
        base = EvaluationSpec.from_mapping(
            {name: data[name] for name in ("split", "manifest") if name in data}
        )
        return cls(
            split=base.split,
            manifest=base.manifest,
            clipping=ClippingPolicy(**_owned(data.get("clipping", {}), ClippingPolicy)),
            binning=BinningPolicy(**_owned(data.get("binning", {}), BinningPolicy)),
        )

    @classmethod
    def schema(cls) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "split": EvaluationSpec.schema()["properties"]["split"],
                "manifest": EvaluationSpec.schema()["properties"]["manifest"],
                "clipping": configuration_schema(
                    ClippingPolicy,
                    {
                        "name": {"enum": ["none", "epsilon"], "type": "string"},
                        "epsilon": {"type": "number", "minimum": 0, "exclusiveMaximum": 0.5},
                    },
                ),
                "binning": configuration_schema(
                    BinningPolicy,
                    {
                        "name": {"type": "string", "const": "equal_width"},
                        "bins": {"type": "integer", "minimum": 1},
                    },
                ),
            },
        }

    def evaluation_spec(self) -> EvaluationSpec:
        return EvaluationSpec(split=self.split, manifest=self.manifest)


def evaluate_probabilities(
    benchmark: Benchmark,
    evidence: Sequence[BallotEvidence],
    spec: ProbabilityEvalSpec | None = None,
) -> ProbabilityReport:
    spec = spec or ProbabilityEvalSpec()
    for ballot in evidence:
        if ballot.probabilities is not None:
            validate_distribution(
                (ballot.probabilities.p_a, ballot.probabilities.p_b, ballot.probabilities.p_tie),
                sum_tolerance=_declared_contract(ballot).sum_tolerance,
            )
    join = join_evidence(benchmark, evidence, spec.evaluation_spec())
    excluded: dict[str, int] = defaultdict(int, join.excluded)
    per_judge: dict[str, list[_Prediction]] = defaultdict(list)
    identities: dict[str, ModelIdentity] = {}
    sources: dict[str, set[str]] = defaultdict(set)
    contracts: dict[str, set[str]] = defaultdict(set)
    orders: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    probability_counts: dict[tuple[str, str], int] = defaultdict(int)
    for (case_id, judge_id, _trial_id), unit in join.units.items():
        probability_counts[(case_id, judge_id)] += sum(
            ballot.probabilities is not None
            and not ballot.recused
            and ballot.verdict is not Verdict.ABSTAIN
            for values in unit.values()
            for ballot in values.values()
        )
    for (case_id, judge_id, _trial_id), unit in join.units.items():
        case = join.case_by_id[case_id]
        kind, _ab, _ba = classify_orders(case, unit)
        if kind != "eligible":
            continue
        reference = benchmark.reference_for(case_id)
        probability_ballots = [
            ballot
            for order_map in unit.values()
            for ballot in order_map.values()
            if ballot.probabilities is not None
            and not ballot.recused
            and ballot.verdict is not Verdict.ABSTAIN
        ]
        if not probability_ballots:
            continue
        if not reference.resolved or reference.label not in CANONICAL_CLASSES:
            excluded["unresolved_reference"] += len(probability_ballots)
            continue
        weight = 1.0 / probability_counts[(case_id, judge_id)]
        for ballot in probability_ballots:
            assert ballot.probabilities is not None
            identities.setdefault(judge_id, ballot.judge_identity)
            converted = probability_evidence_from_ballot(case, ballot)
            assert converted is not None
            per_judge[judge_id].append(
                _Prediction(
                    (
                        converted.distribution[0],
                        converted.distribution[1],
                        converted.distribution[2],
                    ),
                    reference.label,
                    weight,
                    ballot.order.value,
                )
            )
            sources[judge_id].add("judge_reported")
            if ballot.probability_contract:
                contracts[judge_id].add(ballot.probability_contract)
            orders[judge_id][ballot.order.value] += 1
    judges = tuple(
        _probability_judge(
            judge_id, predictions, identities[judge_id], spec, sources, contracts, orders
        )
        for judge_id, predictions in sorted(per_judge.items())
    )
    reason = ""
    if not join.cases:
        reason = "benchmark has no pairwise cases in the selected scope"
    elif not judges:
        reason = "no probability evidence matched a resolved reference"
    return ProbabilityReport(
        benchmark_id=benchmark.id,
        benchmark_fingerprint=benchmark.fingerprint,
        split=None if spec.split is None else spec.split.value,
        clipping=spec.clipping,
        binning=spec.binning,
        judges=judges,
        excluded=dict(excluded),
        reason=reason,
    )


def _probability_judge(
    judge_id: str,
    predictions: Sequence[_Prediction],
    identity: ModelIdentity,
    spec: ProbabilityEvalSpec,
    sources: Mapping[str, set[str]],
    contracts: Mapping[str, set[str]],
    orders: Mapping[str, Mapping[str, int]],
) -> ProbabilityJudge:
    confidence_points: list[tuple[float, bool, float]] = []
    binary: list[_Prediction] = []
    for prediction in predictions:
        argmax = max(range(3), key=lambda index: prediction.distribution[index])
        confidence = prediction.distribution[argmax]
        correct = CANONICAL_CLASSES[argmax] == prediction.reference
        confidence_points.append((confidence, correct, prediction.weight))
        if prediction.reference in {"candidate_a", "candidate_b"}:
            pair = prediction.distribution[0] + prediction.distribution[1]
            if pair > 0:
                normalized = prediction.distribution[0] / pair
                binary.append(
                    _Prediction(
                        (normalized, 1.0 - normalized, 0.0),
                        prediction.reference,
                        prediction.weight,
                        prediction.order,
                    )
                )
    bins = _reliability(confidence_points, spec.binning)
    return ProbabilityJudge(
        judge_id=judge_id,
        identity=identity,
        observations=len(predictions),
        source_kinds=tuple(sorted(sources[judge_id])),
        contracts=tuple(sorted(contracts[judge_id])),
        multiclass_brier=_brier(predictions),
        multiclass_log_loss=_log_loss(predictions, spec.clipping),
        reliability_bins=bins,
        expected_calibration_error=_expected_calibration_error(bins),
        binary_conditioned=len(binary),
        binary_brier=_binary_brier(binary),
        binary_log_loss=_log_loss(binary, spec.clipping),
        order_counts=dict(orders[judge_id]),
        order_scores={
            order: {
                "brier": _brier([row for row in predictions if row.order == order]).document(),
                "log_loss": _log_loss(
                    [row for row in predictions if row.order == order], spec.clipping
                ).document(),
                "observations": sum(row.order == order for row in predictions),
            }
            for order in ("ab", "ba")
        },
    )


def _binary_brier(predictions: Sequence[_Prediction]) -> ProbabilityScore:
    return weighted_mean(
        (
            (
                binary_squared_error(row.distribution[0], float(row.reference == "candidate_a")),
                row.weight,
            )
            for row in predictions
        ),
        empty_reason="no non-tie conditioned observations",
    )


__all__ = [
    "CANONICAL_CLASSES",
    "BinningPolicy",
    "ClippingPolicy",
    "ImportedProbabilityJudge",
    "ImportedProbabilityReport",
    "ProbabilityEvalSpec",
    "ProbabilityEvidence",
    "ProbabilityJudge",
    "ProbabilityReport",
    "ProbabilityScore",
    "ReliabilityBin",
    "evaluate_imported_probabilities",
    "evaluate_probabilities",
    "probability_evidence_from_ballot",
    "probability_evidence_from_boolean",
    "probability_evidence_from_choice",
]


def evaluate_imported_probabilities(
    benchmark: Benchmark,
    evidence: Sequence[ProbabilityEvidence],
    spec: ProbabilityEvalSpec | None = None,
) -> ImportedProbabilityReport:
    spec = spec or ProbabilityEvalSpec()
    if spec.manifest is not None:
        raise CalibrationError(
            "evidence manifests are not supported for imported probabilities; "
            "pairwise AB/BA slots do not describe imported observation coverage"
        )
    cases = {
        case.id: case
        for case in benchmark.cases
        if spec.split is None or benchmark.splits.split_of(case.group_id) is spec.split
    }
    grouped: dict[tuple[str, tuple[str, ...]], list[ProbabilityEvidence]] = defaultdict(list)
    seen: dict[tuple[str, str, str | None], ProbabilityEvidence] = {}
    excluded: dict[str, int] = defaultdict(int)
    for row in evidence:
        case = cases.get(row.case_id)
        if (
            case is None
            or row.input_hash != case.input_hash
            or row.schema_fingerprint != canonical_hash(case.schema.document())
        ):
            raise CalibrationError("probability evidence requires matching input/schema receipts")
        if set(row.classes) != set(case.schema.classes):
            raise CalibrationError("probability classes conflict with reference schema")
        key = (row.case_id, row.judge_id, row.order)
        if key in seen:
            if seen[key] != row:
                raise CalibrationError("conflicting duplicate probability evidence")
            continue
        seen[key] = row
        if not benchmark.reference_for(row.case_id).resolved:
            excluded["unresolved_reference"] += 1
            continue
        grouped[(row.judge_id, case.schema.classes)].append(row)
    judges: list[ImportedProbabilityJudge] = []
    for (judge, classes), rows in sorted(grouped.items()):
        brier_losses: list[tuple[float, float]] = []
        log_losses: list[tuple[float, float]] = []
        points = []
        for row in rows:
            label = benchmark.reference_for(row.case_id).label
            distribution = [row.probability_of(name) for name in classes]
            target = classes.index(label or "")
            brier_losses.append((multiclass_squared_error(distribution, target), 1.0))
            probability = spec.clipping.clip(distribution[target])
            log_losses.append((negative_log_probability(probability), 1.0))
            winner = max(range(len(classes)), key=lambda index: distribution[index])
            points.append((distribution[winner], winner == target, 1.0))
        bins = _reliability(points, spec.binning)
        judges.append(
            ImportedProbabilityJudge(
                judge_id=judge,
                classes=classes,
                observations=len(rows),
                multiclass_brier=weighted_mean(brier_losses),
                multiclass_log_loss=weighted_mean(log_losses),
                reliability_bins=bins,
                expected_calibration_error=_expected_calibration_error(bins),
                source_kinds=tuple(sorted({row.source_kind for row in rows})),
                contracts=tuple(
                    sorted({row.source_contract for row in rows if row.source_contract is not None})
                ),
            )
        )
    return ImportedProbabilityReport(
        benchmark_fingerprint=benchmark.fingerprint,
        judges=tuple(judges),
        excluded=dict(excluded),
        split=None if spec.split is None else spec.split.value,
        clipping=spec.clipping,
        binning=spec.binning,
        reason="" if judges else "no resolved probability observations",
    )
