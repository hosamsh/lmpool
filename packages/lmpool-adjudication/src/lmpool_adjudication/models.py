
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from lmpool.errors import ConfigurationError
from lmpool.model import normalize_provider_name
from lmpool.serialization import canonical_hash, json_value
from lmpool.validation import freeze_mapping, require_non_empty_string, require_positive_int

if TYPE_CHECKING:
    from .probability import PairwiseProbability, ProbabilityContract


def _text(value: object, name: str) -> None:
    require_non_empty_string(value, name, error_cls=ConfigurationError)


def _metadata(instance: Any) -> None:
    object.__setattr__(
        instance,
        "metadata",
        freeze_mapping(instance.metadata, "metadata", error_cls=ConfigurationError),
    )


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    provider: str
    model: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "provider", normalize_provider_name(self.provider))
        _text(self.model, "model")


@dataclass(frozen=True, slots=True)
class Candidate:
    id: str
    content: str
    origin: ModelIdentity
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _text(self.id, "candidate.id")
        if not isinstance(self.content, str):
            raise ConfigurationError("candidate.content must be a string")
        if not isinstance(self.origin, ModelIdentity):
            raise ConfigurationError("candidate.origin must be a ModelIdentity")
        _metadata(self)


@dataclass(frozen=True, slots=True)
class Judge:
    id: str
    pool_model: str
    identity: ModelIdentity
    instructions: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _text(self.id, "judge.id")
        _text(self.pool_model, "judge.pool_model")
        if not isinstance(self.identity, ModelIdentity):
            raise ConfigurationError("judge.identity must be a ModelIdentity")
        if not isinstance(self.instructions, str):
            raise ConfigurationError("judge.instructions must be a string")
        _metadata(self)


@dataclass(frozen=True, slots=True)
class AdjudicationSpec:
    task: str
    candidates: tuple[Candidate, ...]
    judges: tuple[Judge, ...]
    max_output_tokens: int = 512
    metadata: Mapping[str, Any] = field(default_factory=dict)
    panel: JudgePanel | None = None
    probability: ProbabilityContract | None = None

    def __post_init__(self) -> None:
        _text(self.task, "task")
        require_positive_int(
            self.max_output_tokens, "max_output_tokens", error_cls=ConfigurationError
        )
        for name, kind, minimum in (("candidates", Candidate, 2), ("judges", Judge, 1)):
            values = tuple(getattr(self, name))
            if len(values) < minimum or any(not isinstance(value, kind) for value in values):
                raise ConfigurationError(
                    f"{name} must contain at least {minimum} {kind.__name__} values"
                )
            if len({value.id for value in values}) != len(values):
                raise ConfigurationError(f"{name} ids must be unique")
            object.__setattr__(self, name, values)
        identities = tuple(judge.identity for judge in self.judges)
        if len(set(identities)) != len(identities):
            raise ConfigurationError("judges must use distinct provider/model identities")
        if self.panel is not None:
            if not isinstance(self.panel, JudgePanel):
                raise ConfigurationError("panel must be a JudgePanel")
            if any(judge.instructions for judge in self.judges):
                raise ConfigurationError("a shared judge panel forbids per-judge instructions")
        if self.probability is not None:
            from .probability import ProbabilityContract

            if not isinstance(self.probability, ProbabilityContract):
                raise ConfigurationError("probability must be a ProbabilityContract")
        _metadata(self)


class PresentationOrder(StrEnum):
    AB = "ab"
    BA = "ba"


class Verdict(StrEnum):
    A = "a"
    B = "b"
    TIE = "tie"
    ABSTAIN = "abstain"


def _panel_text(value: object, name: str) -> None:
    _text(value, name)
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{name} must be a non-blank string")


@dataclass(frozen=True, slots=True)
class CalibrationExample:
    id: str
    task: str
    candidate_a: str
    candidate_b: str
    verdict: Verdict
    reason: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("id", "task", "candidate_a", "candidate_b", "reason"):
            _panel_text(getattr(self, name), f"calibration_example.{name}")
        if not isinstance(self.verdict, Verdict):
            raise ConfigurationError("calibration_example.verdict must be a Verdict")
        _metadata(self)

    def document(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task": self.task,
            "candidate_a": self.candidate_a,
            "candidate_b": self.candidate_b,
            "verdict": self.verdict.value,
            "reason": self.reason,
            "metadata": json_value(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class JudgePanelIdentity:
    id: str
    version: str
    fingerprint: str

    def __post_init__(self) -> None:
        _panel_text(self.id, "panel.id")
        _panel_text(self.version, "panel.version")
        if (
            not isinstance(self.fingerprint, str)
            or len(self.fingerprint) != 64
            or any(char not in "0123456789abcdef" for char in self.fingerprint)
        ):
            raise ConfigurationError("panel.fingerprint must be a SHA-256 hex digest")

    def document(self) -> dict[str, str]:
        return {"id": self.id, "version": self.version, "fingerprint": self.fingerprint}


@dataclass(frozen=True, slots=True)
class JudgePanel:
    id: str
    version: str
    system_prompt: str
    rubric: str
    calibration_examples: tuple[CalibrationExample, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("id", "version", "system_prompt", "rubric"):
            _panel_text(getattr(self, name), f"panel.{name}")
        if isinstance(self.calibration_examples, (str, bytes)):
            raise ConfigurationError(
                "panel.calibration_examples must contain CalibrationExample values"
            )
        examples = tuple(self.calibration_examples)
        if any(not isinstance(example, CalibrationExample) for example in examples):
            raise ConfigurationError(
                "panel.calibration_examples must contain CalibrationExample values"
            )
        if len({example.id for example in examples}) != len(examples):
            raise ConfigurationError("panel calibration example ids must be unique")
        object.__setattr__(self, "calibration_examples", examples)
        _metadata(self)

    def document(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "version": self.version,
            "system_prompt": self.system_prompt,
            "rubric": self.rubric,
            "calibration_examples": [example.document() for example in self.calibration_examples],
            "metadata": json_value(self.metadata),
        }

    @property
    def identity(self) -> JudgePanelIdentity:
        return JudgePanelIdentity(self.id, self.version, canonical_hash(self.document()))


@dataclass(frozen=True, slots=True)
class BallotTarget:
    id: str
    match_id: str
    candidate_a: Candidate
    candidate_b: Candidate
    judge: Judge
    order: PresentationOrder
    recusal_reason: str | None = None
    panel_identity: JudgePanelIdentity | None = None
    task_receipt: str | None = None
    guidance_receipts: tuple[str, ...] = ()
    rubric_receipt: str | None = None

    def __post_init__(self) -> None:
        _text(self.id, "ballot.id")
        _text(self.match_id, "ballot.match_id")
        if not isinstance(self.candidate_a, Candidate) or not isinstance(
            self.candidate_b, Candidate
        ):
            raise ConfigurationError("ballot candidates must be Candidate values")
        if self.candidate_a.id == self.candidate_b.id:
            raise ConfigurationError("a candidate cannot be paired with itself")
        if not isinstance(self.judge, Judge) or not isinstance(self.order, PresentationOrder):
            raise ConfigurationError("ballot requires a Judge and a PresentationOrder")
        recused = self.judge.identity in {self.candidate_a.origin, self.candidate_b.origin}
        if self.recusal_reason != ("candidate_origin" if recused else None):
            raise ConfigurationError("ballot recusal must match candidate origin identity")
        if self.panel_identity is not None and not isinstance(
            self.panel_identity, JudgePanelIdentity
        ):
            raise ConfigurationError("ballot.panel_identity must be a JudgePanelIdentity")


@dataclass(frozen=True, slots=True)
class PairwiseBallot:
    target: BallotTarget
    verdict: Verdict | None
    reason: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)
    actual_model_names: tuple[str, ...] = ()
    probabilities: PairwiseProbability | None = None
    probability_contract: str | None = None
    probability_policy: ProbabilityContract | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.target, BallotTarget):
            raise ConfigurationError("ballot.target must be a BallotTarget")
        if self.target.recusal_reason is not None:
            if self.verdict is not None:
                raise ConfigurationError("recused ballots cannot have a verdict")
        elif not isinstance(self.verdict, Verdict):
            raise ConfigurationError("eligible ballots must have a Verdict")
        if not isinstance(self.reason, str):
            raise ConfigurationError("ballot.reason must be a string")
        names = tuple(self.actual_model_names)
        if isinstance(self.actual_model_names, str) or any(
            not isinstance(name, str) or not name for name in names
        ):
            raise ConfigurationError("actual_model_names must contain non-empty strings")
        if self.recused and names:
            raise ConfigurationError("recused ballots cannot have actual response models")
        object.__setattr__(self, "actual_model_names", names)
        self._validate_probability()
        _metadata(self)

    def _validate_probability(self) -> None:
        from .probability import PairwiseProbability

        if self.probabilities is not None and not isinstance(
            self.probabilities, PairwiseProbability
        ):
            raise ConfigurationError("ballot.probabilities must be a PairwiseProbability")
        if self.probability_contract is not None and (
            not isinstance(self.probability_contract, str) or not self.probability_contract
        ):
            raise ConfigurationError("ballot.probability_contract must be a non-empty string")
        if self.recused and (
            self.probabilities is not None
            or self.probability_contract
            or self.probability_policy is not None
        ):
            raise ConfigurationError("recused ballots cannot carry probability evidence")
        bind_probability_policy(self, "ballot")

    @property
    def winner(self) -> str | None:
        if self.verdict not in {Verdict.A, Verdict.B}:
            return None
        first, second = (self.target.candidate_a.id, self.target.candidate_b.id)
        if self.target.order is PresentationOrder.BA:
            first, second = second, first
        return first if self.verdict is Verdict.A else second

    @property
    def recused(self) -> bool:
        return self.target.recusal_reason is not None


def bind_probability_policy(ballot: Any, label: str) -> None:
    from .probability import ProbabilityContract

    policy = ballot.probability_policy
    if policy is None:
        return
    if not isinstance(policy, ProbabilityContract):
        raise ConfigurationError(f"{label}.probability_policy must be a ProbabilityContract")
    if ballot.probabilities is None:
        raise ConfigurationError(f"{label}.probability_policy requires probabilities")
    if ballot.probability_contract is None:
        object.__setattr__(ballot, "probability_contract", policy.identity)
    elif ballot.probability_contract != policy.identity:
        raise ConfigurationError(
            f"{label}.probability_contract does not match its contract document"
        )
    policy.validate(ballot.probabilities, ballot.verdict)
