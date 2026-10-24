
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from lmpool.errors import ConfigurationError
from lmpool.serialization import json_value
from lmpool.validation import (
    expect_mapping,
    expect_sequence,
    freeze_mapping,
    required_string,
)

from .models import (
    JudgePanelIdentity,
    ModelIdentity,
    PresentationOrder,
    Verdict,
    bind_probability_policy,
)
from .probability import PairwiseProbability, ProbabilityContract

_HEX = frozenset("0123456789abcdef")


def content_fingerprint(content: str) -> str:
    if not isinstance(content, str):
        raise ConfigurationError("content must be a string")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _require_fingerprint(value: object, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(char not in _HEX for char in value):
        raise ConfigurationError(f"{name} must be a SHA-256 hex digest")
    return value


@dataclass(frozen=True, slots=True)
class ContentReceipt:
    id: str
    content_hash: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        required_string(self.id, "receipt.id", error_cls=ConfigurationError)
        _require_fingerprint(self.content_hash, "receipt.content_hash")
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "receipt.metadata", error_cls=ConfigurationError),
        )

    @classmethod
    def of(cls, id: str, content: str) -> ContentReceipt:
        return cls(id, content_fingerprint(content))

    def document(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content_hash": self.content_hash,
            "metadata": json_value(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class BallotEvidence:
    ballot_id: str
    match_id: str
    candidate_a: str
    candidate_b: str
    judge_id: str
    judge_identity: ModelIdentity
    order: PresentationOrder
    verdict: Verdict | None
    recused: bool = False
    recusal_reason: str | None = None
    panel: JudgePanelIdentity | None = None
    actual_models: tuple[str, ...] = ()
    judge_pool_model: str | None = None
    candidate_receipts: Mapping[str, str] = field(default_factory=dict)
    task_receipt: str | None = None
    probabilities: PairwiseProbability | None = None
    probability_contract: str | None = None
    reason: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict)
    probability_policy: ProbabilityContract | None = None

    def __post_init__(self) -> None:
        for name in ("ballot_id", "match_id", "candidate_a", "candidate_b", "judge_id"):
            required_string(getattr(self, name), name, error_cls=ConfigurationError)
        if self.candidate_a == self.candidate_b:
            raise ConfigurationError("a ballot requires distinct candidates")
        if not isinstance(self.judge_identity, ModelIdentity) or not isinstance(
            self.order, PresentationOrder
        ):
            raise ConfigurationError("ballot evidence requires typed judge identity and order")
        if not isinstance(self.recused, bool) or (self.verdict is None) != self.recused:
            raise ConfigurationError("only recused ballots have no verdict")
        if self.verdict is not None and not isinstance(self.verdict, Verdict):
            raise ConfigurationError("ballot evidence verdict must be typed")
        if self.panel is not None and not isinstance(self.panel, JudgePanelIdentity):
            raise ConfigurationError("ballot evidence panel must be typed")
        if self.recused:
            required_string(self.recusal_reason, "recusal_reason", error_cls=ConfigurationError)
        elif self.recusal_reason is not None:
            raise ConfigurationError("recorded ballot cannot carry a recusal reason")
        names = tuple(self.actual_models)
        if isinstance(self.actual_models, str) or any(
            not isinstance(name, str) or not name for name in names
        ):
            raise ConfigurationError("actual models must be non-empty strings")
        object.__setattr__(self, "actual_models", names)
        if self.judge_pool_model is not None:
            required_string(self.judge_pool_model, "judge_pool_model", error_cls=ConfigurationError)
        receipts = {
            required_string(key, "candidate receipt id", error_cls=ConfigurationError): (
                _require_fingerprint(value, "candidate receipt hash")
            )
            for key, value in dict(self.candidate_receipts).items()
        }
        object.__setattr__(
            self,
            "candidate_receipts",
            freeze_mapping(receipts, "candidate_receipts", error_cls=ConfigurationError),
        )
        if self.task_receipt is not None:
            _require_fingerprint(self.task_receipt, "task_receipt")
        self._validate_probability()
        if not isinstance(self.reason, str):
            raise ConfigurationError("ballot reason must be a string")
        object.__setattr__(
            self, "raw", freeze_mapping(self.raw, "raw ballot", error_cls=ConfigurationError)
        )

    def _validate_probability(self) -> None:
        if self.probabilities is not None and not isinstance(
            self.probabilities, PairwiseProbability
        ):
            raise ConfigurationError("ballot probabilities must be a PairwiseProbability")
        if self.probability_contract is not None and (
            not isinstance(self.probability_contract, str) or not self.probability_contract
        ):
            raise ConfigurationError("ballot probability_contract must be a non-empty string")
        if self.recused and (
            self.probabilities is not None
            or self.probability_contract
            or self.probability_policy is not None
        ):
            raise ConfigurationError("recused ballots carry no probability evidence")
        bind_probability_policy(self, "ballot evidence")

    @property
    def canonical_probabilities(self) -> PairwiseProbability | None:
        if self.probabilities is None:
            return None
        return self.probabilities.canonical(self.order)

    @property
    def winner(self) -> str | None:
        if self.verdict not in {Verdict.A, Verdict.B}:
            return None
        first = self.candidate_a if self.order is PresentationOrder.AB else self.candidate_b
        second = self.candidate_b if self.order is PresentationOrder.AB else self.candidate_a
        return first if self.verdict is Verdict.A else second

    def receipt(self, candidate_id: str) -> str | None:
        return self.candidate_receipts.get(candidate_id)


def _parse_receipts(value: object) -> dict[str, str]:
    if value is None:
        return {}
    mapping = expect_mapping(value, "candidate_receipts", error_cls=ConfigurationError)
    return {
        required_string(key, "candidate receipt id", error_cls=ConfigurationError): (
            _require_fingerprint(item, "candidate receipt hash")
        )
        for key, item in mapping.items()
    }


def parse_ballot_evidence(document: Mapping[str, Any]) -> BallotEvidence:
    raw = expect_mapping(document, "ballot", error_cls=ConfigurationError)
    identity = expect_mapping(
        raw.get("judge_identity"), "judge_identity", error_cls=ConfigurationError
    )
    panel = raw.get("panel_identity")
    if panel is not None:
        panel_map = expect_mapping(panel, "panel_identity", error_cls=ConfigurationError)
        panel = JudgePanelIdentity(
            *(
                required_string(panel_map.get(key), key, error_cls=ConfigurationError)
                for key in ("id", "version", "fingerprint")
            )
        )
    status = raw.get("status")
    if not isinstance(status, str) or status not in {"recorded", "recused"}:
        raise ConfigurationError("ballot status must be recorded or recused")
    recused = status == "recused"
    if recused:
        required_string(raw.get("recusal_reason"), "recusal_reason", error_cls=ConfigurationError)
        if raw.get("verdict") is not None:
            raise ConfigurationError("recused ballot cannot carry a verdict")
    try:
        order = PresentationOrder(raw.get("presentation_order"))
        verdict = None if recused else Verdict(raw.get("verdict"))
    except (ValueError, TypeError) as exc:
        raise ConfigurationError("invalid presentation order or verdict") from exc
    pool_model = raw.get("judge_pool_model")
    task = raw.get("task_receipt")
    probability_raw = raw.get("probabilities")
    probabilities = (
        None if probability_raw is None else PairwiseProbability.from_document(probability_raw)
    )
    contract = raw.get("probability_contract")
    policy_raw = raw.get("probability_contract_document")
    policy = (
        None
        if policy_raw is None
        else ProbabilityContract.from_document(
            expect_mapping(
                policy_raw, "probability_contract_document", error_cls=ConfigurationError
            )
        )
    )
    evidence = BallotEvidence(
        **{
            key: required_string(raw.get(key), key, error_cls=ConfigurationError)
            for key in ("ballot_id", "match_id", "candidate_a", "candidate_b", "judge_id")
        },
        judge_identity=ModelIdentity(
            *(
                required_string(identity.get(key), key, error_cls=ConfigurationError)
                for key in ("provider", "model")
            )
        ),
        order=order,
        verdict=verdict,
        recused=recused,
        recusal_reason=raw.get("recusal_reason"),
        panel=panel,
        actual_models=tuple(
            required_string(model, "actual model", error_cls=ConfigurationError)
            for model in expect_sequence(
                raw.get("actual_response_models", ()),
                "actual_response_models",
                error_cls=ConfigurationError,
            )
        ),
        judge_pool_model=pool_model,
        candidate_receipts=_parse_receipts(raw.get("candidate_receipts")),
        task_receipt=task if task is not None else None,
        probabilities=probabilities,
        probability_contract=contract,
        reason=raw.get("reason", ""),
        raw=raw,
        probability_policy=policy,
    )
    if "winner" in raw and raw.get("winner") != evidence.winner:
        raise ConfigurationError("ballot winner conflicts with presentation order and verdict")
    return evidence


__all__ = [
    "BallotEvidence",
    "ContentReceipt",
    "content_fingerprint",
    "parse_ballot_evidence",
]
