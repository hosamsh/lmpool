
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from lmpool.serialization import canonical_hash, json_value
from lmpool.validation import freeze_mapping, require_positive_int, required_string

from .cases import BenchmarkCase, HumanJudgment
from .errors import CalibrationError
from .resolution import (
    ReferencePolicy,
    ReferenceStatus,
    ResolvedReference,
    resolve_reference,
)
from .splits import (
    SplitAssignment,
    assert_group_integrity,
    assert_no_guidance_leakage,
    assert_no_split_leakage,
)

BENCHMARK_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class Benchmark:
    id: str
    version: str
    cases: tuple[BenchmarkCase, ...]
    judgments: tuple[HumanJudgment, ...]
    policy: ReferencePolicy
    splits: SplitAssignment
    references: tuple[ResolvedReference, ...]
    schema_version: int = BENCHMARK_SCHEMA_VERSION
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        required_string(self.id, "benchmark.id", error_cls=CalibrationError)
        required_string(self.version, "benchmark.version", error_cls=CalibrationError)
        require_positive_int(
            self.schema_version, "benchmark.schema_version", error_cls=CalibrationError
        )
        if self.schema_version != BENCHMARK_SCHEMA_VERSION:
            raise CalibrationError("unsupported benchmark schema version")
        if not isinstance(self.policy, ReferencePolicy):
            raise CalibrationError("benchmark.policy must be a ReferencePolicy")
        if not isinstance(self.splits, SplitAssignment):
            raise CalibrationError("benchmark.splits must be a SplitAssignment")
        cases = tuple(self.cases)
        if not cases or any(not isinstance(case, BenchmarkCase) for case in cases):
            raise CalibrationError("benchmark requires BenchmarkCase values")
        by_id = {case.id: case for case in cases}
        if len(by_id) != len(cases):
            raise CalibrationError("benchmark case ids must be unique")
        object.__setattr__(self, "cases", cases)
        self._validate_judgments(by_id)
        assert_group_integrity(cases, self.splits)
        assert_no_split_leakage(cases, self.splits)
        self._validate_references(by_id)
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "benchmark.metadata", error_cls=CalibrationError),
        )

    def _validate_judgments(self, by_id: Mapping[str, BenchmarkCase]) -> None:
        judgments = tuple(self.judgments)
        seen: set[tuple[str, str, str]] = set()
        for judgment in judgments:
            if not isinstance(judgment, HumanJudgment):
                raise CalibrationError("benchmark requires HumanJudgment values")
            case = by_id.get(judgment.case_id)
            if case is None:
                raise CalibrationError(f"judgment references unknown case {judgment.case_id!r}")
            judgment.validate_against(case.schema)
            key = (judgment.case_id, judgment.dimension, judgment.rater_id)
            if key in seen:
                raise CalibrationError("duplicate rater judgment for a case and dimension")
            seen.add(key)
        object.__setattr__(self, "judgments", judgments)

    def _validate_references(self, by_id: Mapping[str, BenchmarkCase]) -> None:
        references = tuple(self.references)
        if any(not isinstance(ref, ResolvedReference) for ref in references):
            raise CalibrationError("benchmark references must be ResolvedReference values")
        keyed: set[tuple[str, str]] = set()
        for ref in references:
            case = by_id.get(ref.case_id)
            if case is None:
                raise CalibrationError(f"reference targets unknown case {ref.case_id!r}")
            if ref.dimension != case.schema.dimension:
                raise CalibrationError("reference dimension does not match case schema")
            key = (ref.case_id, ref.dimension)
            if key in keyed:
                raise CalibrationError("duplicate reference for a case and dimension")
            keyed.add(key)
        if len(references) != len(by_id):
            raise CalibrationError("each case needs exactly one resolved reference")
        for ref in references:
            case = by_id[ref.case_id]
            judgments = tuple(j for j in self.judgments if j.case_id == case.id)
            expected = (
                resolve_reference(case.schema, self.policy, judgments)
                if judgments
                else _absent_reference(case)
            )
            if {k: v for k, v in ref.document().items() if k != "metadata"} != {
                k: v for k, v in expected.document().items() if k != "metadata"
            }:
                raise CalibrationError("resolved reference contradicts raw judgments and policy")
        object.__setattr__(self, "references", references)

    def reference_for(self, case_id: str) -> ResolvedReference:
        for ref in self.references:
            if ref.case_id == case_id:
                return ref
        raise CalibrationError(f"no reference for case {case_id!r}")

    def document(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "version": self.version,
            "policy": self.policy.document(),
            "splits": self.splits.document(),
            "cases": [case.document() for case in self.cases],
            "judgments": [judgment.document() for judgment in self.judgments],
            "references": [ref.document() for ref in self.references],
            "metadata": json_value(self.metadata),
        }

    @property
    def fingerprint(self) -> str:
        return canonical_hash(self.document())


def build_benchmark(
    *,
    id: str,
    version: str,
    cases: Sequence[BenchmarkCase],
    judgments: Sequence[HumanJudgment],
    policy: ReferencePolicy,
    splits: SplitAssignment,
    schema_version: int = BENCHMARK_SCHEMA_VERSION,
    guidance_content_hashes: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> Benchmark:
    cases = tuple(cases)
    assert_no_guidance_leakage(cases, guidance_content_hashes)
    grouped: dict[str, list[HumanJudgment]] = defaultdict(list)
    for judgment in judgments:
        grouped[judgment.case_id].append(judgment)
    references = tuple(
        resolve_reference(case.schema, policy, grouped[case.id])
        if grouped.get(case.id)
        else _absent_reference(case)
        for case in cases
    )
    return Benchmark(
        id=id,
        version=version,
        cases=cases,
        judgments=tuple(judgments),
        policy=policy,
        splits=splits,
        references=references,
        schema_version=schema_version,
        metadata=metadata or {},
    )


def _absent_reference(case: BenchmarkCase) -> ResolvedReference:
    return ResolvedReference(
        case_id=case.id,
        dimension=case.schema.dimension,
        status=ReferenceStatus.UNRESOLVED,
        label=None,
        score=None,
        support=0,
        rater_ids=(),
        raw_labels=(),
        unjudgeable_raters=(),
        reason="no human judgments were provided",
    )


__all__ = ["BENCHMARK_SCHEMA_VERSION", "Benchmark", "build_benchmark"]
