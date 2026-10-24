
from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from typing import Any

from lmpool.validation import (
    expect_mapping,
    expect_sequence,
    optional_string,
    required_string,
)
from lmpool_adjudication import ContentReceipt

from .benchmark import Benchmark
from .cases import BenchmarkCase, HumanJudgment
from .errors import CalibrationError
from .resolution import (
    ReferencePolicy,
    ReferenceStatus,
    ResolutionMethod,
    ResolvedReference,
)
from .schema import ReferenceKind, ReferenceSchema
from .splits import Split, SplitAssignment


def _mapping(value: object, path: str) -> Mapping[str, Any]:
    return expect_mapping(value, path, error_cls=CalibrationError)


def _req(raw: Mapping[str, Any], key: str, path: str) -> str:
    return required_string(raw.get(key), path, error_cls=CalibrationError)


def _opt(value: object, path: str) -> str | None:
    return optional_string(value, path, error_cls=CalibrationError)


def _extra(raw: Mapping[str, Any], known: set[str], declared: Mapping[str, Any]) -> dict[str, Any]:
    leftover = {key: value for key, value in raw.items() if key not in known}
    collisions = sorted(leftover.keys() & declared.keys())
    if collisions:
        raise CalibrationError(
            f"metadata collides with unknown authored fields: {', '.join(collisions)}"
        )
    return {**leftover, **dict(declared)}


def _decimal(value: object, path: str) -> Decimal:
    try:
        number = Decimal(str(value))
        if not number.is_finite():
            raise CalibrationError(f"{path} must be finite")
        return number
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise CalibrationError(f"{path} must be a decimal number") from exc


def parse_reference_schema(document: Mapping[str, Any]) -> ReferenceSchema:
    raw = _mapping(document, "schema")
    try:
        kind = ReferenceKind(raw.get("kind"))
    except (ValueError, TypeError) as exc:
        raise CalibrationError("schema.kind is not a known reference kind") from exc
    scale_raw = raw.get("numeric_scale")
    scale: tuple[Decimal, Decimal] | None = None
    if scale_raw is not None:
        bounds = expect_sequence(scale_raw, "schema.numeric_scale", error_cls=CalibrationError)
        if len(bounds) != 2:
            raise CalibrationError("schema.numeric_scale must have two bounds")
        scale = (_decimal(bounds[0], "numeric_scale[0]"), _decimal(bounds[1], "numeric_scale[1]"))
    classes = tuple(
        required_string(label, "schema class", error_cls=CalibrationError)
        for label in expect_sequence(
            raw.get("classes", ()), "schema.classes", error_cls=CalibrationError
        )
    )
    declared = _mapping(raw.get("metadata", {}), "schema.metadata")
    known = {"kind", "dimension", "classes", "rubric_fingerprint", "numeric_scale", "metadata"}
    return ReferenceSchema(
        kind=kind,
        dimension=raw.get("dimension", "overall"),
        classes=classes,
        rubric_fingerprint=optional_string(
            raw.get("rubric_fingerprint"), "schema.rubric_fingerprint", error_cls=CalibrationError
        ),
        numeric_scale=scale,
        metadata=_extra(raw, known, declared),
    )


def parse_content_receipt(document: Mapping[str, Any]) -> ContentReceipt:
    raw = _mapping(document, "candidate receipt")
    return ContentReceipt(
        _req(raw, "id", "receipt.id"),
        _req(raw, "content_hash", "receipt.content_hash"),
        _extra(
            raw,
            {"id", "content_hash", "metadata"},
            _mapping(raw.get("metadata", {}), "receipt.metadata"),
        ),
    )


def parse_benchmark_case(document: Mapping[str, Any]) -> BenchmarkCase:
    raw = _mapping(document, "case")
    candidates = tuple(
        parse_content_receipt(_mapping(item, "case.candidate"))
        for item in expect_sequence(
            raw.get("candidates", ()), "case.candidates", error_cls=CalibrationError
        )
    )
    slices = {
        required_string(key, "slice key", error_cls=CalibrationError): required_string(
            value, "slice value", error_cls=CalibrationError
        )
        for key, value in _mapping(raw.get("slices", {}), "case.slices").items()
    }
    declared = _mapping(raw.get("metadata", {}), "case.metadata")
    known = {"id", "group_id", "schema", "input_hash", "candidates", "slices", "metadata"}
    return BenchmarkCase(
        id=required_string(raw.get("id"), "case.id", error_cls=CalibrationError),
        group_id=required_string(raw.get("group_id"), "case.group_id", error_cls=CalibrationError),
        schema=parse_reference_schema(_mapping(raw.get("schema"), "case.schema")),
        input_hash=required_string(
            raw.get("input_hash"), "case.input_hash", error_cls=CalibrationError
        ),
        candidates=candidates,
        slices=slices,
        metadata=_extra(raw, known, declared),
    )


def parse_human_judgment(document: Mapping[str, Any]) -> HumanJudgment:
    raw = _mapping(document, "judgment")
    score_raw = raw.get("score")
    score = None if score_raw is None else _decimal(score_raw, "judgment.score")
    label = raw.get("label")
    if label is not None and not isinstance(label, str):
        raise CalibrationError("judgment.label must be a string")
    declared = _mapping(raw.get("metadata", {}), "judgment.metadata")
    provenance = _mapping(raw.get("provenance", {}), "judgment.provenance")
    known = {
        "case_id",
        "rater_id",
        "dimension",
        "label",
        "score",
        "unjudgeable",
        "reason",
        "annotation_revision",
        "provenance",
        "metadata",
    }
    return HumanJudgment(
        case_id=required_string(raw.get("case_id"), "judgment.case_id", error_cls=CalibrationError),
        rater_id=required_string(
            raw.get("rater_id"), "judgment.rater_id", error_cls=CalibrationError
        ),
        dimension=raw.get("dimension", "overall"),
        label=label,
        score=score,
        unjudgeable=raw.get("unjudgeable", False),
        reason=raw.get("reason", ""),
        annotation_revision=_opt(raw.get("annotation_revision"), "judgment.annotation_revision"),
        provenance=provenance,
        metadata=_extra(raw, known, declared),
    )


def parse_reference_policy(document: Mapping[str, Any]) -> ReferencePolicy:
    raw = _mapping(document, "policy")
    try:
        method = ResolutionMethod(raw.get("method", "unanimous"))
    except (ValueError, TypeError) as exc:
        raise CalibrationError("policy.method is not a known resolution method") from exc
    support = raw.get("min_support", 1)
    if not isinstance(support, int) or isinstance(support, bool):
        raise CalibrationError("policy.min_support must be an integer")
    return ReferencePolicy(
        method=method,
        min_support=support,
        rater_id=_opt(raw.get("rater_id"), "policy.rater_id"),
        metadata=_extra(
            raw,
            {"method", "min_support", "rater_id", "metadata"},
            _mapping(raw.get("metadata", {}), "policy.metadata"),
        ),
    )


def parse_split_assignment(document: Mapping[str, Any]) -> SplitAssignment:
    raw = _mapping(document, "splits")
    assignments: dict[str, Split] = {}
    for group_id, value in _mapping(raw.get("assignments", {}), "splits.assignments").items():
        try:
            assignments[group_id] = Split(value)
        except (ValueError, TypeError) as exc:
            raise CalibrationError(f"unknown split for group {group_id!r}") from exc
    seed = raw.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise CalibrationError("splits.seed must be an integer")
    return SplitAssignment(
        assignments=assignments,
        seed=seed,
        algorithm=raw.get("algorithm", "explicit"),
        metadata=_extra(
            raw,
            {"assignments", "seed", "algorithm", "metadata"},
            _mapping(raw.get("metadata", {}), "splits.metadata"),
        ),
    )


def parse_resolved_reference(document: Mapping[str, Any]) -> ResolvedReference:
    raw = _mapping(document, "reference")
    try:
        status = ReferenceStatus(raw.get("status"))
    except (ValueError, TypeError) as exc:
        raise CalibrationError("reference.status is not a known status") from exc
    score_raw = raw.get("score")
    return ResolvedReference(
        case_id=_req(raw, "case_id", "reference.case_id"),
        dimension=raw.get("dimension", "overall"),
        status=status,
        label=_opt(raw.get("label"), "reference.label"),
        score=None if score_raw is None else _decimal(score_raw, "reference.score"),
        metadata=_extra(
            raw,
            {
                "case_id",
                "dimension",
                "status",
                "label",
                "score",
                "support",
                "rater_ids",
                "raw_labels",
                "unjudgeable_raters",
                "reason",
                "metadata",
            },
            _mapping(raw.get("metadata", {}), "reference.metadata"),
        ),
        support=raw.get("support", 0),
        rater_ids=tuple(
            required_string(rid, "reference rater", error_cls=CalibrationError)
            for rid in expect_sequence(
                raw.get("rater_ids", ()), "reference.rater_ids", error_cls=CalibrationError
            )
        ),
        raw_labels=tuple(
            required_string(label, "reference raw label", error_cls=CalibrationError)
            for label in expect_sequence(
                raw.get("raw_labels", ()), "reference.raw_labels", error_cls=CalibrationError
            )
        ),
        unjudgeable_raters=tuple(
            required_string(rid, "reference unjudgeable rater", error_cls=CalibrationError)
            for rid in expect_sequence(
                raw.get("unjudgeable_raters", ()),
                "reference.unjudgeable_raters",
                error_cls=CalibrationError,
            )
        ),
        reason=raw.get("reason", ""),
    )


def parse_benchmark(document: Mapping[str, Any]) -> Benchmark:
    raw = _mapping(document, "benchmark")
    schema_version = raw.get("schema_version", 1)
    if not isinstance(schema_version, int) or isinstance(schema_version, bool):
        raise CalibrationError("benchmark.schema_version must be an integer")
    declared = _mapping(raw.get("metadata", {}), "benchmark.metadata")
    known = {
        "schema_version",
        "id",
        "version",
        "policy",
        "splits",
        "cases",
        "judgments",
        "references",
        "metadata",
    }
    return Benchmark(
        id=_req(raw, "id", "benchmark.id"),
        version=_req(raw, "version", "benchmark.version"),
        cases=tuple(
            parse_benchmark_case(_mapping(case, "benchmark.case"))
            for case in expect_sequence(
                raw.get("cases", ()), "benchmark.cases", error_cls=CalibrationError
            )
        ),
        judgments=tuple(
            parse_human_judgment(_mapping(judgment, "benchmark.judgment"))
            for judgment in expect_sequence(
                raw.get("judgments", ()), "benchmark.judgments", error_cls=CalibrationError
            )
        ),
        policy=parse_reference_policy(_mapping(raw.get("policy"), "benchmark.policy")),
        splits=parse_split_assignment(_mapping(raw.get("splits"), "benchmark.splits")),
        references=tuple(
            parse_resolved_reference(_mapping(ref, "benchmark.reference"))
            for ref in expect_sequence(
                raw.get("references", ()), "benchmark.references", error_cls=CalibrationError
            )
        ),
        schema_version=schema_version,
        metadata=_extra(raw, known, declared),
    )


__all__ = [
    "parse_benchmark",
    "parse_benchmark_case",
    "parse_content_receipt",
    "parse_human_judgment",
    "parse_reference_policy",
    "parse_reference_schema",
    "parse_resolved_reference",
    "parse_split_assignment",
]
