
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Self

from lmpool.serialization import canonical_hash
from lmpool.validation import expect_sequence, freeze_mapping

from ._configuration import _owned, configuration_schema
from ._scoring import binary_squared_error, multiclass_squared_error
from .benchmark import Benchmark
from .corrections import (
    CalibrationArtifact,
    CorrectionContext,
    CorrectionMethod,
    apply_distribution,
    apply_scalar,
    assert_disjoint,
    fit_isotonic,
    fit_monotone,
    fit_sigmoid,
    fit_temperature,
    identity_artifact,
    validate_distribution,
)
from .errors import CalibrationError
from .fit_options import DEFAULT_TEMPERATURE_FIT_OPTIONS, TemperatureFitOptions
from .resolution import ResolvedReference
from .schema import ReferenceKind, ReferenceSchema
from .splits import Split


@dataclass(frozen=True, slots=True)
class CalibrationDataset:
    benchmark_fingerprint: str
    split: Split
    inputs: Mapping[str, float | tuple[float, ...]]

    @classmethod
    def from_benchmark(
        cls,
        benchmark: Benchmark,
        split: Split,
        inputs: Mapping[str, float | tuple[float, ...]],
    ) -> Self:
        if not isinstance(benchmark, Benchmark):
            raise CalibrationError("dataset requires a Benchmark")
        dataset = cls(benchmark.fingerprint, split, inputs)
        _rows(benchmark, dataset, split)
        return dataset

    def __post_init__(self) -> None:
        if not isinstance(self.split, Split) or not isinstance(self.benchmark_fingerprint, str):
            raise CalibrationError("dataset requires a benchmark fingerprint and typed split")
        object.__setattr__(
            self,
            "inputs",
            freeze_mapping(self.inputs, "dataset.inputs", error_cls=CalibrationError),
        )

    @property
    def fingerprint(self) -> str:
        return canonical_hash(
            {
                "benchmark": self.benchmark_fingerprint,
                "split": self.split.value,
                "inputs": dict(self.inputs),
            }
        )


@dataclass(frozen=True, slots=True)
class SelectionPolicy:
    methods: tuple[CorrectionMethod, ...]
    metric: str = "brier"

    def document(self) -> dict[str, Any]:
        return {"methods": [method.value for method in self.methods], "metric": self.metric}

    @classmethod
    def from_mapping(cls, value: object) -> Self:
        data = _owned(value, cls)
        methods = expect_sequence(
            data.get("methods"), "selection.methods", error_cls=CalibrationError
        )
        try:
            return cls(
                tuple(CorrectionMethod(method) for method in methods), data.get("metric", "brier")
            )
        except (ValueError, TypeError) as exc:
            raise CalibrationError("selection requires declared correction methods") from exc

    @classmethod
    def schema(cls) -> dict[str, Any]:
        return configuration_schema(
            cls,
            {
                "methods": {
                    "type": "array",
                    "items": {"type": "string", "enum": [m.value for m in CorrectionMethod]},
                    "minItems": 1,
                    "uniqueItems": True,
                },
                "metric": {"type": "string", "enum": ["brier", "mae"]},
            },
        )

    def __post_init__(self) -> None:
        methods = tuple(self.methods)
        if not methods or any(not isinstance(method, CorrectionMethod) for method in methods):
            raise CalibrationError("selection requires typed candidate methods")
        if len(set(methods)) != len(methods):
            raise CalibrationError("selection methods must not contain duplicates")
        if self.metric not in {"brier", "mae"}:
            raise CalibrationError("selection metric must be brier or mae")
        object.__setattr__(self, "methods", methods)


_FittingRow = tuple[float | tuple[float, ...], ResolvedReference, ReferenceSchema]


def _rows(
    benchmark: Benchmark, dataset: CalibrationDataset, expected: Split
) -> tuple[list[_FittingRow], set[str]]:
    if dataset.benchmark_fingerprint != benchmark.fingerprint or dataset.split is not expected:
        raise CalibrationError(f"dataset must bind the benchmark {expected.value} split")
    cases = {case.id: case for case in benchmark.cases}
    if not dataset.inputs:
        raise CalibrationError("calibration dataset is empty")
    rows: list[_FittingRow] = []
    schemas: set[str] = set()
    groups: set[str] = set()
    for case_id, score in dataset.inputs.items():
        case = cases.get(case_id)
        if case is None or benchmark.splits.split_of(case.group_id) is not expected:
            raise CalibrationError("fitting/selection inputs contain a foreign or held-out case")
        reference = benchmark.reference_for(case_id)
        if not reference.resolved:
            raise CalibrationError("fitting/selection requires resolved human references")
        if isinstance(score, tuple):
            validate_distribution(score)
            if len(score) != len(case.schema.classes):
                raise CalibrationError("distribution must match the declared class count")
        elif (
            isinstance(score, bool)
            or not isinstance(score, (float, int))
            or not math.isfinite(score)
        ):
            raise CalibrationError("calibration scores must be finite numbers")
        elif case.schema.kind is ReferenceKind.NUMERIC:
            assert case.schema.numeric_scale is not None
            if (
                not float(case.schema.numeric_scale[0])
                <= score
                <= float(case.schema.numeric_scale[1])
            ):
                raise CalibrationError("numeric score falls outside the declared scale")
        elif len(case.schema.classes) != 2:
            raise CalibrationError("multiclass calibration requires complete distributions")
        schemas.add(canonical_hash(case.schema.document()))
        groups.add(case.group_id)
        rows.append((score, reference, case.schema))
    if len(schemas) != 1:
        raise CalibrationError("one correction must use one declared target schema")
    return rows, groups


def fit_correction(
    benchmark: Benchmark,
    fitting: CalibrationDataset,
    context: CorrectionContext,
    policy: SelectionPolicy,
    *,
    selection: CalibrationDataset | None = None,
    temperature: TemperatureFitOptions | None = None,
) -> CalibrationArtifact:
    if temperature is not None and not isinstance(temperature, TemperatureFitOptions):
        raise CalibrationError("temperature must be TemperatureFitOptions")
    if temperature is not None and CorrectionMethod.TEMPERATURE not in policy.methods:
        raise CalibrationError("temperature policy requires a temperature fitting candidate")
    temperature_policy = temperature or DEFAULT_TEMPERATURE_FIT_OPTIONS
    fit_rows, fit_groups = _rows(benchmark, fitting, Split.FITTING)
    selection_rows, selection_groups = (
        ([], set()) if selection is None else _rows(benchmark, selection, Split.SELECTION)
    )
    assert_disjoint(
        tuple(fit_groups), tuple(selection_groups), benchmark.splits.groups_in(Split.TEST)
    )
    if len(policy.methods) > 1 and selection is None:
        raise CalibrationError("method selection requires an independent selection split")
    schema = fit_rows[0][2]
    if selection_rows and selection_rows[0][2] != schema:
        raise CalibrationError("fitting and selection target schemas differ")
    _validate_fitting_policy(schema, context, policy, (*fit_rows, *selection_rows))
    candidates = []
    for method in policy.methods:
        artifact = _fit_candidate(method, fit_rows, schema, context, temperature_policy)
        loss = _selection_loss(artifact, selection_rows, schema, context, policy.metric)
        candidates.append((loss, artifact))
    winner = min(candidates, key=lambda item: item[0])[1]
    return replace(
        winner,
        fit_fingerprint=fitting.fingerprint,
        selection_fingerprint=None if selection is None else selection.fingerprint,
        metadata={
            **winner.metadata,
            "benchmark_fingerprint": benchmark.fingerprint,
            "reference_schema": schema.document(),
            "fit_groups": sorted(fit_groups),
            "selection_groups": sorted(selection_groups),
            "selection_policy": {
                "methods": [method.value for method in policy.methods],
                "metric": policy.metric,
            },
            "held_out_test_groups": list(benchmark.splits.groups_in(Split.TEST)),
            "temperature_policy": temperature_policy.document()
            if CorrectionMethod.TEMPERATURE in policy.methods
            else None,
        },
    )


def _validate_fitting_policy(
    schema: ReferenceSchema,
    context: CorrectionContext,
    policy: SelectionPolicy,
    rows: Sequence[_FittingRow],
) -> None:
    schema_fingerprint = canonical_hash(schema.document())
    if context.target != schema_fingerprint:
        raise CalibrationError(
            "typed fitting context.target must be the reference schema fingerprint"
        )
    if schema.kind is ReferenceKind.NUMERIC and policy.metric != "mae":
        raise CalibrationError("numeric selection requires MAE on the declared numeric scale")
    if schema.kind is not ReferenceKind.NUMERIC and policy.metric != "brier":
        raise CalibrationError("categorical selection requires Brier scoring")

    if policy.metric == "brier" and CorrectionMethod.IDENTITY in policy.methods:
        if any(
            not isinstance(score, tuple) and not 0 <= score <= 1 for score, _ref, _schema in rows
        ):
            raise CalibrationError(
                "identity probability baseline requires probabilities within [0, 1]"
            )


def _fit_candidate(
    method: CorrectionMethod,
    fit_rows: Sequence[_FittingRow],
    schema: ReferenceSchema,
    context: CorrectionContext,
    temperature: TemperatureFitOptions,
) -> CalibrationArtifact:
    if method is CorrectionMethod.IDENTITY:
        artifact = identity_artifact(context)
    elif method is CorrectionMethod.TEMPERATURE:
        observations = []
        for score, reference, _schema in fit_rows:
            if not isinstance(score, tuple) or len(score) != len(schema.classes):
                raise CalibrationError("temperature inputs must match the declared class order")
            observations.append((score, schema.classes.index(reference.label or "")))
        artifact = fit_temperature(
            observations, context, logit_clip=temperature.logit_clip, bounds=temperature.bounds
        )
    elif method is CorrectionMethod.MONOTONE:
        if schema.kind is not ReferenceKind.NUMERIC:
            raise CalibrationError("monotone correction requires a numeric reference scale")
        observations_numeric = []
        for score, reference, _schema in fit_rows:
            if isinstance(score, tuple) or reference.score is None:
                raise CalibrationError("monotone inputs must be scalar numeric observations")
            assert schema.numeric_scale is not None
            if not float(schema.numeric_scale[0]) <= score <= float(schema.numeric_scale[1]):
                raise CalibrationError("numeric score falls outside the declared scale")
            observations_numeric.append((score, float(reference.score)))
        artifact = fit_monotone(observations_numeric, context)
    else:
        if len(schema.classes) != 2:
            raise CalibrationError("scalar probability correction requires a binary target")
        observations_binary = []
        for score, reference, _schema in fit_rows:
            if isinstance(score, tuple):
                raise CalibrationError("binary correction requires scalar inputs")
            observations_binary.append((score, int(reference.label == schema.classes[1])))
        fitter = fit_sigmoid if method is CorrectionMethod.SIGMOID else fit_isotonic
        artifact = fitter(observations_binary, context)
    return artifact


def _selection_loss(
    artifact: CalibrationArtifact,
    rows: Sequence[_FittingRow],
    schema: ReferenceSchema,
    context: CorrectionContext,
    metric: str,
) -> float:
    loss = 0.0
    for score, reference, _schema in rows:
        if isinstance(score, tuple):
            predicted = apply_distribution(artifact, score, context)
            target = schema.classes.index(reference.label or "")
            loss += multiclass_squared_error(predicted, target)
        else:
            predicted_scalar = apply_scalar(artifact, score, context)
            target_scalar = (
                float(reference.score)
                if reference.score is not None
                else float(reference.label == schema.classes[1])
            )
            loss += (
                abs(predicted_scalar - target_scalar)
                if metric == "mae"
                else binary_squared_error(predicted_scalar, target_scalar)
            )
    if not math.isfinite(loss):
        raise CalibrationError("non-finite selection score")
    return loss
