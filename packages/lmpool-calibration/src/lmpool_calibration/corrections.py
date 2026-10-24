
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import pairwise
from typing import Any, Self, cast

from lmpool.serialization import canonical_hash, json_value
from lmpool.validation import freeze_mapping, optional_string, required_string

from ._configuration import _owned, configuration_schema
from .errors import CalibrationError
from .fit_options import DEFAULT_TEMPERATURE_FIT_OPTIONS, TemperatureFitOptions
from .parsing import _extra, _mapping
from .schema import ReferenceSchema

IMPLEMENTATION_VERSION = "pure-python-1"
DEFAULT_SUM_TOLERANCE = 1e-6


def _req(value: object, path: str) -> str:
    return required_string(value, path, error_cls=CalibrationError)


def _opt(value: object, path: str) -> str | None:
    return optional_string(value, path, error_cls=CalibrationError)


class CorrectionMethod(StrEnum):
    IDENTITY = "identity"
    SIGMOID = "sigmoid"
    ISOTONIC = "isotonic"
    TEMPERATURE = "temperature"
    MONOTONE = "monotone"


@dataclass(frozen=True, slots=True)
class CorrectionContext:
    target: str
    score_source: str
    aggregation: str = "per_ballot"
    protocol: str | None = None
    model: str | None = None
    numerical_policy: str = "none"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_schema(
        cls,
        schema: ReferenceSchema,
        *,
        score_source: str,
        aggregation: str = "per_ballot",
        protocol: str | None = None,
        model: str | None = None,
        numerical_policy: str = "none",
        metadata: Mapping[str, Any] | None = None,
    ) -> Self:
        if not isinstance(schema, ReferenceSchema):
            raise CalibrationError("correction context requires a ReferenceSchema")
        return cls(
            target=canonical_hash(schema.document()),
            score_source=score_source,
            aggregation=aggregation,
            protocol=protocol,
            model=model,
            numerical_policy=numerical_policy,
            metadata={} if metadata is None else metadata,
        )

    @classmethod
    def from_mapping(cls, value: object) -> Self:
        data = _owned(value, cls)
        if not {"target", "score_source"} <= data.keys():
            raise CalibrationError("correction context requires target and score_source")
        return cls(**data)

    @classmethod
    def schema(cls) -> dict[str, Any]:
        string = {"type": "string", "minLength": 1}
        nullable_string = {"type": ["string", "null"], "minLength": 1}
        return configuration_schema(
            cls,
            {
                "target": string,
                "score_source": string,
                "aggregation": string,
                "protocol": nullable_string,
                "model": nullable_string,
                "numerical_policy": string,
                "metadata": {"type": "object"},
            },
        )

    def __post_init__(self) -> None:
        _req(self.target, "context.target")
        _req(self.score_source, "context.score_source")
        _req(self.aggregation, "context.aggregation")
        _req(self.numerical_policy, "context.numerical_policy")
        _opt(self.protocol, "context.protocol")
        _opt(self.model, "context.model")
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "context.metadata", error_cls=CalibrationError),
        )

    @property
    def model_certified(self) -> bool:
        return self.model is not None

    def document(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "score_source": self.score_source,
            "aggregation": self.aggregation,
            "protocol": self.protocol,
            "model": self.model,
            "numerical_policy": self.numerical_policy,
            "metadata": json_value(self.metadata),
        }

    @property
    def identity(self) -> str:
        return canonical_hash(self.document())


@dataclass(frozen=True, slots=True)
class CalibrationArtifact:
    method: CorrectionMethod
    parameters: Mapping[str, Any]
    context: CorrectionContext
    fit_fingerprint: str
    selection_fingerprint: str | None = None
    implementation_version: str = IMPLEMENTATION_VERSION
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.method, CorrectionMethod):
            raise CalibrationError("artifact.method must be a CorrectionMethod")
        if not isinstance(self.context, CorrectionContext):
            raise CalibrationError("artifact.context must be a CorrectionContext")
        _req(self.fit_fingerprint, "artifact.fit_fingerprint")
        _opt(self.selection_fingerprint, "artifact.selection_fingerprint")
        _req(self.implementation_version, "artifact.implementation_version")
        object.__setattr__(
            self,
            "parameters",
            freeze_mapping(self.parameters, "artifact.parameters", error_cls=CalibrationError),
        )
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "artifact.metadata", error_cls=CalibrationError),
        )
        self._validate_parameters()

    def _validate_parameters(self) -> None:
        def number(key: str) -> float:
            value = self.parameters.get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise CalibrationError(f"artifact parameter {key} must be finite")
            return float(value)

        if self.method is CorrectionMethod.SIGMOID:
            number("a")
            number("b")
        elif self.method is CorrectionMethod.TEMPERATURE:
            if number("temperature") <= 0 or not 0 <= number("logit_clip") < 0.5:
                raise CalibrationError("invalid temperature artifact parameters")
            classes = self.parameters.get("classes")
            if isinstance(classes, bool) or not isinstance(classes, int) or classes < 2:
                raise CalibrationError("temperature artifact requires at least two classes")
        elif self.method in {CorrectionMethod.ISOTONIC, CorrectionMethod.MONOTONE}:
            xs, ys = self.parameters.get("x"), self.parameters.get("y")
            if (
                not isinstance(xs, Sequence)
                or not isinstance(ys, Sequence)
                or len(xs) < 2
                or len(xs) != len(ys)
            ):
                raise CalibrationError("monotone artifact requires equal-length numeric knots")
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in (*xs, *ys)
            ):
                raise CalibrationError("artifact knots must be finite numbers")
            xs = cast(Sequence[float], xs)
            ys = cast(Sequence[float], ys)
            if any(a >= b for a, b in pairwise(xs)) or any(a > b for a, b in pairwise(ys)):
                raise CalibrationError("artifact knots must be ordered and monotone")
            if self.method is CorrectionMethod.ISOTONIC and any(
                not 0 <= value <= 1 for value in (*xs, *ys)
            ):
                raise CalibrationError("isotonic knots must be probabilities")

    def _identity_document(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "method": self.method.value,
            "parameters": json_value(self.parameters),
            "context": self.context.document(),
            "fit_fingerprint": self.fit_fingerprint,
            "selection_fingerprint": self.selection_fingerprint,
            "implementation_version": self.implementation_version,
            "metadata": json_value(self.metadata),
        }

    @property
    def fingerprint(self) -> str:
        return canonical_hash(self._identity_document())

    def document(self) -> dict[str, Any]:
        return {**self._identity_document(), "fingerprint": self.fingerprint}


def parse_correction_context(context_raw: Mapping[str, Any]) -> CorrectionContext:
    if not isinstance(context_raw, Mapping):
        raise CalibrationError("application context must be a mapping")
    return CorrectionContext(
        target=_req(context_raw.get("target"), "context.target"),
        score_source=_req(context_raw.get("score_source"), "context.score_source"),
        aggregation=context_raw.get("aggregation", "per_ballot"),
        protocol=_opt(context_raw.get("protocol"), "context.protocol"),
        model=_opt(context_raw.get("model"), "context.model"),
        numerical_policy=context_raw.get("numerical_policy", "none"),
        metadata=_extra(
            context_raw,
            {
                "target",
                "score_source",
                "aggregation",
                "protocol",
                "model",
                "numerical_policy",
                "metadata",
            },
            _mapping(context_raw.get("metadata", {}), "context.metadata"),
        ),
    )


def parse_artifact(document: Mapping[str, Any]) -> CalibrationArtifact:
    if not isinstance(document, Mapping):
        raise CalibrationError("artifact document must be a mapping")
    try:
        method = CorrectionMethod(document.get("method"))
    except (ValueError, TypeError) as exc:
        raise CalibrationError("artifact.method is not a known correction method") from exc
    version = document.get("schema_version", 1)
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise CalibrationError("unsupported artifact schema version")
    context_raw = document.get("context")
    if not isinstance(context_raw, Mapping):
        raise CalibrationError("artifact.context must be a mapping")
    context = parse_correction_context(context_raw)
    parameters = document.get("parameters", {})
    if not isinstance(parameters, Mapping):
        raise CalibrationError("artifact.parameters must be a mapping")
    artifact = CalibrationArtifact(
        method=method,
        parameters=parameters,
        context=context,
        fit_fingerprint=_req(document.get("fit_fingerprint"), "artifact.fit_fingerprint"),
        selection_fingerprint=_opt(
            document.get("selection_fingerprint"), "artifact.selection_fingerprint"
        ),
        implementation_version=document.get("implementation_version", IMPLEMENTATION_VERSION),
        metadata=_extra(
            document,
            {
                "schema_version",
                "method",
                "parameters",
                "context",
                "fit_fingerprint",
                "selection_fingerprint",
                "implementation_version",
                "fingerprint",
                "metadata",
            },
            _mapping(document.get("metadata", {}), "artifact.metadata"),
        ),
    )
    stored = document.get("fingerprint")
    if stored is not None and stored != artifact.fingerprint:
        raise CalibrationError("artifact fingerprint does not match its contents")
    return artifact




def assert_disjoint(*groups: Sequence[str]) -> None:
    seen: set[str] = set()
    for group in groups:
        current = set(group)
        overlap = seen & current
        if overlap:
            raise CalibrationError(f"splits are not disjoint: {sorted(overlap)}")
        seen |= current


def _fingerprint(rows: Sequence[Any]) -> str:
    return canonical_hash(json_value(list(rows)))




def _pava(xs: Sequence[float], ys: Sequence[float], weights: Sequence[float]) -> list[float]:
    values: list[float] = []
    accumulated: list[float] = []
    counts: list[int] = []
    for y, weight in zip(ys, weights, strict=True):
        value = y
        total = weight
        count = 1
        while values and values[-1] > value:
            prior_value = values.pop()
            prior_weight = accumulated.pop()
            prior_count = counts.pop()
            value = (prior_value * prior_weight + value * total) / (prior_weight + total)
            total = prior_weight + total
            count = prior_count + count
        values.append(value)
        accumulated.append(total)
        counts.append(count)
    fitted: list[float] = []
    for value, count in zip(values, counts, strict=True):
        fitted.extend([value] * count)
    return fitted


def _monotone_knots(points: Sequence[tuple[float, float]]) -> tuple[list[float], list[float]]:
    if len(points) < 2:
        raise CalibrationError("a monotone fit needs at least two observations")
    merged: dict[float, list[float]] = {}
    for x, y in points:
        merged.setdefault(float(x), []).append(float(y))
    xs = sorted(merged)
    if len(xs) < 2:
        raise CalibrationError("a monotone fit needs at least two distinct inputs")
    ys = [sum(merged[x]) / len(merged[x]) for x in xs]
    weights = [float(len(merged[x])) for x in xs]
    fitted = _pava(xs, ys, weights)
    return xs, fitted


def _interpolate(value: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    if value <= xs[0]:
        return ys[0]
    if value >= xs[-1]:
        return ys[-1]
    low, high = 0, len(xs) - 1
    while high - low > 1:
        mid = (low + high) // 2
        if xs[mid] <= value:
            low = mid
        else:
            high = mid
    span = xs[high] - xs[low]
    if span == 0:
        return ys[low]
    ratio = (value - xs[low]) / span
    if not math.isfinite(span):
        ratio = (value * 0.5 - xs[low] * 0.5) / (xs[high] * 0.5 - xs[low] * 0.5)
    return (1.0 - ratio) * ys[low] + ratio * ys[high]


def _platt(scores: Sequence[float], outcomes: Sequence[int]) -> tuple[float, float]:
    prior1 = sum(1 for outcome in outcomes if outcome == 1)
    prior0 = len(outcomes) - prior1
    hi = (prior1 + 1.0) / (prior1 + 2.0)
    lo = 1.0 / (prior0 + 2.0)
    targets = [hi if outcome == 1 else lo for outcome in outcomes]
    a = 0.0
    b = math.log((prior0 + 1.0) / (prior1 + 1.0))

    def objective(coef_a: float, coef_b: float) -> float:
        total = 0.0
        for score, target in zip(scores, targets, strict=True):
            value = score * coef_a + coef_b
            if value >= 0:
                total += target * value + math.log1p(math.exp(-value))
            else:
                total += (target - 1.0) * value + math.log1p(math.exp(value))
        return total

    objective_value = objective(a, b)
    for _ in range(128):
        h11 = h22 = 1e-12
        h21 = grad_a = grad_b = 0.0
        for score, target in zip(scores, targets, strict=True):
            value = score * a + b
            if value >= 0:
                exp_term = math.exp(-value)
                prob = exp_term / (1.0 + exp_term)
            else:
                exp_term = math.exp(value)
                prob = 1.0 / (1.0 + exp_term)
            weight = prob * (1.0 - prob)
            h11 += score * score * weight
            h22 += weight
            h21 += score * weight
            residual = target - prob
            grad_a += score * residual
            grad_b += residual
        if abs(grad_a) < 1e-7 and abs(grad_b) < 1e-7:
            break
        determinant = h11 * h22 - h21 * h21
        if determinant == 0:
            break
        step_a = -(h22 * grad_a - h21 * grad_b) / determinant
        step_b = -(-h21 * grad_a + h11 * grad_b) / determinant
        gradient_dot = grad_a * step_a + grad_b * step_b
        step = 1.0
        while step >= 1e-10:
            new_a = a + step * step_a
            new_b = b + step * step_b
            new_value = objective(new_a, new_b)
            if new_value < objective_value + 1e-4 * step * gradient_dot:
                a, b, objective_value = new_a, new_b, new_value
                break
            step /= 2.0
        else:
            break
    return a, b


def _softmax(logits: Sequence[float]) -> list[float]:
    ceiling = max(logits)
    exponentials = [math.exp(value - ceiling) for value in logits]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def _negative_log_likelihood(
    logit_rows: Sequence[Sequence[float]], targets: Sequence[int], temperature: float
) -> float:
    total = 0.0
    for logits, target in zip(logit_rows, targets, strict=True):
        scaled = [value / temperature for value in logits]
        total += -math.log(_softmax(scaled)[target])
    return total


def _fit_temperature(
    logit_rows: Sequence[Sequence[float]], targets: Sequence[int], bounds: tuple[float, float]
) -> float:
    low, high = math.log(bounds[0]), math.log(bounds[1])
    golden = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(100):
        left = high - golden * (high - low)
        right = low + golden * (high - low)
        if _negative_log_likelihood(logit_rows, targets, math.exp(left)) < _negative_log_likelihood(
            logit_rows, targets, math.exp(right)
        ):
            high = right
        else:
            low = left
    return math.exp((low + high) / 2.0)




def identity_artifact(context: CorrectionContext) -> CalibrationArtifact:
    return CalibrationArtifact(
        method=CorrectionMethod.IDENTITY,
        parameters={},
        context=context,
        fit_fingerprint=canonical_hash("identity"),
    )


def fit_sigmoid(
    observations: Sequence[tuple[float, int]],
    context: CorrectionContext,
    *,
    selection_fingerprint: str | None = None,
) -> CalibrationArtifact:
    scores = [float(score) for score, _ in observations]
    if any(not math.isfinite(score) for score in scores):
        raise CalibrationError("fit scores must be finite")
    outcomes = [outcome for _, outcome in observations]
    _require_binary(outcomes)
    if len(set(scores)) < 2:
        raise CalibrationError("sigmoid calibration needs at least two distinct scores")
    a, b = _platt(scores, outcomes)
    return CalibrationArtifact(
        method=CorrectionMethod.SIGMOID,
        parameters={"a": a, "b": b},
        context=context,
        fit_fingerprint=_fingerprint(observations),
        selection_fingerprint=selection_fingerprint,
    )


def fit_isotonic(
    observations: Sequence[tuple[float, int]],
    context: CorrectionContext,
    *,
    selection_fingerprint: str | None = None,
) -> CalibrationArtifact:
    probabilities = [float(probability) for probability, _ in observations]
    outcomes = [outcome for _, outcome in observations]
    _require_binary(outcomes)
    for probability in probabilities:
        if not 0.0 <= probability <= 1.0 or not math.isfinite(probability):
            raise CalibrationError("isotonic inputs must be probabilities in [0, 1]")
    xs, ys = _monotone_knots(list(zip(probabilities, outcomes, strict=True)))
    return CalibrationArtifact(
        method=CorrectionMethod.ISOTONIC,
        parameters={"x": xs, "y": ys},
        context=context,
        fit_fingerprint=_fingerprint(observations),
        selection_fingerprint=selection_fingerprint,
    )


def fit_temperature(
    observations: Sequence[tuple[Sequence[float], int]],
    context: CorrectionContext,
    *,
    logit_clip: float = DEFAULT_TEMPERATURE_FIT_OPTIONS.logit_clip,
    bounds: tuple[float, float] = DEFAULT_TEMPERATURE_FIT_OPTIONS.bounds,
    selection_fingerprint: str | None = None,
) -> CalibrationArtifact:
    policy = TemperatureFitOptions(logit_clip, bounds)
    rows: list[list[float]] = []
    targets: list[int] = []
    classes: int | None = None
    for distribution, target in observations:
        values = list(validate_distribution(distribution))
        if classes is None:
            classes = len(values)
        if len(values) != classes or classes < 2:
            raise CalibrationError("temperature scaling needs complete, equal-length distributions")
        for value in values:
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise CalibrationError("temperature inputs must be probabilities in [0, 1]")
        if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < classes:
            raise CalibrationError("temperature target index is out of range")
        if logit_clip == 0 and any(value == 0 for value in values):
            raise CalibrationError("zero probabilities require explicit positive logit clipping")
        rows.append([math.log(min(max(value, logit_clip), 1.0 - logit_clip)) for value in values])
        targets.append(int(target))
    if classes is None or len(rows) < 2:
        raise CalibrationError("temperature scaling needs at least two observations")
    temperature = _fit_temperature(rows, targets, policy.bounds)
    return CalibrationArtifact(
        method=CorrectionMethod.TEMPERATURE,
        parameters={"temperature": temperature, "logit_clip": logit_clip, "classes": classes},
        context=context,
        fit_fingerprint=canonical_hash(
            {
                "observations": [[list(d), t] for d, t in observations],
                "temperature_policy": policy.document(),
            }
        ),
        metadata={"temperature_policy": policy.document()},
        selection_fingerprint=selection_fingerprint,
    )


def fit_monotone(
    observations: Sequence[tuple[float, float]],
    context: CorrectionContext,
    *,
    selection_fingerprint: str | None = None,
) -> CalibrationArtifact:
    raw = [float(value) for value, _ in observations]
    if len(set(raw)) < 2:
        raise CalibrationError("monotone correction needs at least two distinct inputs")
    xs, ys = _monotone_knots([(float(value), float(target)) for value, target in observations])
    return CalibrationArtifact(
        method=CorrectionMethod.MONOTONE,
        parameters={"x": xs, "y": ys, "range": "clamp"},
        context=context,
        fit_fingerprint=_fingerprint(observations),
        selection_fingerprint=selection_fingerprint,
    )


def _require_binary(outcomes: Sequence[int]) -> None:
    if any(isinstance(outcome, bool) or not isinstance(outcome, int) for outcome in outcomes):
        raise CalibrationError("binary outcomes must be integers 0 or 1")
    unique = set(outcomes)
    if unique - {0, 1}:
        raise CalibrationError("outcomes must be 0 or 1")
    if len(unique) < 2:
        raise CalibrationError("a binary fit needs both outcome classes")




def _require_compatible(artifact: CalibrationArtifact, context: CorrectionContext) -> None:
    if artifact.implementation_version != IMPLEMENTATION_VERSION:
        raise CalibrationError("unsupported artifact implementation version")
    if not isinstance(context, CorrectionContext):
        raise CalibrationError("application requires a CorrectionContext")
    if context.identity != artifact.context.identity:
        raise CalibrationError("artifact is incompatible with the application context")


def apply_scalar(artifact: CalibrationArtifact, score: float, context: CorrectionContext) -> float:
    _require_compatible(artifact, context)
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise CalibrationError("score must be a finite number")
    if artifact.method is CorrectionMethod.IDENTITY:
        return float(score)
    if artifact.method is CorrectionMethod.SIGMOID:
        a = float(artifact.parameters["a"])
        b = float(artifact.parameters["b"])
        z = a * float(score) + b
        if z >= 0:
            exp_negative = math.exp(-z)
            return exp_negative / (1.0 + exp_negative)
        return 1.0 / (1.0 + math.exp(z))
    if artifact.method is CorrectionMethod.ISOTONIC and not 0 <= score <= 1:
        raise CalibrationError("isotonic application requires a probability within [0, 1]")
    if artifact.method in {CorrectionMethod.ISOTONIC, CorrectionMethod.MONOTONE}:
        xs = [float(value) for value in artifact.parameters["x"]]
        ys = [float(value) for value in artifact.parameters["y"]]
        return _interpolate(float(score), xs, ys)
    raise CalibrationError(f"{artifact.method.value} does not apply to a scalar score")


def validate_distribution(
    distribution: Sequence[float], *, sum_tolerance: float = DEFAULT_SUM_TOLERANCE
) -> tuple[float, ...]:
    if (
        isinstance(sum_tolerance, bool)
        or not isinstance(sum_tolerance, (int, float))
        or not math.isfinite(sum_tolerance)
        or sum_tolerance < 0
    ):
        raise CalibrationError("sum_tolerance must be a finite non-negative number")
    if isinstance(distribution, (str, bytes)) or len(distribution) < 2:
        raise CalibrationError("a distribution needs at least two classes")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float)) for value in distribution
    ):
        raise CalibrationError("probabilities must be numbers")
    values = tuple(float(value) for value in distribution)
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise CalibrationError("probabilities must be finite within [0, 1]")
    if abs(sum(values) - 1.0) > sum_tolerance:
        raise CalibrationError(f"distribution must sum to 1 within {sum_tolerance:g}")
    return values


def apply_distribution(
    artifact: CalibrationArtifact, distribution: Sequence[float], context: CorrectionContext
) -> tuple[float, ...]:
    _require_compatible(artifact, context)
    values = list(validate_distribution(distribution))
    if artifact.method is CorrectionMethod.IDENTITY:
        return tuple(values)
    if artifact.method is CorrectionMethod.TEMPERATURE:
        classes = int(artifact.parameters["classes"])
        if len(values) != classes:
            raise CalibrationError("distribution length does not match the fitted class count")
        clip = float(artifact.parameters["logit_clip"])
        temperature = float(artifact.parameters["temperature"])
        clipped = [min(max(value, clip), 1.0 - clip) for value in values]
        logits = [math.log(value) if value > 0 else -math.inf for value in clipped]
        ceiling = max(logits)
        return tuple(_softmax([(value - ceiling) / temperature for value in logits]))
    raise CalibrationError(f"{artifact.method.value} does not apply to a distribution")


__all__ = [
    "IMPLEMENTATION_VERSION",
    "CalibrationArtifact",
    "CorrectionContext",
    "CorrectionMethod",
    "apply_distribution",
    "apply_scalar",
    "assert_disjoint",
    "fit_isotonic",
    "fit_monotone",
    "fit_sigmoid",
    "fit_temperature",
    "identity_artifact",
    "parse_artifact",
    "parse_correction_context",
]
