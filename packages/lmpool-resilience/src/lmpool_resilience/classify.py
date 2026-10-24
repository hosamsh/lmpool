
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NoReturn

from lmpool_resilience.types import FailureKind

__all__ = [
    "FailureClassificationError",
    "build_classifier",
    "classify_by_attributes",
]

Classifier = Callable[[BaseException], FailureKind]

_MISSING = object()


class FailureClassificationError(Exception):
    pass


def _attr_classification(exc: BaseException) -> FailureKind | object:
    return getattr(exc, "classification", _MISSING)


def classify_by_attributes(exc: BaseException) -> FailureKind:
    verdict = _attr_classification(exc)
    if verdict is _MISSING:
        return FailureKind.TRANSIENT
    if not isinstance(verdict, FailureKind):
        _fail(exc, verdict)
    return verdict


def build_classifier(
    ladder: Sequence[tuple[type[BaseException], FailureKind]] = (),
) -> Classifier:
    def classify(exc: BaseException) -> FailureKind:
        for exc_type, kind in ladder:
            if isinstance(exc, exc_type):
                return kind
        verdict = _attr_classification(exc)
        if verdict is _MISSING:
            return FailureKind.TRANSIENT
        if not isinstance(verdict, FailureKind):
            _fail(exc, verdict)
        return verdict

    return classify


def _fail(exc: BaseException, verdict: object) -> NoReturn:
    raise FailureClassificationError(
        f"{type(exc).__name__} carries an invalid failure classification: {verdict!r}"
    )
