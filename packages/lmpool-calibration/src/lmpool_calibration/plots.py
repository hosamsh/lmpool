
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .errors import CalibrationError
from .probability import ReliabilityBin


def _require_matplotlib() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as pyplot
    except ModuleNotFoundError as exc:
        raise CalibrationError(
            "reliability diagrams require the plots extra; install "
            "'lmpool-calibration[plots]'"
        ) from exc
    return pyplot


def reliability_diagram(
    bins: Sequence[ReliabilityBin], path: str, *, title: str = "Reliability diagram"
) -> str:
    if any(not isinstance(bin_, ReliabilityBin) for bin_ in bins):
        raise CalibrationError("reliability_diagram requires ReliabilityBin values")
    pyplot = _require_matplotlib()
    centers = [(bin_.lower + bin_.upper) / 2 for bin_ in bins]
    observed = [
        bin_.observed_frequency if bin_.observed_frequency is not None else 0.0 for bin_ in bins
    ]
    figure, axis = pyplot.subplots()
    axis.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect calibration")
    axis.bar(centers, observed, width=1.0 / max(len(bins), 1), edgecolor="black", alpha=0.7)
    axis.set_xlabel("mean predicted confidence")
    axis.set_ylabel("observed frequency")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title(title)
    axis.legend()
    figure.savefig(path)
    pyplot.close(figure)
    return path


__all__ = ["reliability_diagram"]
