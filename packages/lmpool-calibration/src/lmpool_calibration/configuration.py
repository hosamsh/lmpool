
from __future__ import annotations

from typing import Any

from lmpool.configuration_descriptors import ConfigurationDescriptor

from .corrections import CorrectionContext
from .evaluation_spec import EvaluationSpec
from .fit_options import TemperatureFitOptions
from .fitting import SelectionPolicy
from .probability import ProbabilityEvalSpec
from .reference_evaluation import ReferenceEvaluationSpec
from .regression import RegressionPolicy


def configuration_descriptors() -> tuple[ConfigurationDescriptor[Any], ...]:
    return tuple(
        ConfigurationDescriptor(
            name=f"calibration.{name}",
            owner="lmpool-calibration",
            version=1,
            schema=owner.schema(),
            load=owner.from_mapping,
            dump=owner.document,
        )
        for name, owner in (
            ("evaluation", EvaluationSpec),
            ("probability", ProbabilityEvalSpec),
            ("fit_context", CorrectionContext),
            ("selection", SelectionPolicy),
            ("temperature", TemperatureFitOptions),
            ("reference_evaluation", ReferenceEvaluationSpec),
            ("regression", RegressionPolicy),
        )
    )
