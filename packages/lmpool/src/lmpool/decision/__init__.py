
from typing import TYPE_CHECKING

from lmpool.decision.types import (
    BooleanAnswer,
    BooleanQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionBackend,
    DecisionCall,
    DecisionQuestion,
    DecisionResult,
    ScoreAnswer,
    ScoreQuestion,
)

__all__ = [
    "DECISION_OUTPUT_RESERVE_TOKENS",
    "BooleanAnswer",
    "BooleanQuestion",
    "ChoiceAnswer",
    "ChoiceQuestion",
    "DecisionAnswer",
    "DecisionBackend",
    "DecisionCall",
    "DecisionExecutor",
    "DecisionQuestion",
    "DecisionResult",
    "ScoreAnswer",
    "ScoreQuestion",
]


def __getattr__(name: str) -> object:
    if name == "DecisionExecutor":
        from lmpool.decision.execution import DecisionExecutor as value

        globals()[name] = value
        return value
    if name == "DECISION_OUTPUT_RESERVE_TOKENS":
        from lmpool.decision.execution import DECISION_OUTPUT_RESERVE_TOKENS as value

        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if TYPE_CHECKING:
    from lmpool.decision.execution import (
        DECISION_OUTPUT_RESERVE_TOKENS,
        DecisionExecutor,
    )
