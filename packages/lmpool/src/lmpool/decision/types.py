
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol, runtime_checkable

from lmpool.response import Usage

__all__ = [
    "BooleanAnswer",
    "BooleanQuestion",
    "ChoiceAnswer",
    "ChoiceQuestion",
    "DecisionAnswer",
    "DecisionBackend",
    "DecisionCall",
    "DecisionQuestion",
    "DecisionResult",
    "ScoreAnswer",
    "ScoreQuestion",
]


@dataclass(frozen=True, slots=True)
class BooleanQuestion:
    question_id: str
    instructions: str


@dataclass(frozen=True, slots=True)
class ChoiceQuestion:
    question_id: str
    instructions: str
    options: tuple[str, ...]

    def __post_init__(self) -> None:
        options = tuple(self.options)
        if len(options) < 2 or len(set(options)) != len(options):
            raise ValueError(f"choice question {self.question_id!r} needs >=2 unique options")
        object.__setattr__(self, "options", options)


@dataclass(frozen=True, slots=True)
class ScoreQuestion:
    question_id: str
    instructions: str
    levels: tuple[str, ...]

    def __post_init__(self) -> None:
        levels = tuple(self.levels)
        if len(levels) < 2 or len(set(levels)) != len(levels):
            raise ValueError(f"score question {self.question_id!r} needs >=2 unique levels")
        object.__setattr__(self, "levels", levels)


DecisionQuestion = BooleanQuestion | ChoiceQuestion | ScoreQuestion


@dataclass(frozen=True, slots=True)
class BooleanAnswer:
    probability_true: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.probability_true <= 1.0:
            raise ValueError("probability_true must be within [0, 1]")


@dataclass(frozen=True, slots=True)
class ChoiceAnswer:
    choice: str
    distribution: Mapping[str, float] | None = None


@dataclass(frozen=True, slots=True)
class ScoreAnswer:
    level: str


DecisionAnswer = BooleanAnswer | ChoiceAnswer | ScoreAnswer


@dataclass(frozen=True, slots=True)
class DecisionCall:
    state: str
    questions: tuple[DecisionQuestion, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    model: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.state, str) or not self.state:
            raise ValueError("decision state must be a non-empty string")
        if self.model is not None and (not isinstance(self.model, str) or not self.model):
            raise ValueError("decision model must be a non-empty string when set")
        questions = tuple(self.questions)
        if not questions:
            raise ValueError("a decision call needs at least one question")
        seen: set[str] = set()
        for question in questions:
            question_id = question.question_id
            if not isinstance(question_id, str) or not question_id:
                raise ValueError("question ids must be non-empty strings")
            if not isinstance(question.instructions, str) or not question.instructions:
                raise ValueError(f"question {question_id!r} needs non-empty instructions")
            if question_id in seen:
                raise ValueError(f"duplicate question id: {question_id!r}")
            seen.add(question_id)
        object.__setattr__(self, "questions", questions)


@dataclass(frozen=True, slots=True)
class DecisionResult:
    answers: Mapping[str, DecisionAnswer]
    model_name: str
    usage: Usage
    cost: Decimal
    latency: float
    raw_metadata: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class DecisionBackend(Protocol):
    async def decide(self, call: DecisionCall) -> DecisionResult: ...
