
from __future__ import annotations

from decimal import Decimal

from lmpool.decision import (
    BooleanAnswer,
    BooleanQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionCall,
    DecisionResult,
    ScoreAnswer,
    ScoreQuestion,
)
from lmpool.errors import ConfigurationError
from lmpool.serialization import json_value

from .backend import ScriptedBackend


def decision_document(call: DecisionCall) -> dict[str, object]:
    return {
        "state": call.state,
        "questions": [
            {
                "kind": (
                    "boolean"
                    if isinstance(question, BooleanQuestion)
                    else "choice"
                    if isinstance(question, ChoiceQuestion)
                    else "score"
                ),
                "value": json_value(question),
            }
            for question in call.questions
        ],
    }


class ScriptedDecisionBackend:
    def __init__(self, model: str | None = None) -> None:
        self.model = model
        self.backend = ScriptedBackend()

    async def decide(self, call: DecisionCall) -> DecisionResult:
        if self.model is not None and call.model is not None and call.model != self.model:
            raise ConfigurationError(
                f"scripted decision backend is pinned to {self.model!r} but the pool "
                f"dispatched {call.model!r}"
            )
        model = call.model or self.model
        if model is None:
            raise ConfigurationError(
                "scripted decisions require a pinned model: dispatch through a pool "
                "whose model is a scenario pin, set DecisionCall.model, or construct "
                "ScriptedDecisionBackend(pin)"
            )
        _, _, case, receipt = await self.backend.resolve(model, decision_document(call), "decide")
        outputs = case.extra.get("answers", {})
        answers = {}
        for question in call.questions:
            value = outputs[question.question_id]
            if isinstance(question, BooleanQuestion):
                answers[question.question_id] = BooleanAnswer(value["probability_true"])
            elif isinstance(question, ChoiceQuestion):
                answers[question.question_id] = ChoiceAnswer(
                    value["choice"], value.get("distribution")
                )
            elif isinstance(question, ScoreQuestion):
                answers[question.question_id] = ScoreAnswer(value["level"])
        return DecisionResult(answers, case.model_name, case.usage, Decimal(0), 0, receipt)

    async def aclose(self) -> None:
        await self.backend.aclose()
