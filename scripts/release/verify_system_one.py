from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
from typing import Any

from lmpool import (
    BackendError,
    BooleanAnswer,
    BooleanQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionCall,
    ScoreAnswer,
    ScoreQuestion,
    Usage,
)
from lmpool.errors import FailureKind
from lmpool.providers import discovered_providers
from lmpool_providers.system_one import SystemOneBackend


def request() -> DecisionCall:
    return DecisionCall(
        state="I was charged twice. Please fix this ASAP.",
        questions=(
            BooleanQuestion("billing", "Is this about billing?"),
            ChoiceQuestion("tone", "What is the tone?", options=("calm", "frustrated")),
            ScoreQuestion("urgency", "How urgent is it?", levels=("can wait", "today")),
        ),
        model="offline-model",
    )


async def verify(*, missing_extra: bool) -> None:
    registry = discovered_providers()
    adapter = registry.require_capability("system_one", capability="decisions")
    assert not {"typesafe", "microsoft_decision"} & set(registry.names())
    assert not adapter.capabilities.online_completion
    if missing_extra:
        assert importlib.util.find_spec("httpx") is None
        backend = adapter.backend_factory()
        assert isinstance(backend, SystemOneBackend)
        try:
            await backend.decide(request())
        except BackendError as error:
            assert error.classification is FailureKind.STRUCTURAL
            assert "lmpool-providers[system-one]" in str(error)
        else:
            raise AssertionError("missing HTTP extra must produce an explicit install error")
        finally:
            await backend.aclose()
        return

    import httpx

    for endpoint in (
        "https://api.typesafe.ai/v1/systemone",
        "https://offline.example/providers/microsoft/v1/systemone",
        "https://offline.example/custom/api/decide",
        "http://localhost:8000/prefix/v2/infer",
    ):
        sent: list[dict[str, Any]] = []

        def handle(
            http_request: httpx.Request,
            *,
            target: str = endpoint,
            captured: list[dict[str, Any]] = sent,
        ) -> httpx.Response:
            assert str(http_request.url) == target
            captured.append(json.loads(http_request.content))
            return httpx.Response(
                200,
                json={
                    "model": "actual-offline-model",
                    "usage": {"input_tokens": 120, "output_tokens": 8},
                    "answers": {
                        "billing": {"type": "noul", "noul": 0.93},
                        "tone": {
                            "type": "choice", "choice": "frustrated", "confidence": 0.9,
                            "probabilities": {"calm": 0.1, "frustrated": 0.9},
                        },
                        "urgency": {
                            "type": "score", "score": 0.8, "confidence": 0.75,
                            "legend": {"0": "can wait", "1": "today"},
                            "probabilities": {"0": 0.2, "1": 0.8},
                        },
                    },
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            backend = SystemOneBackend(client=client, endpoint=endpoint)
            result = await backend.decide(request())
            await backend.aclose()
            assert not client.is_closed
        assert len(sent) == 1
        assert sent[0]["state"] == request().state
        assert sent[0]["model"] == "offline-model"
        assert result.answers["billing"] == BooleanAnswer(probability_true=0.93)
        assert result.answers["tone"] == ChoiceAnswer(
            choice="frustrated", distribution={"calm": 0.1, "frustrated": 0.9}
        )
        assert result.answers["urgency"] == ScoreAnswer(level="today")
        assert result.model_name == "actual-offline-model"
        assert result.usage == Usage(input_tokens=120, output_tokens=8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--missing-extra", action="store_true")
    args = parser.parse_args()
    asyncio.run(verify(missing_extra=args.missing_extra))


if __name__ == "__main__":
    main()
