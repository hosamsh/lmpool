from __future__ import annotations

from collections.abc import Mapping, Sequence

from lmpool.contracts import ProviderCall
from lmpool.errors import BackendError, FailureKind
from lmpool.request import Message
from lmpool.request_options import clamp_reasoning_effort
from lmpool.structured import to_openai_response_format

OPENAI_REASONING_EFFORT_LEVELS: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
)


def resolve_openai_reasoning_effort(
    canonical: str | None, provider_options: Mapping[str, object]
) -> str | None:
    """Native pin wins; otherwise map the canonical level and clamp to supported levels."""
    pinned = provider_options.get("reasoning_effort")
    if isinstance(pinned, str):
        return pinned
    if canonical is None:
        return None
    supported = provider_options.get("supported_reasoning_efforts")
    return clamp_reasoning_effort(
        canonical,
        scale=OPENAI_REASONING_EFFORT_LEVELS,
        target="xhigh" if canonical == "max" else canonical,
        supported=(
            tuple(str(item) for item in supported)
            if isinstance(supported, Sequence) and not isinstance(supported, str)
            else None
        ),
    )


def normalize_openai_request(call: ProviderCall) -> dict[str, object]:
    messages = _normalize_messages(call.messages)
    content = call.content
    if content:
        messages.append({"role": "user", "content": content})
    if not messages:
        raise BackendError(
            "OpenAI request must contain at least one message.",
            classification=FailureKind.STRUCTURAL,
        )

    payload: dict[str, object] = {
        "model": call.model,
        "messages": messages,
    }
    if call.max_output_tokens is not None:
        payload["max_completion_tokens"] = call.max_output_tokens

    if call.response_format is not None:
        payload["response_format"] = to_openai_response_format(call.response_format)

    if call.temperature is not None:
        payload["temperature"] = call.temperature
    effort = resolve_openai_reasoning_effort(call.reasoning_effort, call.provider_options)
    if effort is not None:
        payload["reasoning_effort"] = effort
    return payload


def _normalize_messages(messages: Sequence[Message]) -> list[dict[str, str]]:
    return [{"role": str(message.role), "content": str(message.content)} for message in messages]
