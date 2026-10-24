
from __future__ import annotations

from collections.abc import Sequence

from lmpool.contracts import ProviderCall
from lmpool.errors import BackendError, FailureKind
from lmpool.request import Message
from lmpool.structured import to_openai_response_format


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
    return payload


def _normalize_messages(messages: Sequence[Message]) -> list[dict[str, str]]:
    return [{"role": str(message.role), "content": str(message.content)} for message in messages]
