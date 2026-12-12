from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlencode

from lmpool.contracts import ProviderCall
from lmpool.decision import BooleanAnswer, ChoiceAnswer, ScoreAnswer
from lmpool.documents import parse_json
from lmpool.errors import ConfigurationError
from lmpool.response import Usage
from lmpool.serialization import canonical_hash
from lmpool.structured import structured_spec_from_response_format
from lmpool.validation import freeze_mapping

from .faults import ScriptedFault

DEFAULT_FIXTURE_PACKAGE = "lmpool_llm_simulator"


def _fixture_package(value: str) -> str:
    if not value or any(not part.isidentifier() for part in value.split(".")):
        raise ConfigurationError(f"invalid fixture package: {value!r}")
    return value


def request_document(call: ProviderCall) -> dict[str, object]:
    spec = structured_spec_from_response_format(call.response_format)
    return {
        "messages": [{"role": item.role, "content": item.content} for item in call.messages],
        "content": call.content,
        "part_id": call.part_id,
        "chunk_index": call.chunk_index,
        "max_output_tokens": call.max_output_tokens,
        "temperature": call.temperature,
        **(
            {"reasoning_effort": call.reasoning_effort} if call.reasoning_effort is not None else {}
        ),
        "response_format": (
            None
            if spec is None
            else {"name": spec.name, "schema": spec.schema, "strict": spec.strict}
        ),
    }


def _mapping(value: object, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ConfigurationError(f"{path} must be an object with string keys")
    return cast(Mapping[str, Any], value)


def _text(value: object, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigurationError(f"{path} must be a non-empty string")
    return value


def _extras(value: Mapping[str, Any], known: frozenset[str]) -> Mapping[str, Any]:
    return freeze_mapping(
        {key: item for key, item in value.items() if key not in known},
        "fixture extensions",
        error_cls=ConfigurationError,
    )


def _count(value: object, path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ConfigurationError(f"{path} must be a non-negative integer")
    return value


@dataclass(frozen=True, slots=True)
class ScriptedCase:
    name: str
    request: Mapping[str, Any]
    request_fingerprint: str
    content: str
    usage: Usage
    usage_extra: Mapping[str, Any]
    model_name: str
    extra: Mapping[str, Any]

    def __post_init__(self) -> None:
        delay = self.extra.get("delay_seconds", 0)
        if (
            isinstance(delay, bool)
            or not isinstance(delay, (int, float))
            or not math.isfinite(delay)
            or delay < 0
        ):
            raise ConfigurationError("case.delay_seconds must be finite and non-negative")
        if "stream_chunks" in self.extra:
            chunks = self.extra["stream_chunks"]
            if (
                not isinstance(chunks, tuple)
                or not chunks
                or not all(isinstance(chunk, str) for chunk in chunks)
            ):
                raise ConfigurationError("case.stream_chunks must be a non-empty string array")
            if "".join(chunks) != self.content:
                raise ConfigurationError("case.stream_chunks must join to case.content")
            if "stream_fault_after" in self.extra:
                index = _count(self.extra["stream_fault_after"], "case.stream_fault_after")
                if index > len(chunks):
                    raise ConfigurationError("case.stream_fault_after exceeds chunk count")
        elif "stream_fault_after" in self.extra:
            raise ConfigurationError("case.stream_fault_after requires stream_chunks")
        if "faults" in self.extra:
            _ = self.faults
        if "answers" in self.extra:
            answers = _mapping(self.extra["answers"], "case.answers")
            questions = self.request.get("questions", ())
            expected: set[str] = set()
            for item in questions:
                question = _mapping(item, "case.request.questions[]")
                value = _mapping(question.get("value"), "question.value")
                identifier = _text(value.get("question_id"), "question.question_id")
                expected.add(identifier)
                answer = _mapping(answers.get(identifier), "case.answers[]")
                if question.get("kind") == "boolean":
                    BooleanAnswer(**answer)
                elif question.get("kind") == "choice":
                    ChoiceAnswer(**answer)
                elif question.get("kind") == "score":
                    ScoreAnswer(**answer)
                else:
                    raise ConfigurationError("case.answers references an unsupported question kind")
            if answers.keys() != expected:
                raise ConfigurationError("case.answers must match the declared question ids")

    @property
    def faults(self) -> tuple[ScriptedFault, ...]:
        values = self.extra.get("faults", ())
        if not isinstance(values, tuple):
            raise ConfigurationError("scripted case faults must be an array")
        return tuple(ScriptedFault.parse(value) for value in values)

    @classmethod
    def parse(cls, value: object) -> ScriptedCase:
        data = _mapping(value, "fixture case")
        request = freeze_mapping(
            _mapping(data.get("request"), "case.request"),
            "case.request",
            error_cls=ConfigurationError,
        )
        usage = _mapping(data.get("usage"), "case.usage")
        return cls(
            name=_text(data.get("name"), "case.name"),
            request=request,
            request_fingerprint=canonical_hash(request),
            content=_text(data.get("content"), "case.content"),
            usage=Usage(
                input_tokens=_count(usage.get("input_tokens"), "usage.input_tokens"),
                output_tokens=_count(usage.get("output_tokens"), "usage.output_tokens"),
                cached_input_tokens=_count(
                    usage.get("cached_input_tokens", 0), "usage.cached_input_tokens"
                ),
            ),
            usage_extra=_extras(
                usage, frozenset({"input_tokens", "output_tokens", "cached_input_tokens"})
            ),
            model_name=_text(data.get("model_name"), "case.model_name"),
            extra=_extras(data, frozenset({"name", "request", "content", "usage", "model_name"})),
        )


@dataclass(frozen=True, slots=True)
class ScriptedFixture:
    name: str
    fingerprint: str
    cases: tuple[ScriptedCase, ...]
    extra: Mapping[str, Any]

    def __post_init__(self) -> None:
        if "batch_pending_polls" in self.extra:
            _count(self.extra["batch_pending_polls"], "fixture.batch_pending_polls")

    @classmethod
    def load(cls, name: str, *, fixture_package: str = DEFAULT_FIXTURE_PACKAGE) -> ScriptedFixture:
        if re.fullmatch(r"[a-z][a-z0-9-]*-v[1-9][0-9]*", name) is None:
            raise ConfigurationError(f"invalid scripted scenario name: {name!r}")
        _fixture_package(fixture_package)
        try:
            resource = files(fixture_package).joinpath("fixtures", f"{name}.json")
            body = resource.read_bytes()
        except (FileNotFoundError, ModuleNotFoundError, TypeError) as exc:
            raise ConfigurationError(
                f"scripted scenario {name!r} is not installed in {fixture_package!r}"
            ) from exc
        data = _mapping(parse_json(body.decode("utf-8"), source=name), "fixture")
        if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
            raise ConfigurationError("scripted fixture schema_version must be 1")
        if data.get("name") != name:
            raise ConfigurationError(f"scripted fixture name does not match {name!r}")
        values = data.get("cases")
        if not isinstance(values, list) or not values:
            raise ConfigurationError("scripted fixture cases must be a non-empty array")
        cases = tuple(ScriptedCase.parse(item) for item in values)
        if len({item.request_fingerprint for item in cases}) != len(cases):
            raise ConfigurationError(f"scripted fixture {name!r} has ambiguous request matches")
        if len({item.name for item in cases}) != len(cases):
            raise ConfigurationError(f"scripted fixture {name!r} has duplicate case names")
        return cls(
            name=name,
            fingerprint=hashlib.sha256(body).hexdigest(),
            cases=cases,
            extra=_extras(data, frozenset({"schema_version", "name", "cases"})),
        )


@dataclass(frozen=True, slots=True)
class ScenarioSelection:
    name: str
    fingerprint: str
    state: Path | None = None
    scope: str = "default"
    fixture_package: str = DEFAULT_FIXTURE_PACKAGE

    @classmethod
    def parse(cls, model: str) -> ScenarioSelection:
        identity, separator, query = model.partition("?")
        match = re.fullmatch(r"([a-z][a-z0-9-]*-v[1-9][0-9]*)@sha256:([0-9a-f]{64})", identity)
        if match is None:
            raise ConfigurationError("scripted model must be SCENARIO_NAME@sha256:FIXTURE_SHA256")
        options = parse_qs(query, strict_parsing=True, keep_blank_values=True) if separator else {}
        if any(
            key not in {"state", "scope", "fixture_package"} or len(value) != 1
            for key, value in options.items()
        ):
            raise ConfigurationError(
                "scripted selection supports one state, scope and fixture package only"
            )
        path = Path(options["state"][0]) if "state" in options else None
        if path is not None and not path.is_absolute():
            raise ConfigurationError("scripted state path must be absolute")
        scope = options.get("scope", ["default"])[0]
        if not scope.strip():
            raise ConfigurationError("scripted state scope must be non-empty")
        package = _fixture_package(options.get("fixture_package", [DEFAULT_FIXTURE_PACKAGE])[0])
        return cls(*match.groups(), state=path, scope=scope, fixture_package=package)


def scenario_model(
    name: str,
    *,
    state: Path | None = None,
    scope: str = "default",
    fixture_package: str = DEFAULT_FIXTURE_PACKAGE,
) -> str:
    fixture = ScriptedFixture.load(name, fixture_package=fixture_package)
    identity = f"{fixture.name}@sha256:{fixture.fingerprint}"
    options = {}
    if fixture_package != DEFAULT_FIXTURE_PACKAGE:
        options["fixture_package"] = fixture_package
    if state is not None:
        options.update(state=str(state.resolve()), scope=scope)
    return identity + ("?" + urlencode(options) if options else "")
