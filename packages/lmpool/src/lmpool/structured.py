from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from types import MappingProxyType
from typing import Any, TypeAlias, cast

from .errors import InvalidRequestError, StructuredOutputError, UnsupportedSchemaFeatureError
from .telemetry import extract_reasoning_tokens, sanitize_finish_reason, sanitize_reasoning_tokens

_OPENAI_RESPONSE_FORMAT_TYPES: frozenset[str] = frozenset({"json_object", "json_schema", "text"})

ENFORCED_SCHEMA_KEYWORDS: frozenset[str] = frozenset(
    {"type", "enum", "properties", "required", "additionalProperties", "items"}
)

IGNORED_SCHEMA_KEYWORDS: frozenset[str] = frozenset(
    {"$schema", "$id", "title", "description", "default", "examples", "deprecated", "readOnly"}
)
_PRIMITIVE_SCHEMAS: Mapping[type[Any], Mapping[str, Any]] = MappingProxyType(
    {
        dict: MappingProxyType({"type": "object"}),
        list: MappingProxyType({"type": "array"}),
        str: MappingProxyType({"type": "string"}),
        int: MappingProxyType({"type": "integer"}),
        float: MappingProxyType({"type": "number"}),
        bool: MappingProxyType({"type": "boolean"}),
    }
)
_NAME_PATTERN = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass(frozen=True, slots=True)
class StructuredOutputSpec:
    name: str
    schema: Mapping[str, Any]
    strict: bool = True
    parser: type[Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise InvalidRequestError("structured output name must be a non-empty string")
        if not isinstance(self.schema, Mapping):
            raise InvalidRequestError("structured output schema must be a mapping")
        if not isinstance(self.strict, bool):
            raise InvalidRequestError("structured output strict must be a boolean")
        if self.parser is not None and not isinstance(self.parser, type):
            raise InvalidRequestError("structured output parser must be a type or None")
        _validate_mapping_keys(self.schema, "structured output schema")
        require_supported_schema(self.schema, "schema")
        object.__setattr__(self, "schema", _freeze_json(self.schema))


ResponseFormat: TypeAlias = type[Any] | StructuredOutputSpec | Mapping[str, Any]


def normalize_response_format(response_format: ResponseFormat) -> ResponseFormat:
    if isinstance(response_format, StructuredOutputSpec | type):
        return response_format
    if isinstance(response_format, Mapping):
        _validate_mapping_keys(response_format, "response_format")
        return cast(Mapping[str, Any], _freeze_json(response_format))
    raise InvalidRequestError(
        "response_format must be a type, StructuredOutputSpec, mapping, or None"
    )


def structured_spec_from_response_format(
    response_format: ResponseFormat | None,
) -> StructuredOutputSpec | None:
    if response_format is None:
        return None
    normalized = normalize_response_format(response_format)
    if isinstance(normalized, StructuredOutputSpec):
        return normalized
    if isinstance(normalized, Mapping):
        return _spec_from_mapping(cast(Mapping[str, Any], normalized))
    return _spec_from_type(normalized)


def structured_metadata_for_content(
    content: str,
    response_format: ResponseFormat | None,
) -> Mapping[str, Any] | None:
    spec = structured_spec_from_response_format(response_format)
    if spec is None:
        return None
    parsed_json = _parse_json_content(content)
    validation_errors = _validate_schema(parsed_json, spec.schema, "$")
    if validation_errors:
        raise StructuredOutputError(
            "structured output validation failed: " + "; ".join(validation_errors)
        )

    parsed = _parse_with_parser(
        content=content,
        parsed_json=parsed_json,
        parser=spec.parser,
    )
    try:
        jsonable = _to_jsonable(parsed)
    except RecursionError as exc:
        raise StructuredOutputError("structured output exceeds supported nesting") from exc
    return MappingProxyType(
        {
            "parsed": jsonable,
            "validation": MappingProxyType(
                {
                    "valid": True,
                    "errors": (),
                    "schema_name": spec.name,
                    "strict": spec.strict,
                }
            ),
        }
    )


def extract_finish_reason(raw_metadata: Mapping[str, Any] | None) -> str | None:
    if not isinstance(raw_metadata, Mapping):
        return None
    for key in ("finish_reason", "stop_reason"):
        sanitized = sanitize_finish_reason(raw_metadata.get(key))
        if sanitized is not None:
            return sanitized
    stream = raw_metadata.get("stream")
    if isinstance(stream, Mapping):
        sanitized = sanitize_finish_reason(stream.get("finish_reason"))
        if sanitized is not None:
            return sanitized
    choices = raw_metadata.get("choices")
    if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            sanitized = sanitize_finish_reason(first.get("finish_reason"))
            if sanitized is not None:
                return sanitized
    return None


def _has_model_refusal(raw_metadata: Mapping[str, Any] | None) -> bool:
    if not isinstance(raw_metadata, Mapping):
        return False
    choices = raw_metadata.get("choices")
    if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            message = first.get("message")
            if isinstance(message, Mapping) and message.get("refusal"):
                return True
    return False


def explain_structured_output_error(
    exc: StructuredOutputError,
    *,
    content: str,
    model_name: str | None = None,
    raw_metadata: Mapping[str, Any] | None = None,
    output_tokens: int | None = None,
    max_output_tokens: int | None = None,
    finish_reason: str | None = None,
    reasoning_tokens: int | None = None,
) -> StructuredOutputError:
    """Enrich opaque JSON parse errors with safe structural telemetry (never raw text/bodies)."""
    resolved_finish_reason = sanitize_finish_reason(finish_reason) or extract_finish_reason(
        raw_metadata
    )
    resolved_reasoning_tokens = (
        reasoning_tokens
        if sanitize_reasoning_tokens(reasoning_tokens) is not None
        else extract_reasoning_tokens(raw_metadata)
    )
    refused = _has_model_refusal(raw_metadata)
    model_label = f"model {model_name!r}" if model_name else "model"
    hit_limit = resolved_finish_reason in {"length", "max_tokens"} or (
        output_tokens is not None
        and max_output_tokens is not None
        and max_output_tokens > 0
        and output_tokens >= max_output_tokens
    )
    tokens_part = (
        f"{output_tokens}/{max_output_tokens}"
        if output_tokens is not None and max_output_tokens is not None
        else f"{output_tokens}"
        if output_tokens is not None
        else "unknown"
    )
    reason_part = f", finish_reason={resolved_finish_reason!r}" if resolved_finish_reason else ""
    reasoning_part = (
        f", reasoning_tokens={resolved_reasoning_tokens}"
        if resolved_reasoning_tokens is not None
        else ""
    )

    if not content.strip():
        if refused:
            return StructuredOutputError(
                f"{model_label} refused structured output request and returned no JSON.",
                finish_reason=resolved_finish_reason,
                reasoning_tokens=resolved_reasoning_tokens,
            )
        if hit_limit:
            return StructuredOutputError(
                f"{model_label} returned empty structured output after hitting max_output_tokens "
                f"({tokens_part}{reason_part}{reasoning_part}). Reasoning models consume "
                "max_output_tokens on internal thinking before emitting JSON - increase "
                "max_output_tokens (e.g. 2048-4096) and retry.",
                finish_reason=resolved_finish_reason,
                reasoning_tokens=resolved_reasoning_tokens,
            )
        return StructuredOutputError(
            f"{model_label} returned empty content when structured JSON was required "
            f"(output_tokens={tokens_part}{reason_part}).",
            finish_reason=resolved_finish_reason,
            reasoning_tokens=resolved_reasoning_tokens,
        )

    if resolved_finish_reason in {"length", "max_tokens"}:
        return StructuredOutputError(
            f"{model_label} truncated structured JSON output at max_output_tokens "
            f"({tokens_part}{reason_part}{reasoning_part}). Increase max_output_tokens and retry.",
            finish_reason=resolved_finish_reason,
            reasoning_tokens=resolved_reasoning_tokens,
        )

    if (resolved_finish_reason is not None and exc.finish_reason != resolved_finish_reason) or (
        resolved_reasoning_tokens is not None and exc.reasoning_tokens != resolved_reasoning_tokens
    ):
        return StructuredOutputError(
            str(exc),
            status_code=exc.status_code,
            finish_reason=resolved_finish_reason,
            reasoning_tokens=resolved_reasoning_tokens,
        )
    return exc


def to_openai_response_format(response_format: ResponseFormat) -> Mapping[str, Any]:
    normalized = normalize_response_format(response_format)
    if isinstance(normalized, Mapping):
        mapping = cast(Mapping[str, Any], normalized)
        if _is_openai_response_format(mapping):
            return cast(Mapping[str, Any], _mutable_json(mapping))

    spec = structured_spec_from_response_format(normalized)
    if spec is None:
        return cast(Mapping[str, Any], _mutable_json(normalized))

    return {
        "type": "json_schema",
        "json_schema": {
            "name": _safe_schema_name(spec.name),
            "schema": _mutable_json(spec.schema),
            "strict": spec.strict,
        },
    }


def _spec_from_mapping(value: Mapping[str, Any]) -> StructuredOutputSpec | None:
    format_type = value.get("type")
    if format_type == "text":
        return None
    if format_type == "json_object":
        return StructuredOutputSpec(
            name="response",
            schema={"type": "object"},
            strict=False,
        )
    if format_type == "json_schema":
        json_schema = value.get("json_schema")
        if not isinstance(json_schema, Mapping):
            raise InvalidRequestError("response_format.json_schema must be a mapping")
        schema = json_schema.get("schema", {})
        if not isinstance(schema, Mapping):
            raise InvalidRequestError("response_format.json_schema.schema must be a mapping")
        name = json_schema.get("name", "response")
        if not isinstance(name, str) or not name:
            raise InvalidRequestError("response_format.json_schema.name must be a string")
        strict = json_schema.get("strict", True)
        if not isinstance(strict, bool):
            raise InvalidRequestError("response_format.json_schema.strict must be a boolean")
        return StructuredOutputSpec(name=name, schema=schema, strict=strict)

    name = value.get("name", value.get("title", "response"))
    if not isinstance(name, str) or not name:
        name = "response"
    return StructuredOutputSpec(name=name, schema=value, strict=True)


def _spec_from_type(value: type[Any]) -> StructuredOutputSpec:
    schema_method = getattr(value, "model_json_schema", None)
    if callable(schema_method):
        schema = schema_method()
        if not isinstance(schema, Mapping):
            raise InvalidRequestError("response_format model_json_schema() must return a mapping")
        return StructuredOutputSpec(
            name=value.__name__,
            schema=cast(Mapping[str, Any], schema),
            strict=True,
            parser=value,
        )

    schema = _PRIMITIVE_SCHEMAS.get(value)
    if schema is not None:
        return StructuredOutputSpec(
            name=value.__name__,
            schema=schema,
            strict=False,
            parser=value,
        )

    if is_dataclass(value):
        return StructuredOutputSpec(
            name=value.__name__,
            schema={"type": "object"},
            strict=False,
            parser=value,
        )

    return StructuredOutputSpec(
        name=value.__name__,
        schema={},
        strict=False,
        parser=value,
    )


def _parse_json_content(content: str) -> Any:
    try:
        return json.loads(
            content,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
            parse_float=_finite_json_float,
        )
    except json.JSONDecodeError as exc:
        raise StructuredOutputError(
            f"structured output JSON parse failed at line {exc.lineno}, "
            f"column {exc.colno}: {exc.msg}"
        ) from exc
    except (ValueError, RecursionError) as exc:
        raise StructuredOutputError(
            "structured output JSON contains duplicate keys, non-finite numbers, "
            "or excessive nesting"
        ) from exc


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> Any:
    raise ValueError("non-finite JSON constant")


def _finite_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def _parse_with_parser(
    *,
    content: str,
    parsed_json: Any,
    parser: type[Any] | None,
) -> Any:
    if parser is None:
        return parsed_json
    if parser in _PRIMITIVE_SCHEMAS:
        return parsed_json

    model_validate_json = getattr(parser, "model_validate_json", None)
    if callable(model_validate_json):
        return _invoke_parser(parser, lambda: model_validate_json(content))

    model_validate = getattr(parser, "model_validate", None)
    if callable(model_validate):
        return _invoke_parser(parser, lambda: model_validate(parsed_json))

    parse_raw = getattr(parser, "parse_raw", None)
    if callable(parse_raw):
        return _invoke_parser(parser, lambda: parse_raw(content))

    parse_obj = getattr(parser, "parse_obj", None)
    if callable(parse_obj):
        return _invoke_parser(parser, lambda: parse_obj(parsed_json))

    if is_dataclass(parser):
        if not isinstance(parsed_json, Mapping):
            raise StructuredOutputError(
                f"structured output parser {parser.__name__} requires a JSON object"
            )
        return _invoke_parser(parser, lambda: parser(**parsed_json))

    return _invoke_parser(parser, lambda: parser(parsed_json))


def _invoke_parser(parser: type[Any], call: Callable[[], Any]) -> Any:
    try:
        return call()
    except Exception as exc:
        raise StructuredOutputError(
            f"structured output parser {parser.__name__} rejected content: {exc}"
        ) from exc


def require_supported_schema(schema: Mapping[str, Any], path: str) -> None:
    unsupported = sorted(
        key
        for key in schema
        if key not in ENFORCED_SCHEMA_KEYWORDS and key not in IGNORED_SCHEMA_KEYWORDS
    )
    if unsupported:
        raise UnsupportedSchemaFeatureError(
            f"{path} uses schema keywords lmpool cannot enforce: {', '.join(unsupported)}. "
            f"Enforced keywords: {', '.join(sorted(ENFORCED_SCHEMA_KEYWORDS))}."
        )

    properties = schema.get("properties")
    if isinstance(properties, Mapping):
        for name, child in properties.items():
            if isinstance(child, Mapping):
                require_supported_schema(
                    cast(Mapping[str, Any], child), f"{path}.properties.{name}"
                )

    additional = schema.get("additionalProperties")
    if isinstance(additional, Mapping):
        require_supported_schema(
            cast(Mapping[str, Any], additional), f"{path}.additionalProperties"
        )

    items = schema.get("items")
    if isinstance(items, Mapping):
        require_supported_schema(cast(Mapping[str, Any], items), f"{path}.items")


def _validate_schema(value: Any, schema: Mapping[str, Any], path: str) -> tuple[str, ...]:
    if not schema:
        return ()

    errors: list[str] = []
    expected_type = schema.get("type")
    if expected_type is not None and not _matches_json_type(value, expected_type):
        errors.append(f"{path} must be {_type_display(expected_type)}")
        return tuple(errors)

    enum = schema.get("enum")
    if enum is not None:
        if not isinstance(enum, Sequence) or isinstance(enum, (str, bytes, bytearray)):
            errors.append(f"{path} schema enum must be a sequence")
        elif value not in enum:
            errors.append(f"{path} must be one of {tuple(enum)!r}")

    properties = schema.get("properties")
    required = schema.get("required")
    additional_properties = schema.get("additionalProperties")
    if properties is not None or required is not None or additional_properties is not None:
        if not isinstance(value, Mapping):
            errors.append(f"{path} must be an object")
            return tuple(errors)
        value_mapping = cast(Mapping[str, Any], value)
        property_schemas = _property_schemas(properties, path)
        if isinstance(required, Sequence) and not isinstance(required, (str, bytes, bytearray)):
            for name in required:
                if not isinstance(name, str):
                    errors.append(f"{path} schema required values must be strings")
                    continue
                if name not in value_mapping:
                    errors.append(f"{path}.{name} is required")
        elif required is not None:
            errors.append(f"{path} schema required must be a sequence")

        for name, child_schema in property_schemas.items():
            if name in value_mapping:
                errors.extend(_validate_schema(value_mapping[name], child_schema, f"{path}.{name}"))

        known_names = set(property_schemas)
        if additional_properties is False:
            for name in value_mapping:
                if name not in known_names:
                    errors.append(f"{path}.{name} is not allowed")
        elif isinstance(additional_properties, Mapping):
            extra_schema = cast(Mapping[str, Any], additional_properties)
            for name, item in value_mapping.items():
                if name not in known_names:
                    errors.extend(_validate_schema(item, extra_schema, f"{path}.{name}"))

    items = schema.get("items")
    if items is not None:
        if not isinstance(value, list):
            errors.append(f"{path} must be an array")
            return tuple(errors)
        if not isinstance(items, Mapping):
            errors.append(f"{path} schema items must be a mapping")
            return tuple(errors)
        item_schema = cast(Mapping[str, Any], items)
        for index, item in enumerate(value):
            errors.extend(_validate_schema(item, item_schema, f"{path}[{index}]"))

    return tuple(errors)


def _property_schemas(value: object, path: str) -> Mapping[str, Mapping[str, Any]]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise StructuredOutputError(f"{path} schema properties must be a mapping")
    schemas: dict[str, Mapping[str, Any]] = {}
    for name, schema in value.items():
        if not isinstance(name, str):
            raise StructuredOutputError(f"{path} schema property names must be strings")
        if not isinstance(schema, Mapping):
            raise StructuredOutputError(f"{path}.{name} schema must be a mapping")
        schemas[name] = cast(Mapping[str, Any], schema)
    return schemas


def _matches_json_type(value: Any, expected_type: object) -> bool:
    if isinstance(expected_type, str):
        return _matches_single_json_type(value, expected_type)
    if isinstance(expected_type, Sequence) and not isinstance(
        expected_type, (str, bytes, bytearray)
    ):
        return any(
            isinstance(item, str) and _matches_single_json_type(value, item)
            for item in expected_type
        )
    return False


def _matches_single_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "object":
        return isinstance(value, Mapping)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "null":
        return value is None
    return False


def _type_display(expected_type: object) -> str:
    if isinstance(expected_type, str):
        return expected_type
    if isinstance(expected_type, Sequence) and not isinstance(
        expected_type, (str, bytes, bytearray)
    ):
        return " or ".join(str(item) for item in expected_type)
    return repr(expected_type)


def _is_openai_response_format(value: Mapping[str, Any]) -> bool:
    format_type = value.get("type")
    return isinstance(format_type, str) and format_type in _OPENAI_RESPONSE_FORMAT_TYPES


def _safe_schema_name(name: str) -> str:
    safe = _NAME_PATTERN.sub("_", name).strip("_")
    return safe[:64] or "response"


def _validate_mapping_keys(value: object, path: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise InvalidRequestError(f"{path} keys must be strings")
            _validate_mapping_keys(item, f"{path}.{key}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, item in enumerate(value):
            _validate_mapping_keys(item, f"{path}[{index}]")


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_json(item) for key, item in value.items()})
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _mutable_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _mutable_json(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_mutable_json(item) for item in value]
    return value


def _to_jsonable(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(mode="json")
        return _to_jsonable(dumped)
    if is_dataclass(value) and not isinstance(value, type):
        return _to_jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(_to_jsonable(item) for item in value)
    return value
