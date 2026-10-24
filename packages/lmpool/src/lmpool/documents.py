
from __future__ import annotations

import json
import math
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml
from yaml.events import AliasEvent
from yaml.nodes import MappingNode, Node, SequenceNode

from lmpool.errors import ConfigurationError


@dataclass(frozen=True, slots=True)
class DocumentLimits:
    max_bytes: int = 16 * 1024 * 1024
    max_depth: int = 64
    max_nodes: int = 100_000
    max_expanded_string_bytes: int = 64 * 1024 * 1024
    max_yaml_aliases: int = 100
    max_jsonl_records: int = 10_000

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if type(value) is not int or value < 1:
                raise ConfigurationError(f"{item.name} must be a positive integer")


DEFAULT_DOCUMENT_LIMITS = DocumentLimits()


@dataclass(frozen=True, slots=True)
class TabularInputLimits:
    max_bytes: int = 16 * 1024 * 1024
    max_records: int = 10_000

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if type(value) is not int or value < 1:
                raise ConfigurationError(f"tabular.{item.name} must be a positive integer")


DEFAULT_TABULAR_INPUT_LIMITS = TabularInputLimits()


@dataclass(slots=True)
class DocumentReadBudget:
    max_total_bytes: int = 64 * 1024 * 1024
    _bytes_read: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.max_total_bytes) is not int or self.max_total_bytes < 1:
            raise ConfigurationError("max_total_bytes must be a positive integer")

    @property
    def bytes_read(self) -> int:
        return self._bytes_read

    def _check(self, size: int, source: str) -> None:
        _budget(self._bytes_read + size, self.max_total_bytes, "max_total_bytes", source)


def load_document(
    path: str | Path,
    *,
    limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
    read_budget: DocumentReadBudget | None = None,
) -> Any:
    source = Path(path)
    try:
        descriptor = os.open(source, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ConfigurationError(f"Document {source}: source must be a regular file")
            _budget(info.st_size, limits.max_bytes, "max_bytes", str(source))
            remaining = limits.max_bytes
            if read_budget is not None:
                read_budget._check(info.st_size, str(source))
                remaining = min(remaining, read_budget.max_total_bytes - read_budget.bytes_read)
            raw = stream.read(remaining + 1)
            _budget(len(raw), limits.max_bytes, "max_bytes", str(source))
            if read_budget is not None:
                read_budget._check(len(raw), str(source))
                read_budget._bytes_read += len(raw)
            text = raw.decode("utf-8")
    except UnicodeError:
        raise ConfigurationError(f"Could not read document {source}: invalid UTF-8 text") from None
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"Could not read document {source}: {exc}") from None
    parser = parse_json if source.suffix.lower() == ".json" else parse_yaml
    return parser(text, source=str(source), limits=limits)


def _budget(value: int, limit: int, name: str, source: str) -> None:
    if value > limit:
        raise ConfigurationError(f"Document {source}: {name} limit {limit} exceeded ({value})")


def _text_budget(text: str, limits: DocumentLimits, source: str) -> None:
    try:
        _budget(len(text.encode("utf-8")), limits.max_bytes, "max_bytes", source)
    except UnicodeError:
        raise ConfigurationError(f"Document {source}: invalid UTF-8 text") from None


def _validate(value: Any, limits: DocumentLimits, source: str) -> int:
    stack = [(value, 1)]
    count = 0
    string_bytes = 0
    while stack:
        item, depth = stack.pop()
        count += 1
        _budget(count, limits.max_nodes, "max_nodes", source)
        _budget(depth, limits.max_depth, "max_depth", source)
        if isinstance(item, Mapping):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise ConfigurationError(f"Document {source}: object keys must be strings")
                stack.append((key, depth + 1))
                stack.append((child, depth + 1))
        elif isinstance(item, (list, tuple)):
            stack.extend((child, depth + 1) for child in item)
        elif isinstance(item, float):
            if not math.isfinite(item):
                raise ConfigurationError(f"Document {source}: non-finite number")
        elif isinstance(item, str):
            try:
                string_bytes += len(item.encode("utf-8"))
            except UnicodeError:
                raise ConfigurationError(f"Document {source}: invalid Unicode scalar") from None
            _budget(
                string_bytes,
                limits.max_expanded_string_bytes,
                "max_expanded_string_bytes",
                source,
            )
        elif item is not None and not isinstance(item, (bool, int)):
            raise ConfigurationError(
                f"Document {source}: unsupported scalar/container type {type(item).__name__}"
            )
    return count


def validate_document(
    value: object, *, source: str, limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS
) -> None:
    _validate(value, limits, source)


def _json_preflight(text: str, limits: DocumentLimits, source: str) -> None:
    depth = count = 0
    quoted = escaped = scalar = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char in " \t\r\n:,":
            scalar = False
            continue
        if char in "}]":
            depth -= 1
            scalar = False
            continue
        if char in "[{":
            depth += 1
            _budget(depth, limits.max_depth, "max_depth", source)
            scalar = False
        elif char == '"':
            quoted = True
        elif scalar:
            continue
        else:
            scalar = True
        count += 1
        _budget(count, limits.max_nodes, "max_nodes", source)


def parse_json(
    text: str,
    *,
    source: str,
    limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
) -> Any:
    _text_budget(text, limits, source)
    _json_preflight(text, limits, source)

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ConfigurationError(f"Document {source}: duplicate key")
            result[key] = value
        return result

    def constant(value: str) -> Any:
        raise ConfigurationError(f"Document {source}: non-finite number {value}")

    try:
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except json.JSONDecodeError as exc:
        raise ConfigurationError(
            f"Could not parse JSON {source}: {exc.msg} "
            f"at line {exc.lineno}, column {exc.colno}"
        ) from None
    except (ValueError, RecursionError) as exc:
        raise ConfigurationError(f"Could not parse JSON {source}: {type(exc).__name__}") from None
    _validate(value, limits, source)
    return value


class _Loader(yaml.SafeLoader):
    def __init__(self, text: str, limits: DocumentLimits, source: str) -> None:
        super().__init__(text)
        self.limits = limits
        self.source = source
        self.depth = self.nodes = self.aliases = 0

    def compose_node(self, parent: Node | None, index: Any) -> Node:
        self.depth += 1
        self.nodes += 1
        _budget(self.depth, self.limits.max_depth, "max_depth", self.source)
        _budget(self.nodes, self.limits.max_nodes, "max_nodes", self.source)
        if self.check_event(AliasEvent):
            self.aliases += 1
            _budget(self.aliases, self.limits.max_yaml_aliases, "max_yaml_aliases", self.source)
        try:
            return super().compose_node(parent, index)
        finally:
            self.depth -= 1

    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[str, Any]:
        self.flatten_mapping(node)
        result: dict[str, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=True)
            if not isinstance(key, str):
                raise ConfigurationError(f"Document {self.source}: object keys must be strings")
            if key in result:
                mark = key_node.start_mark
                raise ConfigurationError(
                    f"Document {self.source}: duplicate key "
                    f"at line {mark.line + 1}, column {mark.column + 1}"
                )
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def _yaml_graph(node: Node, limits: DocumentLimits, source: str) -> None:
    stack: list[tuple[Node, int, frozenset[int]]] = [(node, 1, frozenset())]
    count = 0
    string_bytes = 0
    while stack:
        item, depth, ancestors = stack.pop()
        count += 1
        _budget(count, limits.max_nodes, "max_nodes (expanded YAML)", source)
        _budget(depth, limits.max_depth, "max_depth (expanded YAML)", source)
        if id(item) in ancestors:
            raise ConfigurationError(f"Document {source}: cyclic YAML alias")
        if item.tag == "tag:yaml.org,2002:str":
            string_bytes += len(item.value.encode("utf-8"))
            _budget(
                string_bytes,
                limits.max_expanded_string_bytes,
                "max_expanded_string_bytes",
                source,
            )
        children = (
            [child for pair in item.value for child in pair]
            if isinstance(item, MappingNode)
            else item.value
            if isinstance(item, SequenceNode)
            else []
        )
        next_ancestors = ancestors | {id(item)}
        stack.extend((child, depth + 1, next_ancestors) for child in children)


def parse_yaml(
    text: str,
    *,
    source: str,
    limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
) -> Any:
    _text_budget(text, limits, source)
    if text.lstrip().startswith(("{", "[")):
        try:
            _json_preflight(text, limits, source)
        except ConfigurationError:
            pass
        else:
            try:
                json.loads(text)
            except (ValueError, RecursionError):
                pass
            else:
                return parse_json(text, source=source, limits=limits)
    loader = None
    try:
        loader = _Loader(text, limits, source)
        node = loader.get_single_node()
        if node is None:
            return None
        _yaml_graph(node, limits, source)
        value = loader.construct_document(node)
    except (yaml.YAMLError, ValueError, RecursionError, OverflowError) as exc:
        mark = getattr(exc, "problem_mark", None) or getattr(exc, "context_mark", None)
        location = "" if mark is None else f" at line {mark.line + 1}, column {mark.column + 1}"
        raise ConfigurationError(
            f"Could not parse YAML {source}: {type(exc).__name__}{location}"
        ) from None
    finally:
        if loader is not None:
            loader.dispose()
    _validate(value, limits, source)
    return value


def parse_jsonl(
    text: str,
    *,
    source: str,
    limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
) -> list[Mapping[str, Any]]:
    _text_budget(text, limits, source)
    result: list[Mapping[str, Any]] = []
    nodes = 0
    for number, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        location = f"{source}:line {number}"
        _budget(len(result) + 1, limits.max_jsonl_records, "max_jsonl_records", location)
        value = parse_json(line, source=location, limits=limits)
        if not isinstance(value, dict):
            raise ConfigurationError(f"JSONL {location}: record must be an object")
        nodes += _validate(value, limits, location)
        _budget(nodes, limits.max_nodes, "max_nodes (JSONL total)", location)
        result.append(value)
    return result



