
from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import entry_points
from types import MappingProxyType
from typing import Any, Protocol, cast

from .errors import InvalidRequestError, RequestTooLargeError
from .planning.estimator import TokenEstimator


class SplitKind(StrEnum):
    TEXT = "text"
    MARKDOWN = "markdown"
    JSONL = "jsonl"
    CSV = "csv"


class OversizedBehavior(StrEnum):
    ERROR = "error"


class TextBoundary(StrEnum):
    PARAGRAPH = "paragraph"
    SENTENCE = "sentence"
    CHARACTER = "character"


@dataclass(frozen=True, slots=True)
class TextSplitSpec:
    kind: SplitKind = SplitKind.TEXT
    boundaries: tuple[TextBoundary, ...] = (
        TextBoundary.PARAGRAPH,
        TextBoundary.SENTENCE,
        TextBoundary.CHARACTER,
    )


@dataclass(frozen=True, slots=True)
class MarkdownSplitSpec:
    kind: SplitKind = SplitKind.MARKDOWN


@dataclass(frozen=True, slots=True)
class JsonlSplitSpec:
    kind: SplitKind = SplitKind.JSONL
    oversized: OversizedBehavior = OversizedBehavior.ERROR


@dataclass(frozen=True, slots=True)
class CsvSplitSpec:
    kind: SplitKind = SplitKind.CSV
    oversized: OversizedBehavior = OversizedBehavior.ERROR


@dataclass(frozen=True, slots=True)
class PluginSplitSpec:
    kind: str
    options: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))


SplitSpec = TextSplitSpec | MarkdownSplitSpec | JsonlSplitSpec | CsvSplitSpec | PluginSplitSpec


class OversizedSplitUnitError(RequestTooLargeError):
    def __init__(self, *, part_id: str, unit: str, tokens: int, limit: int) -> None:
        super().__init__(
            f"part {part_id!r} {unit} is {tokens:,} tokens; largest eligible model "
            f"accepts {limit:,}. Options: raise capacity, exclude the unit, or configure "
            "a nested split for a named field."
        )
        self.part_id = part_id
        self.unit = unit
        self.tokens = tokens
        self.limit = limit


class ContentSplitter(Protocol):
    def split(
        self, *, part_id: str, content: str, token_limit: int, estimator: TokenEstimator
    ) -> tuple[str, ...]: ...


def parse_split_spec(value: object, *, inferred_kind: SplitKind = SplitKind.TEXT) -> SplitSpec:
    if value is None:
        return _default_spec(inferred_kind)
    if not isinstance(value, Mapping):
        raise InvalidRequestError("split must be a mapping")
    data = cast(dict[str, Any], dict(value))
    kind_value = data.get("kind", inferred_kind.value)
    if not isinstance(kind_value, str) or not kind_value.strip():
        raise InvalidRequestError("split.kind must be a non-empty string")
    try:
        kind = SplitKind(kind_value)
    except ValueError:
        plugin = PluginSplitSpec(
            kind=kind_value,
            options={key: item for key, item in data.items() if key != "kind"},
        )
        _plugin_splitter(plugin)
        return plugin
    if kind is SplitKind.TEXT:
        raw = data.get("boundaries", tuple(item.value for item in TextBoundary))
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise InvalidRequestError("split.boundaries must be a sequence")
        try:
            boundaries = tuple(TextBoundary(item) for item in raw)
        except ValueError as exc:
            raise InvalidRequestError(
                "split.boundaries values must be paragraph, sentence, or character"
            ) from exc
        return TextSplitSpec(boundaries=boundaries)
    if kind is SplitKind.MARKDOWN:
        return MarkdownSplitSpec()
    oversized = data.get("oversized", "error")
    if oversized != "error":
        raise InvalidRequestError("split.oversized must be error")
    return JsonlSplitSpec() if kind is SplitKind.JSONL else CsvSplitSpec()


def infer_split_kind(filename: str) -> SplitKind:
    lowered = filename.lower()
    if lowered.endswith(".jsonl"):
        return SplitKind.JSONL
    if lowered.endswith(".csv"):
        return SplitKind.CSV
    if lowered.endswith((".md", ".markdown")):
        return SplitKind.MARKDOWN
    return SplitKind.TEXT


def split_content(
    *,
    part_id: str,
    content: str,
    spec: SplitSpec,
    token_limit: int,
    estimator: TokenEstimator,
) -> tuple[str, ...]:
    if token_limit <= 0:
        raise InvalidRequestError("token_limit must be positive")
    if estimator.count_text(content) <= token_limit:
        return (content,)
    if isinstance(spec, PluginSplitSpec):
        splitter = _plugin_splitter(spec)
        return splitter.split(
            part_id=part_id,
            content=content,
            token_limit=token_limit,
            estimator=estimator,
        )
    if isinstance(spec, JsonlSplitSpec):
        records = _jsonl_records(part_id, content)
        return _pack_atomic(part_id, records, "record", token_limit, estimator, "\n")
    if isinstance(spec, CsvSplitSpec):
        return _split_csv(part_id, content, token_limit, estimator)
    if isinstance(spec, MarkdownSplitSpec):
        sections = _markdown_sections(content)
        return _pack_or_refine(part_id, sections, token_limit, estimator)
    return _split_text(part_id, content, spec, token_limit, estimator)


def _plugin_splitter(spec: PluginSplitSpec) -> ContentSplitter:
    matches = [point for point in entry_points(group="lmpool.splitters") if point.name == spec.kind]
    if not matches:
        raise InvalidRequestError(f"No splitter plugin registered for kind {spec.kind!r}")
    if len(matches) > 1:
        raise InvalidRequestError(f"Multiple splitter plugins registered for kind {spec.kind!r}")
    try:
        loaded = matches[0].load()
        splitter = loaded(spec.options) if callable(loaded) else loaded
    except Exception as exc:
        raise InvalidRequestError(f"Could not load splitter plugin {spec.kind!r}: {exc}") from exc
    if not callable(getattr(splitter, "split", None)):
        raise InvalidRequestError(f"Splitter plugin {spec.kind!r} must implement split")
    return cast(ContentSplitter, splitter)


def _default_spec(kind: SplitKind) -> SplitSpec:
    if kind is SplitKind.JSONL:
        return JsonlSplitSpec()
    if kind is SplitKind.CSV:
        return CsvSplitSpec()
    if kind is SplitKind.MARKDOWN:
        return MarkdownSplitSpec()
    return TextSplitSpec()


def _jsonl_records(part_id: str, content: str) -> tuple[str, ...]:
    records: list[str] = []
    for line_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            json.loads(line)
        except json.JSONDecodeError as exc:
            raise InvalidRequestError(
                f"part {part_id!r} has invalid JSONL at line {line_number}: {exc.msg}"
            ) from exc
        records.append(line)
    return tuple(records)


def _split_csv(
    part_id: str, content: str, token_limit: int, estimator: TokenEstimator
) -> tuple[str, ...]:
    try:
        rows = list(csv.reader(io.StringIO(content, newline=""), strict=True))
    except csv.Error as exc:
        raise InvalidRequestError(f"part {part_id!r} has invalid CSV: {exc}") from exc
    if not rows:
        return (content,)
    header = _csv_row(rows[0])
    chunks: list[str] = []
    current = header
    for index, row in enumerate(rows[1:], start=2):
        rendered = _csv_row(row)
        if estimator.count_text(header + rendered) > token_limit:
            raise OversizedSplitUnitError(
                part_id=part_id,
                unit=f"row {index}",
                tokens=estimator.count_text(header + rendered),
                limit=token_limit,
            )
        candidate = current + rendered
        if current != header and estimator.count_text(candidate) > token_limit:
            chunks.append(current)
            current = header + rendered
        else:
            current = candidate
    if current:
        chunks.append(current)
    return tuple(chunks)


def _csv_row(row: Sequence[str]) -> str:
    output = io.StringIO(newline="")
    csv.writer(output, lineterminator="\n").writerow(row)
    return output.getvalue()


def _markdown_sections(content: str) -> tuple[str, ...]:
    starts = [match.start() for match in re.finditer(r"(?m)^#{1,6}\s+", content)]
    if not starts or starts[0] != 0:
        starts.insert(0, 0)
    starts.append(len(content))
    return tuple(content[starts[index] : starts[index + 1]] for index in range(len(starts) - 1))


def _split_text(
    part_id: str,
    content: str,
    spec: TextSplitSpec,
    token_limit: int,
    estimator: TokenEstimator,
) -> tuple[str, ...]:
    units = (content,)
    for boundary in spec.boundaries:
        refined: list[str] = []
        for unit in units:
            if estimator.count_text(unit) <= token_limit:
                refined.append(unit)
            elif boundary is TextBoundary.PARAGRAPH:
                refined.extend(re.split(r"(?<=\n\n)", unit))
            elif boundary is TextBoundary.SENTENCE:
                refined.extend(re.split(r"(?<=[.!?])(?=\s+)", unit))
            else:
                refined.extend(_character_chunks(unit, token_limit, estimator))
        units = tuple(item for item in refined if item)
    return _pack_atomic(part_id, units, "text unit", token_limit, estimator, "")


def _pack_or_refine(
    part_id: str, units: tuple[str, ...], token_limit: int, estimator: TokenEstimator
) -> tuple[str, ...]:
    refined: list[str] = []
    for unit in units:
        if estimator.count_text(unit) > token_limit:
            refined.extend(_split_text(part_id, unit, TextSplitSpec(), token_limit, estimator))
        else:
            refined.append(unit)
    return _pack_atomic(part_id, tuple(refined), "section", token_limit, estimator, "")


def _character_chunks(content: str, token_limit: int, estimator: TokenEstimator) -> tuple[str, ...]:
    chunks: list[str] = []
    remaining = content
    while remaining:
        low, high = 1, len(remaining)
        while low < high:
            middle = (low + high + 1) // 2
            if estimator.count_text(remaining[:middle]) <= token_limit:
                low = middle
            else:
                high = middle - 1
        chunks.append(remaining[:low])
        remaining = remaining[low:]
    return tuple(chunks)


def _pack_atomic(
    part_id: str,
    units: Sequence[str],
    unit_label: str,
    token_limit: int,
    estimator: TokenEstimator,
    separator: str,
) -> tuple[str, ...]:
    chunks: list[str] = []
    current = ""
    for index, unit in enumerate(units, start=1):
        tokens = estimator.count_text(unit)
        if tokens > token_limit:
            raise OversizedSplitUnitError(
                part_id=part_id,
                unit=f"{unit_label} {index}",
                tokens=tokens,
                limit=token_limit,
            )
        candidate = unit if not current else current + separator + unit
        if current and estimator.count_text(candidate) > token_limit:
            chunks.append(current)
            current = unit
        else:
            current = candidate
    if current:
        chunks.append(current)
    return tuple(chunks)


__all__ = [
    "ContentSplitter",
    "CsvSplitSpec",
    "JsonlSplitSpec",
    "MarkdownSplitSpec",
    "OversizedBehavior",
    "OversizedSplitUnitError",
    "PluginSplitSpec",
    "SplitKind",
    "SplitSpec",
    "TextBoundary",
    "TextSplitSpec",
    "infer_split_kind",
    "parse_split_spec",
    "split_content",
]
