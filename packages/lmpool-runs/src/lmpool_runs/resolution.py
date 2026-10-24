
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lmpool.documents import (
    DEFAULT_DOCUMENT_LIMITS,
    DocumentLimits,
    parse_json,
    parse_jsonl,
    parse_yaml,
)
from lmpool.errors import ConfigurationError, InvalidSourceError

from lmpool_runs._filesystem import SourceRoot
from lmpool_runs.limits import (
    DEFAULT_SOURCE_LIMITS,
    SourceLimits,
    check_limit,
)
from lmpool_runs.sources import load_folder_parts, load_zip_parts


@dataclass(frozen=True, slots=True)
class ResolvedSource:
    target: str
    source: str


class JobSourceResolver:
    def __init__(
        self,
        root: Path,
        *,
        limits: SourceLimits = DEFAULT_SOURCE_LIMITS,
        document_limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
    ) -> None:
        self.root = Path(root).resolve()
        self.limits = limits
        self.document_limits = document_limits
        self._resolved_bytes = 0
        self._provenance: list[ResolvedSource] = []

    def _charge(self, contents: Sequence[str]) -> None:
        total = self._resolved_bytes + sum(len(content.encode("utf-8")) for content in contents)
        check_limit(total, self.limits.max_resolved_bytes, "max_resolved_bytes", self.root)
        self._resolved_bytes = total

    @property
    def provenance(self) -> tuple[ResolvedSource, ...]:
        return tuple(self._provenance)

    def _confine(self, path: Path) -> Path:
        try:
            return SourceRoot(self.root).resolve(path)
        except InvalidSourceError as exc:
            raise ConfigurationError(str(exc)) from exc

    def text(self, path: str | Path, *, target: str) -> str:
        resolved = self._confine(Path(path))
        try:
            content = SourceRoot(self.root).text(resolved, limits=self.limits)
            self._charge([content])
        except InvalidSourceError as exc:
            raise ConfigurationError(f"Could not read source {resolved}: {exc}") from exc
        self._provenance.append(ResolvedSource(target=target, source=str(resolved)))
        return content

    def json_mapping(self, path: str | Path, *, target: str) -> Mapping[str, Any]:
        content = self.text(path, target=target)
        loaded = parse_json(content, source=str(path), limits=self.document_limits)
        if not isinstance(loaded, Mapping):
            raise ConfigurationError(f"JSON source {path} must be an object")
        return loaded

    def document(self, path: str | Path, *, target: str) -> Any:
        content = self.text(path, target=target)
        parser = parse_json if Path(path).suffix.lower() == ".json" else parse_yaml
        return parser(content, source=str(path), limits=self.document_limits)

    def jsonl_records(self, path: str | Path, *, target: str) -> list[Mapping[str, Any]]:
        return parse_jsonl(
            self.text(path, target=target),
            source=str(path),
            limits=self.document_limits,
        )

    def record(self, *, target: str, source: str | Path) -> None:
        self._provenance.append(
            ResolvedSource(target=target, source=str(self._confine(Path(source))))
        )

    def folder_texts(
        self, path: str | Path, include: str | Sequence[str], *, target: str
    ) -> list[tuple[str, str]]:
        resolved = self._confine(Path(path))
        try:
            parts = load_folder_parts(resolved, include=include, root=self.root, limits=self.limits)
            self._charge([part.content for part in parts])
        except InvalidSourceError as exc:
            raise ConfigurationError(str(exc)) from exc
        self._provenance.append(ResolvedSource(target=target, source=str(resolved)))
        return [(part.id, part.content) for part in parts]

    def zip_texts(
        self, path: str | Path, include: str | Sequence[str], *, target: str
    ) -> list[tuple[str, str]]:
        resolved = self._confine(Path(path))
        try:
            parts = load_zip_parts(resolved, include=include, root=self.root, limits=self.limits)
            self._charge([part.content for part in parts])
        except InvalidSourceError as exc:
            raise ConfigurationError(str(exc)) from exc
        self._provenance.append(ResolvedSource(target=target, source=str(resolved)))
        return [(part.id, part.content) for part in parts]


def job_splittable(job: Mapping[str, Any]) -> bool:
    value = job.get("splittable", False)
    if not isinstance(value, bool):
        raise ConfigurationError("job.splittable must be a boolean")
    return value


def part_splittable(entry: Mapping[str, Any], index: int, default: bool) -> bool | None:
    value = entry.get("splittable", default)
    if value is not None and not isinstance(value, bool):
        raise ConfigurationError(f"job.parts[{index}].splittable must be a boolean")
    return value


def resolve_parts_entries(
    entries: object,
    *,
    resolver: JobSourceResolver,
    default_splittable: bool,
) -> list[dict[str, Any]]:
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise ConfigurationError("job.parts must be a sequence")
    resolved: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ConfigurationError(f"job.parts[{index}] must be a mapping")
        item = dict(entry)
        splittable = part_splittable(item, index, default_splittable)
        target = f"job.parts[{index}]"
        if "content" in item:
            item.setdefault("id", f"inline-{index + 1}")
            resolved.append(item)
            continue
        if "path" in item:
            source_path = item.pop("path")
            item["id"] = str(item.get("id", source_path))
            item["content"] = resolver.text(str(source_path), target=target)
            resolved.append(item)
        elif "folder" in item:
            folder = item.pop("folder")
            matches = resolver.folder_texts(
                str(folder), item.pop("include", "**/*.txt"), target=target
            )
            resolved.extend(
                _inlined_entry(item, str(Path(folder) / relative_id), content, splittable)
                for relative_id, content in matches
            )
        elif "zip" in item:
            archive = item.pop("zip")
            matches = resolver.zip_texts(
                str(archive), item.pop("include", "**/*.txt"), target=target
            )
            resolved.extend(
                _inlined_entry(item, str(Path(archive) / relative_id), content, splittable)
                for relative_id, content in matches
            )
        else:
            raise ConfigurationError(f"job.parts[{index}] requires content, path, folder, or zip")
    return resolved


def _inlined_entry(
    template: Mapping[str, Any], part_id: str, content: str, splittable: bool | None
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        key: value
        for key, value in template.items()
        if key not in {"path", "folder", "zip", "include"}
    }
    entry.update(id=part_id, content=content, splittable=splittable)
    return entry


__all__ = [
    "JobSourceResolver",
    "ResolvedSource",
    "job_splittable",
    "part_splittable",
    "resolve_parts_entries",
]
