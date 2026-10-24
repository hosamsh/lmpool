
from __future__ import annotations

import fnmatch
import os
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path

from lmpool.documents import DocumentLimits
from lmpool.errors import ConfigurationError


@dataclass(frozen=True, slots=True)
class TaskLoadLimits:
    document_limits: DocumentLimits = field(default_factory=DocumentLimits)
    max_include_patterns: int = 128
    max_folder_files: int = 10_000
    max_folder_entries: int = 20_000
    max_folder_depth: int = 64
    max_total_bytes: int = 64 * 1024 * 1024
    max_total_nodes: int = 1_000_000
    max_total_expanded_string_bytes: int = 128 * 1024 * 1024
    max_tasks: int = 10_000

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "document_limits":
                if not isinstance(value, DocumentLimits):
                    raise ConfigurationError("document_limits must be DocumentLimits")
            elif type(value) is not int or value < 1:
                raise ConfigurationError(f"{item.name} must be a positive integer")


DEFAULT_TASK_LOAD_LIMITS = TaskLoadLimits()


@dataclass(slots=True)
class TaskExpansionBudget:
    limits: TaskLoadLimits
    nodes: int = 0
    string_bytes: int = 0

    def charge(self, document: object, source: Path) -> None:
        stack = [document]
        while stack:
            value = stack.pop()
            self.nodes += 1
            check_task_limit(self.nodes, self.limits.max_total_nodes, "max_total_nodes", source)
            if isinstance(value, dict):
                for key, child in value.items():
                    stack.extend((key, child))
            elif isinstance(value, list):
                stack.extend(value)
            elif isinstance(value, str):
                self.string_bytes += len(value.encode("utf-8"))
                check_task_limit(
                    self.string_bytes,
                    self.limits.max_total_expanded_string_bytes,
                    "max_total_expanded_string_bytes",
                    source,
                )


def check_task_limit(value: int, limit: int, name: str, source: Path) -> None:
    if value > limit:
        raise ConfigurationError(
            f"Annotation tasks {source}: {name} limit {limit} exceeded ({value})"
        )


def task_files(path: Path, patterns: Sequence[str], limits: TaskLoadLimits) -> tuple[Path, ...]:
    matches: dict[str, Path] = {}
    listings: dict[Path, list[tuple[str, bool]]] = {}
    visited: set[tuple[Path, tuple[str, ...]]] = set()
    entry_count = 0

    def visit(folder: Path, parts: tuple[str, ...]) -> None:
        nonlocal entry_count
        check_task_limit(
            len(folder.relative_to(path).parts),
            limits.max_folder_depth,
            "max_folder_depth",
            folder,
        )
        state = (folder, parts)
        if state in visited:
            return
        visited.add(state)
        if folder not in listings:
            names: list[tuple[str, bool]] = []
            with os.scandir(folder) as entries:
                for entry in entries:
                    is_directory = entry.is_dir(follow_symlinks=False)
                    is_link = entry.is_symlink()
                    if entry.name.startswith("__") and (is_directory or is_link):
                        continue
                    entry_count += 1
                    check_task_limit(
                        entry_count,
                        limits.max_folder_entries,
                        "max_folder_entries",
                        folder,
                    )
                    if is_link and entry.is_dir():
                        continue
                    names.append((entry.name, is_directory))
            listings[folder] = sorted(names)
        recursive = parts[0] == "**"
        if recursive and len(parts) > 1:
            visit(folder, parts[1:])
        for name, is_directory in listings[folder]:
            if not recursive and not fnmatch.fnmatchcase(name, parts[0]):
                continue
            candidate = folder / name
            if is_directory:
                if recursive or len(parts) > 1:
                    visit(candidate, parts if recursive else parts[1:])
            elif len(parts) == 1:
                matches[candidate.relative_to(path).as_posix()] = candidate
                check_task_limit(
                    len(matches),
                    limits.max_folder_files,
                    "max_folder_files",
                    path,
                )

    for pattern in patterns:
        parts = tuple(pattern.split("/"))
        check_task_limit(
            len(parts) - 1,
            limits.max_folder_depth,
            "max_folder_depth (include pattern)",
            path,
        )
        if (
            Path(pattern).is_absolute()
            or "\\" in pattern
            or any(part in {"", ".", ".."} for part in parts)
            or any("**" in part and part != "**" for part in parts)
        ):
            raise ConfigurationError(f"invalid annotation task include pattern: {pattern!r}")
        visit(path, parts)
    return tuple(matches[name] for name in sorted(matches))
