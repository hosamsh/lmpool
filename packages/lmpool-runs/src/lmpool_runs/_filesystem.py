
from __future__ import annotations

import fnmatch
import os
import stat
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from lmpool.errors import InvalidSourceError

from lmpool_runs.limits import DEFAULT_SOURCE_LIMITS, SourceLimits, bounded_read, check_limit


class SourceRoot:
    def __init__(self, root: Path) -> None:
        self.root = Path(os.path.abspath(root))

    def resolve(self, path: str | Path) -> Path:
        try:
            resolved = (self.root / path).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise InvalidSourceError(f"Could not resolve source {path}: {exc}") from exc
        if not resolved.is_relative_to(self.root):
            raise InvalidSourceError(f"Path escapes source directory {self.root}: {resolved}")
        return resolved

    @contextmanager
    def _descriptor(self, path: Path, *, directory: bool) -> Iterator[int]:
        if not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd:
            raise InvalidSourceError("Confined sources require descriptor-relative no-follow opens")
        descriptor = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
        try:
            for index, component in enumerate(path.parts[1:]):
                flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                if directory or index < len(path.parts) - 2:
                    flags |= os.O_DIRECTORY
                opened = os.open(component, flags, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = opened
            yield descriptor
        finally:
            os.close(descriptor)

    @contextmanager
    def binary(self, path: str | Path) -> Iterator[BinaryIO]:
        resolved = self.resolve(path)
        try:
            with self._descriptor(resolved, directory=False) as descriptor:
                if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                    raise InvalidSourceError(f"source is not a regular file: {resolved}")
                with os.fdopen(os.dup(descriptor), "rb") as stream:
                    yield stream
        except (OSError, ValueError) as exc:
            raise InvalidSourceError(f"Could not read confined source {resolved}: {exc}") from exc

    def read(self, path: str | Path, *, limit: int, name: str) -> bytes:
        with self.binary(path) as stream:
            check_limit(os.fstat(stream.fileno()).st_size, limit, name, path)
            return bounded_read(stream, limit, name, path)

    def text(
        self,
        path: str | Path,
        *,
        encoding: str = "utf-8",
        limits: SourceLimits = DEFAULT_SOURCE_LIMITS,
    ) -> str:
        try:
            data = self.read(path, limit=limits.max_file_bytes, name="max_file_bytes")
            return data.decode(encoding)
        except UnicodeDecodeError as exc:
            raise InvalidSourceError(f"Could not decode source {path}: {exc}") from exc

    def files(
        self,
        patterns: Sequence[str],
        *,
        limits: SourceLimits = DEFAULT_SOURCE_LIMITS,
    ) -> dict[str, Path]:
        matches: dict[str, Path] = {}
        listings: dict[Path, list[tuple[str, bool, bool]]] = {}
        entry_count = 0
        visited: set[tuple[Path, tuple[str, ...]]] = set()

        def visit(folder: Path, parts: tuple[str, ...], ancestors: frozenset[Path]) -> None:
            nonlocal entry_count
            check_limit(
                len(folder.relative_to(self.root).parts),
                limits.max_folder_depth,
                "max_folder_depth",
                folder,
            )
            resolved = self.resolve(folder)
            if resolved in ancestors:
                raise InvalidSourceError(f"Cyclic folder source: {folder}")
            state = (folder, parts)
            if state in visited:
                return
            visited.add(state)
            if folder not in listings:
                names: list[tuple[str, bool, bool]] = []
                with self._descriptor(resolved, directory=True) as descriptor:
                    with os.scandir(descriptor) as entries:
                        for entry in entries:
                            is_directory = entry.is_dir(follow_symlinks=False)
                            is_link = entry.is_symlink()
                            if entry.name.startswith("__") and (is_directory or is_link):
                                continue
                            entry_count += 1
                            check_limit(
                                entry_count,
                                limits.max_folder_entries,
                                "max_folder_entries",
                                folder,
                            )
                            names.append((entry.name, is_directory, is_link))
                listings[folder] = sorted(names)
            names = listings[folder]
            recursive = parts[0] == "**"
            if recursive and len(parts) > 1:
                visit(folder, parts[1:], ancestors)
            for name, is_directory, is_link in names:
                if not recursive and not fnmatch.fnmatchcase(name, parts[0]):
                    continue
                candidate = folder / name
                if name.startswith("__") and (is_directory or is_link):
                    continue
                target = self.resolve(candidate)
                if target.is_dir():
                    if recursive or len(parts) > 1:
                        visit(candidate, parts if recursive else parts[1:], ancestors | {resolved})
                elif len(parts) == 1:
                    matches[candidate.relative_to(self.root).as_posix()] = candidate
                    check_limit(
                        len(matches),
                        limits.max_folder_files,
                        "max_folder_files",
                        self.root,
                    )

        try:
            for pattern in patterns:
                parts = tuple(pattern.split("/"))
                if (
                    Path(pattern).is_absolute()
                    or "\\" in pattern
                    or ":" in pattern
                    or any(part in {"", ".", ".."} for part in parts)
                    or any("**" in part and part != "**" for part in parts)
                ):
                    raise InvalidSourceError(f"invalid folder include pattern: {pattern!r}")
                visit(self.root, parts, frozenset())
        except (OSError, RuntimeError, ValueError) as exc:
            raise InvalidSourceError(
                f"Could not enumerate folder source {self.root}: {exc}"
            ) from exc
        return matches
