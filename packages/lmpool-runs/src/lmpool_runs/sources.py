
from __future__ import annotations

import fnmatch
import stat
import zipfile
import zlib
from collections.abc import Mapping, Sequence
from copy import copy
from pathlib import Path, PureWindowsPath
from typing import Any, Never

from lmpool.errors import InvalidSourceError
from lmpool.request import Part

from lmpool_runs._archive import preflight_zip
from lmpool_runs._filesystem import SourceRoot
from lmpool_runs.limits import DEFAULT_SOURCE_LIMITS, SourceLimits, bounded_read, check_limit

DEFAULT_INCLUDE_PATTERN = "**/*.txt"


def _fail(message: str, error: Exception | None = None) -> Never:
    if error is None:
        raise InvalidSourceError(message)
    raise InvalidSourceError(message) from error


def normalize_include_patterns(include: str | Sequence[str], source_kind: str) -> tuple[str, ...]:
    patterns = (include,) if isinstance(include, str) else tuple(include)
    if not patterns or not all(isinstance(item, str) and item for item in patterns):
        _fail(f"{source_kind} include must contain non-empty strings")
    return patterns


def is_safe_zip_name(name: str) -> bool:
    components = name.removesuffix("/").split("/")
    return (
        bool(name)
        and "\\" not in name
        and "\0" not in name
        and not PureWindowsPath(name).drive
        and all(component not in {"", ".", ".."} for component in components)
    )


def load_file_part(
    path: str | Path,
    *,
    part_id: str | None = None,
    splittable: bool | None = None,
    metadata: Mapping[str, Any] | None = None,
    encoding: str = "utf-8",
    root: Path | None = None,
    limits: SourceLimits = DEFAULT_SOURCE_LIMITS,
) -> Part:
    file_path = Path(path)
    if root is not None:
        content = SourceRoot(root).text(file_path, encoding=encoding, limits=limits)
        return Part(part_id or file_path.name, content, splittable, metadata or {})
    if not file_path.exists() or not file_path.is_file():
        _fail(f"file source is not a file: {file_path}")
    try:
        selected = file_path.resolve(strict=True)
        content = SourceRoot(selected.parent).text(selected, encoding=encoding, limits=limits)
    except (OSError, UnicodeDecodeError) as error:
        _fail(f"failed to read file source: {file_path}", error)
    return Part(part_id or file_path.name, content, splittable, metadata or {})


def load_folder_parts(
    path: str | Path,
    include: str | Sequence[str] = DEFAULT_INCLUDE_PATTERN,
    splittable: bool | None = None,
    metadata: Mapping[str, Any] | None = None,
    encoding: str = "utf-8",
    *,
    root: Path | None = None,
    limits: SourceLimits = DEFAULT_SOURCE_LIMITS,
) -> list[Part]:
    folder = Path(path)
    try:
        selected = (
            SourceRoot(root).resolve(folder) if root is not None else folder.resolve(strict=True)
        )
    except (OSError, RuntimeError, ValueError) as error:
        _fail(f"Could not resolve folder source: {folder}", error)
    confined = SourceRoot(selected)
    patterns = normalize_include_patterns(include, "folder")
    check_limit(len(patterns), limits.max_include_patterns, "max_include_patterns", folder)
    matches = confined.files(patterns, limits=limits)
    if not matches:
        _fail(f"folder source {folder} matched no files for {patterns!r}")
    result: list[Part] = []
    total = 0
    for part_id, file_path in sorted(matches.items()):
        remaining = limits.max_folder_bytes - total
        cap = min(limits.max_file_bytes, remaining)
        name = "max_file_bytes" if cap == limits.max_file_bytes else "max_folder_bytes"
        data = confined.read(file_path, limit=cap, name=name)
        total += len(data)
        try:
            content = data.decode(encoding)
        except UnicodeDecodeError as error:
            _fail(f"Could not decode source {file_path}: {error}", error)
        result.append(Part(part_id, content, splittable, metadata or {}))
    return result


def load_zip_parts(
    path: str | Path,
    include: str | Sequence[str] = DEFAULT_INCLUDE_PATTERN,
    splittable: bool | None = None,
    metadata: Mapping[str, Any] | None = None,
    encoding: str = "utf-8",
    *,
    root: Path | None = None,
    limits: SourceLimits = DEFAULT_SOURCE_LIMITS,
) -> list[Part]:
    archive_path = Path(path)
    if root is None and (not archive_path.exists() or not archive_path.is_file()):
        _fail(f"zip source is not a file: {archive_path}")
    patterns = normalize_include_patterns(include, "zip")
    check_limit(len(patterns), limits.max_include_patterns, "max_include_patterns", archive_path)
    try:
        selected = archive_path if root is not None else archive_path.resolve(strict=True)
        stream = SourceRoot(root or selected.parent).binary(selected)
        with stream as source:
            preflight_zip(source, limits)
            with zipfile.ZipFile(source) as archive:
                return _zip_parts(archive, patterns, splittable, metadata, encoding, limits)
    except (zipfile.BadZipFile, OSError, EOFError, NotImplementedError, zlib.error) as error:
        _fail(f"invalid zip source archive {archive_path}: {error}", error)


def _zip_parts(
    archive: zipfile.ZipFile,
    patterns: Sequence[str],
    splittable: bool | None,
    metadata: Mapping[str, Any] | None,
    encoding: str,
    limits: SourceLimits,
) -> list[Part]:
    result: list[Part] = []
    total = 0
    entries = archive.infolist()
    check_limit(len(entries), limits.max_zip_entries, "max_zip_entries", archive.filename)
    for info in entries:
        if info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
            _fail(
                f"zip source entry {info.filename!r} has unsupported compression "
                f"{info.compress_type}; use stored or deflated ZIP members"
            )
        check_limit(
            info.file_size,
            limits.max_zip_entry_bytes,
            "max_zip_entry_bytes",
            info.filename,
        )
        total += info.file_size
        check_limit(total, limits.max_zip_decompressed_bytes, "max_zip_decompressed_bytes", "ZIP")
    entries = sorted(entries, key=lambda item: item.filename)
    seen: set[str] = set()
    for info in entries:
        if not is_safe_zip_name(info.orig_filename) or stat.S_ISLNK(info.external_attr >> 16):
            _fail(f"zip source contains unsafe entry: {info.filename!r}")
        canonical_name = info.filename.removesuffix("/")
        if canonical_name in seen:
            _fail(f"zip source contains duplicate entry: {info.filename!r}")
        seen.add(canonical_name)
    actual_total = 0
    for info in entries:
        if info.is_dir() or not any(_zip_matches(info.filename, pattern) for pattern in patterns):
            continue
        cap = min(limits.max_zip_entry_bytes, limits.max_zip_decompressed_bytes - actual_total)
        try:
            read_info = copy(info)
            read_info.file_size = cap + 1
            with archive.open(read_info) as member:
                data = bounded_read(member, cap, "ZIP decompressed bytes", info.filename)
            if len(data) != info.file_size:
                _fail(f"zip source entry size mismatch: {info.filename}")
            actual_total += len(data)
            content = data.decode(encoding)
        except (OSError, UnicodeDecodeError, RuntimeError) as error:
            _fail(f"failed to read zip source entry: {info.filename}: {error}", error)
        result.append(Part(info.filename, content, splittable, metadata or {}))
    if not result:
        _fail(f"zip source {archive.filename} matched no files for {patterns!r}")
    return result


def _zip_matches(name: str, pattern: str) -> bool:
    normalized = name.lstrip("/")
    expected = pattern.lstrip("/")
    return fnmatch.fnmatchcase(normalized, expected) or (
        expected.startswith("**/") and fnmatch.fnmatchcase(normalized, expected[3:])
    )


__all__ = [
    "DEFAULT_INCLUDE_PATTERN",
    "is_safe_zip_name",
    "load_file_part",
    "load_folder_parts",
    "load_zip_parts",
    "normalize_include_patterns",
]
