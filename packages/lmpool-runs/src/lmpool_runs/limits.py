
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import IO

from lmpool.errors import ConfigurationError, InvalidSourceError


@dataclass(frozen=True, slots=True)
class SourceLimits:
    max_file_bytes: int = 16 * 1024 * 1024
    max_include_patterns: int = 128
    max_folder_files: int = 10_000
    max_folder_entries: int = 20_000
    max_folder_depth: int = 64
    max_folder_bytes: int = 64 * 1024 * 1024
    max_zip_entries: int = 10_000
    max_zip_metadata_bytes: int = 4 * 1024 * 1024
    max_zip_entry_bytes: int = 16 * 1024 * 1024
    max_zip_decompressed_bytes: int = 64 * 1024 * 1024
    max_resolved_bytes: int = 128 * 1024 * 1024

    def __post_init__(self) -> None:
        _validate_limits(self)


def _validate_limits(limits: SourceLimits) -> None:
    for field in fields(limits):
        value = getattr(limits, field.name)
        if type(value) is not int or value < 1:
            raise ConfigurationError(f"{field.name} must be a positive integer")


DEFAULT_SOURCE_LIMITS = SourceLimits()


def check_limit(value: int, limit: int, name: str, source: object) -> None:
    if value > limit:
        raise InvalidSourceError(f"Source {source}: {name} limit {limit} exceeded ({value})")


def bounded_read(stream: IO[bytes], limit: int, name: str, source: object) -> bytes:
    data = stream.read(limit + 1)
    check_limit(len(data), limit, name, source)
    return data
