
from __future__ import annotations

import os
import struct
import zipfile
from typing import BinaryIO

from lmpool.errors import InvalidSourceError

from lmpool_runs.limits import SourceLimits, check_limit


def preflight_zip(stream: BinaryIO, limits: SourceLimits) -> None:
    size = os.fstat(stream.fileno()).st_size
    check_limit(size, limits.max_file_bytes, "max_file_bytes", "ZIP container")
    stream.seek(max(0, size - 65_557))
    tail = stream.read(65_557)
    offset = tail.rfind(b"PK\x05\x06")
    if offset < 0 or len(tail) - offset < 22:
        raise zipfile.BadZipFile("ZIP end record missing or truncated")
    end_record = struct.unpack_from("<4s4H2LH", tail, offset)
    _, disk, directory_disk, disk_entries, entries, directory_bytes, _, comment = end_record
    if offset + 22 + comment != len(tail):
        raise zipfile.BadZipFile("ZIP end record/comment length mismatch")
    end_position = size - len(tail) + offset
    if end_position >= 20:
        stream.seek(end_position - 20)
        locator = stream.read(20)
        if locator[:4] == b"PK\x06\x07":
            _, locator_disk, zip64_offset, disk_count = struct.unpack("<4sLQL", locator)
            if locator_disk != 0 or disk_count != 1:
                raise InvalidSourceError("Multi-disk ZIP sources are unsupported")
            stream.seek(zip64_offset)
            record = stream.read(56)
            if len(record) != 56 or record[:4] != b"PK\x06\x06":
                raise zipfile.BadZipFile("ZIP64 end record missing or truncated")
            extended = struct.unpack("<4sQ2H2L4Q", record)
            (
                _,
                record_size,
                _,
                _,
                disk,
                directory_disk,
                disk_entries,
                entries,
                directory_bytes,
                _,
            ) = extended
            if record_size != 44 or zip64_offset + 56 != end_position - 20:
                raise zipfile.BadZipFile("Unsupported ZIP64 end record layout")
    if disk or directory_disk or disk_entries != entries:
        raise InvalidSourceError("Multi-disk ZIP sources are unsupported")
    check_limit(entries, limits.max_zip_entries, "max_zip_entries", "ZIP directory")
    check_limit(
        directory_bytes,
        limits.max_zip_metadata_bytes,
        "max_zip_metadata_bytes",
        "ZIP directory",
    )
    stream.seek(0)
