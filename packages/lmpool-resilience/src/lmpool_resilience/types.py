
from __future__ import annotations

from enum import StrEnum

__all__ = ["FailureKind"]


class FailureKind(StrEnum):
    TRANSIENT = "transient"
    STRUCTURAL = "structural"
    REJECTED = "rejected"
