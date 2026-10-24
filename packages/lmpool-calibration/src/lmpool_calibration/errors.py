
from __future__ import annotations


class CalibrationError(ValueError):
    pass


class ReferenceLeakageError(CalibrationError):
    pass


__all__ = ["CalibrationError", "ReferenceLeakageError"]
