
from __future__ import annotations

import csv
import io
from pathlib import Path

from lmpool.documents import DEFAULT_TABULAR_INPUT_LIMITS, TabularInputLimits

from .cases import HumanJudgment
from .errors import CalibrationError
from .parsing import parse_human_judgment


def load_human_judgments_csv(
    path: str | Path, *, limits: TabularInputLimits = DEFAULT_TABULAR_INPUT_LIMITS
) -> tuple[HumanJudgment, ...]:
    try:
        with Path(path).open("rb") as source:
            body = source.read(limits.max_bytes + 1)
        if len(body) > limits.max_bytes:
            raise CalibrationError(f"judgment CSV exceeds max_bytes={limits.max_bytes}")
        return import_human_judgments_csv(body.decode("utf-8"), limits=limits)
    except (OSError, UnicodeError) as exc:
        raise CalibrationError(f"could not read judgment CSV: {exc}") from exc


def import_human_judgments_csv(
    content: str, *, limits: TabularInputLimits = DEFAULT_TABULAR_INPUT_LIMITS
) -> tuple[HumanJudgment, ...]:
    if len(content) > limits.max_bytes or len(content.encode("utf-8")) > limits.max_bytes:
        raise CalibrationError(f"judgment CSV exceeds max_bytes={limits.max_bytes}")
    try:
        return _parse_csv(content, limits)
    except csv.Error as exc:
        raise CalibrationError(f"invalid judgment CSV: {exc}") from exc


def _parse_csv(content: str, limits: TabularInputLimits) -> tuple[HumanJudgment, ...]:
    reader = csv.DictReader(io.StringIO(content), strict=True)
    if not reader.fieldnames or not {"case_id", "rater_id"} <= set(reader.fieldnames):
        raise CalibrationError("judgment CSV requires case_id and rater_id columns")
    if len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise CalibrationError("judgment CSV contains duplicate columns")
    judgments = []
    for row in reader:
        if len(judgments) >= limits.max_records:
            raise CalibrationError(f"judgment CSV exceeds max_records={limits.max_records}")
        if None in row or any(value is None for value in row.values()):
            raise CalibrationError("judgment CSV has inconsistent column counts")
        document = {key: value for key, value in row.items() if value != ""}
        if "unjudgeable" in document:
            if document["unjudgeable"] not in {"true", "false"}:
                raise CalibrationError("CSV unjudgeable must be true or false")
            document["unjudgeable"] = document["unjudgeable"] == "true"
        judgments.append(parse_human_judgment(document))
    return tuple(judgments)
