
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from lmpool_adjudication import parse_ballot_evidence

from .models import AnalysisBallot


def parse_ballot(document: Mapping[str, Any], *, case_id: str) -> AnalysisBallot:
    evidence = parse_ballot_evidence(document)
    return AnalysisBallot(
        case_id=case_id,
        ballot_id=evidence.ballot_id,
        match_id=evidence.match_id,
        candidate_a=evidence.candidate_a,
        candidate_b=evidence.candidate_b,
        judge_id=evidence.judge_id,
        judge_identity=evidence.judge_identity,
        order=evidence.order,
        verdict=evidence.verdict,
        recused=evidence.recused,
        panel=evidence.panel,
        actual_models=evidence.actual_models,
        raw=evidence.raw,
        recusal_reason=evidence.recusal_reason,
    )
