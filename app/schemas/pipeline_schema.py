from typing import TypedDict

from app.schemas.evidence_schema import ClaimCheckResult, ClaimEvidence


class FactCheckState(TypedDict, total=False):
    text: str
    sentences: list[str]
    claims: list[str]
    rewritten: bool
    evidence: list[ClaimEvidence]
    results: list[ClaimCheckResult]
    report: str
