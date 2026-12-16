from typing import TypedDict

from pydantic import BaseModel

from app.enums import EvidenceSource
from app.schemas.evidence_schema import ClaimCheckResult, ClaimEvidence


class FactCheckState(TypedDict, total=False):
    text: str
    sentences: list[str]
    claims: list[str]
    rewritten: bool
    evidence: list[ClaimEvidence]
    results: list[ClaimCheckResult]
    report: str


class SearchUsage(BaseModel):
    source: EvidenceSource
    calls: int
    failed_calls: int
    requests: int
    credits: float
    total_ms: float


class RunMetrics(BaseModel):
    total_ms: float
    steps_ms: dict[str, float]
    llm_calls: int
    llm_ms: float
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    searches: list[SearchUsage]


class FactCheckRun(BaseModel):
    report: str
    rewritten: bool
    results: list[ClaimCheckResult]
    metrics: RunMetrics
