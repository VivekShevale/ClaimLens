from pydantic import BaseModel

from app.enums import EvidenceSource, FeverLabel, Verdict


class SourceDocument(BaseModel):
    title: str
    url: str
    text: str
    source: EvidenceSource


class SearchResult(BaseModel):
    documents: list[SourceDocument]
    requests: int
    credits: float = 0.0


class SearchCall(BaseModel):
    source: EvidenceSource
    duration_ms: float
    requests: int
    credits: float
    failed: bool


class RankedSentence(SourceDocument):
    relevance: float


class EvidencePassage(RankedSentence):
    stance: FeverLabel
    p_supports: float
    p_refutes: float
    p_not_enough_info: float


class ClaimEvidence(BaseModel):
    claim: str
    sentences: list[SourceDocument] = []
    ranked: list[RankedSentence] = []
    failed_sources: list[EvidenceSource] = []
    searches: list[SearchCall] = []


class ClaimCheckResult(BaseModel):
    claim: str
    verdict: Verdict
    evidence: list[EvidencePassage]
    failed_sources: list[EvidenceSource] = []
