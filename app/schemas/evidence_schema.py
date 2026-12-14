from pydantic import BaseModel, ConfigDict, Field

from app.enums import EvidenceSource, FeverLabel, Verdict


class CheckClaimRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Wikipedia rejects search queries longer than 300 characters.
    claim: str = Field(min_length=1, max_length=300, description="One factual claim to check, as a full sentence.")
    sources: list[EvidenceSource] = Field(
        default=[EvidenceSource.WIKIPEDIA, EvidenceSource.WEB],
        min_length=1,
        description="Where to search for evidence. Use only wikipedia if web search fails.",
    )
    top_k: int = Field(default=5, ge=1, le=10, description="How many of the most relevant sentences to weigh.")


class SourceDocument(BaseModel):
    title: str
    url: str
    text: str
    source: EvidenceSource


class EvidencePassage(BaseModel):
    text: str
    title: str
    url: str
    source: EvidenceSource
    relevance: float
    stance: FeverLabel
    p_supports: float
    p_refutes: float
    p_not_enough_info: float


class ClaimCheckResult(BaseModel):
    claim: str
    verdict: Verdict
    evidence: list[EvidencePassage]
