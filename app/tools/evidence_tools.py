"""Evidence tools bound to the agent."""

from langchain_core.tools import tool

from app.enums import EvidenceSource
from app.schemas.evidence_schema import CheckClaimRequest
from app.services.evidence_service import EvidenceService


@tool(args_schema=CheckClaimRequest)
def check_claim(claim: str, sources: list[EvidenceSource] | None = None, top_k: int = 5) -> dict:
    """Check one factual claim against Wikipedia and web evidence; returns a verdict and the cited sentences."""
    sources = sources or [EvidenceSource.WIKIPEDIA, EvidenceSource.WEB]
    return EvidenceService.check_claim(claim, sources, top_k).model_dump(mode="json")
