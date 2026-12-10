"""Claim tools bound to the agent."""

from dataclasses import asdict

from langchain_core.tools import tool

from app.schemas.claim_schema import FindClaimsRequest
from app.services.claim_service import ClaimService


@tool(args_schema=FindClaimsRequest)
def find_claims(text: str, min_check_worthy: float = 0.5, top_k: int | None = None) -> list[dict]:
    """Find the check-worthy factual claims in a text, most check-worthy first."""
    return [asdict(claim) for claim in ClaimService.find_claims(text, min_check_worthy, top_k)]
