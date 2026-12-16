from fastapi import APIRouter, status

from app.helpers.fact_check_helper import FactCheckHelper
from app.schemas.fact_check_schema import FactCheckRequest, FactCheckResponse

fact_check_router = APIRouter(prefix="/api/v1/fact-checks", tags=["Fact checks"])


@fact_check_router.post("", response_model=FactCheckResponse, status_code=status.HTTP_200_OK)
async def check_text(request: FactCheckRequest) -> FactCheckResponse:
    """Find the factual claims in a text and check each against Wikipedia and the web."""
    return await FactCheckHelper.check_text(request)
