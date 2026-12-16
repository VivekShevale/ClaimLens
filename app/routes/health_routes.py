from fastapi import APIRouter, status

from app.helpers.health_helper import HealthHelper
from app.schemas.fact_check_schema import HealthResponse

health_router = APIRouter(prefix="/api/v1/health", tags=["Health"])


@health_router.get("", response_model=HealthResponse, status_code=status.HTTP_200_OK)
async def check_health() -> HealthResponse:
    """Whether the models are installed and the external services configured."""
    return await HealthHelper.check()
