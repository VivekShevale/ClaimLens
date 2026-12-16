"""Health check: are the models present and the external services configured?"""

from app.config import settings
from app.exceptions import ModelUnavailableError
from app.paths import FINAL_MODEL, FINAL_VOCAB, NLI_MODEL_DIR, RERANKER_MODEL_DIR
from app.schemas.fact_check_schema import HealthData, HealthResponse
from app.utils.log_utils import LogUtils
from app.utils.request_utils import RequestUtils

logger = LogUtils.get_logger(__name__)


class HealthHelper:
    """Reports what the fact-check needs; external services are not called, so the check stays fast and free."""

    @staticmethod
    async def check() -> HealthResponse:
        """503 without the models, since no check can run; missing keys only weaken the checks."""
        models = all(path.exists() for path in (FINAL_MODEL, FINAL_VOCAB, NLI_MODEL_DIR, RERANKER_MODEL_DIR))
        if not models:
            logger.error("action=health.check status=failed reason=models_missing")
            raise ModelUnavailableError("The fact-check models are not installed.")
        data = HealthData(
            models=models,
            wikipedia=bool(settings.wikipedia_contact),
            # Without a key Tavily runs in its keyless mode with a low limit.
            web_search=settings.tavily_api_key is not None,
            llm=settings.google_api_key is not None,
        )
        return HealthResponse(message="ClaimLens is running.", data=data, request_id=RequestUtils.get_request_id())
