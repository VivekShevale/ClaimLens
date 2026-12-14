"""Web search through Tavily: pages about a claim with their text."""

from functools import lru_cache

import requests
from tavily import BadRequestError, InvalidAPIKeyError, TavilyClient, UsageLimitExceededError
from tavily.errors import ForbiddenError
from tavily.errors import TimeoutError as TavilyTimeoutError

from app.config import settings
from app.constants import WEB_SEARCH_MAX_RESULTS
from app.enums import EvidenceSource
from app.exceptions import SearchLimitError, ServiceTimeoutError, ServiceUnavailableError, UpstreamServiceError
from app.schemas.evidence_schema import SourceDocument
from app.utils.log_utils import LogUtils

logger = LogUtils.get_logger(__name__)


class WebSearchService:
    """Calls Tavily through its official SDK client."""

    @staticmethod
    @lru_cache(maxsize=1)
    def get_client() -> TavilyClient:
        """Create the SDK client once; without an API key it runs in Tavily's keyless mode."""
        api_key = settings.tavily_api_key.get_secret_value() if settings.tavily_api_key else None
        return TavilyClient(api_key=api_key)

    @staticmethod
    def run_search(query: str) -> dict:
        try:
            return WebSearchService.get_client().search(
                query,
                max_results=WEB_SEARCH_MAX_RESULTS,
                include_raw_content="text",
                timeout=settings.http_timeout_seconds,
            )
        except UsageLimitExceededError as exc:
            logger.warning("action=web.search status=failed reason=usage_limit")
            raise SearchLimitError() from exc
        except (InvalidAPIKeyError, ForbiddenError, BadRequestError) as exc:
            logger.error("action=web.search status=failed reason=%s", type(exc).__name__)
            raise UpstreamServiceError() from exc
        except TavilyTimeoutError as exc:
            logger.error("action=web.search status=failed reason=timeout")
            raise ServiceTimeoutError() from exc
        except requests.HTTPError as exc:
            logger.error("action=web.search status=failed status_code=%s", getattr(exc.response, "status_code", None))
            raise UpstreamServiceError() from exc
        except requests.RequestException as exc:
            logger.error("action=web.search status=failed reason=unreachable")
            raise ServiceUnavailableError() from exc

    @staticmethod
    def search(query: str) -> list[SourceDocument]:
        """Return the top web pages for a query: the full page text when Tavily has it, else its snippet."""
        results = WebSearchService.run_search(query).get("results", [])
        documents = [
            SourceDocument(
                title=result.get("title") or result["url"],
                url=result["url"],
                text=result.get("raw_content") or result.get("content", ""),
                source=EvidenceSource.WEB,
            )
            for result in results
        ]
        logger.info("action=web.search status=success pages=%s", len(documents))
        return documents
