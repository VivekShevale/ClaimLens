"""Web search through Tavily: pages about a claim with their text."""

from functools import lru_cache

import requests
from tavily import BadRequestError, InvalidAPIKeyError, TavilyClient, UsageLimitExceededError
from tavily.errors import ForbiddenError, KeylessUnsupportedEndpointError, MissingAPIKeyError
from tavily.errors import TimeoutError as TavilyTimeoutError

from app.config import settings
from app.constants import WEB_SEARCH_EXCLUDED_DOMAINS, WEB_SEARCH_MAX_RESULTS
from app.enums import EvidenceSource
from app.exceptions import (
    SearchLimitError,
    SearchNotConfiguredError,
    ServiceTimeoutError,
    ServiceUnavailableError,
    UpstreamServiceError,
)
from app.schemas.evidence_schema import SearchResult, SourceDocument
from app.utils.log_utils import LogUtils
from app.utils.text_utils import TextUtils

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
                exclude_domains=WEB_SEARCH_EXCLUDED_DOMAINS,
                include_raw_content="text",
                timeout=settings.http_timeout_seconds,
                include_usage=True,
            )
        except UsageLimitExceededError as exc:
            logger.warning("action=web.search status=failed reason=usage_limit")
            raise SearchLimitError() from exc
        except (MissingAPIKeyError, KeylessUnsupportedEndpointError) as exc:
            logger.error("action=web.search status=failed reason=%s", type(exc).__name__)
            raise SearchNotConfiguredError("Web search is not configured. Set TAVILY_API_KEY in .env.") from exc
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
    def search(query: str) -> SearchResult:
        """Return the top web pages for a query (full text when Tavily has it, else the snippet) and credits used."""
        response = WebSearchService.run_search(query)
        results = response.get("results", [])
        # A result without a URL cannot be cited, so it is skipped.
        documents = [
            SourceDocument(
                title=result.get("title") or result["url"],
                url=result["url"],
                text=TextUtils.strip_markdown(result.get("raw_content") or result.get("content") or ""),
                source=EvidenceSource.WEB,
            )
            for result in results
            if isinstance(result, dict) and result.get("url")
        ]
        usage = response.get("usage") or {}
        credits = float(usage.get("credits") or 0)
        logger.info(
            "action=web.search status=success pages=%s credits=%s request_id=%s",
            len(documents), credits, response.get("request_id"),
        )
        return SearchResult(documents=documents, requests=1, credits=credits)
