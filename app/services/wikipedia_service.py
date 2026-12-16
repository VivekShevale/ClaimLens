"""Wikipedia: search for pages about a claim and fetch their plain text."""

from functools import lru_cache
from urllib.parse import quote

import httpx

from app.config import settings
from app.constants import WIKIPEDIA_API_URL, WIKIPEDIA_PAGE_URL, WIKIPEDIA_SEARCH_LIMIT, WIKIPEDIA_USER_AGENT
from app.enums import EvidenceSource
from app.exceptions import (
    SearchNotConfiguredError,
    ServiceTimeoutError,
    ServiceUnavailableError,
    UpstreamServiceError,
)
from app.schemas.evidence_schema import SearchResult, SourceDocument
from app.utils.log_utils import LogUtils

logger = LogUtils.get_logger(__name__)


class WikipediaService:
    """Calls the MediaWiki API, which has no official Python SDK."""

    @staticmethod
    @lru_cache(maxsize=1)
    def get_client() -> httpx.Client:
        """Create the HTTP client once."""
        if not settings.wikipedia_contact:
            logger.error("action=wikipedia.client status=failed reason=missing_contact")
            raise SearchNotConfiguredError()
        user_agent = WIKIPEDIA_USER_AGENT.format(settings.wikipedia_contact, httpx.__version__)
        return httpx.Client(headers={"User-Agent": user_agent}, timeout=settings.http_timeout_seconds)

    @staticmethod
    def get_json(params: dict[str, str | int]) -> dict:
        """Run one MediaWiki query and return its JSON body."""
        query = {"action": "query", "format": "json", "formatversion": 2, **params}
        try:
            response = WikipediaService.get_client().get(WIKIPEDIA_API_URL, params=query)
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException as exc:
            logger.error("action=wikipedia.query status=failed reason=timeout")
            raise ServiceTimeoutError() from exc
        except httpx.HTTPStatusError as exc:
            logger.error("action=wikipedia.query status=failed status_code=%s", exc.response.status_code)
            raise UpstreamServiceError() from exc
        except httpx.TransportError as exc:
            logger.error("action=wikipedia.query status=failed reason=unreachable")
            raise ServiceUnavailableError() from exc
        except ValueError as exc:
            logger.error("action=wikipedia.query status=failed reason=invalid_json")
            raise UpstreamServiceError() from exc

    @staticmethod
    def search_titles(query: str) -> list[str]:
        data = WikipediaService.get_json({"list": "search", "srsearch": query, "srlimit": WIKIPEDIA_SEARCH_LIMIT})
        return [hit["title"] for hit in data.get("query", {}).get("search", [])]

    @staticmethod
    def get_page_text(title: str) -> str:
        """Return the page's plain text, or an empty string when the page has none."""
        data = WikipediaService.get_json({"prop": "extracts", "explaintext": 1, "redirects": 1, "titles": title})
        pages = data.get("query", {}).get("pages", [])
        return pages[0].get("extract", "") if pages else ""

    @staticmethod
    def search(query: str) -> SearchResult:
        """Return the top Wikipedia pages for a query as plain-text documents, with the number of API requests."""
        documents = []
        titles = WikipediaService.search_titles(query)
        for title in titles:
            text = WikipediaService.get_page_text(title)
            if text:
                url = WIKIPEDIA_PAGE_URL.format(quote(title.replace(" ", "_")))
                documents.append(SourceDocument(title=title, url=url, text=text, source=EvidenceSource.WIKIPEDIA))
        # One request finds the titles, then one per page fetches its text.
        requests = 1 + len(titles)
        logger.info("action=wikipedia.search status=success pages=%s requests=%s", len(documents), requests)
        return SearchResult(documents=documents, requests=requests)
