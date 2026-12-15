"""LLM: Gemini chat model with structured output, through LangChain's Google integration."""

from functools import lru_cache

from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelConnectionError,
    ModelError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelTimeoutError,
    OutputParserException,
)
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from app.config import settings
from app.constants import LLM_TEMPERATURE
from app.exceptions import (
    LlmNotConfiguredError,
    LlmRateLimitError,
    ServiceTimeoutError,
    ServiceUnavailableError,
    UpstreamServiceError,
)
from app.utils.log_utils import LogUtils

logger = LogUtils.get_logger(__name__)


class LlmService:
    """The only code that calls the LLM provider."""

    @staticmethod
    @lru_cache(maxsize=1)
    def get_chat_model() -> ChatGoogleGenerativeAI:
        """Create the chat model once."""
        if settings.google_api_key is None:
            logger.error("action=llm.client status=failed reason=missing_api_key")
            raise LlmNotConfiguredError()
        return ChatGoogleGenerativeAI(
            model=settings.llm_model,
            google_api_key=settings.google_api_key,
            temperature=LLM_TEMPERATURE,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    @staticmethod
    def invoke_structured(messages: list[BaseMessage], schema: type[BaseModel]) -> BaseModel:
        """Send the messages to the model and parse its reply into the schema."""
        model = LlmService.get_chat_model().with_structured_output(schema)
        try:
            reply = model.invoke(messages)
        except (ModelAuthenticationError, ModelPermissionDeniedError) as exc:
            logger.error("action=llm.invoke status=failed reason=%s", type(exc).__name__)
            raise LlmNotConfiguredError() from exc
        except ModelRateLimitError as exc:
            logger.warning("action=llm.invoke status=failed reason=rate_limit")
            raise LlmRateLimitError() from exc
        except ModelTimeoutError as exc:
            logger.error("action=llm.invoke status=failed reason=timeout")
            raise ServiceTimeoutError() from exc
        except ModelConnectionError as exc:
            logger.error("action=llm.invoke status=failed reason=unreachable")
            raise ServiceUnavailableError() from exc
        except ModelError as exc:
            logger.error("action=llm.invoke status=failed reason=%s", type(exc).__name__)
            raise UpstreamServiceError() from exc
        except OutputParserException as exc:
            logger.error("action=llm.invoke status=failed reason=unparsable_reply")
            raise UpstreamServiceError() from exc
        if reply is None:
            logger.error("action=llm.invoke status=failed reason=empty_reply")
            raise UpstreamServiceError()
        logger.info("action=llm.invoke status=success schema=%s", schema.__name__)
        return reply
