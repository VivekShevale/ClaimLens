class AppException(Exception):
    """Base class for all controlled application exceptions."""

    def __init__(self, message: str, status_code: int = 400, error_code: str = "APP_ERROR") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class ModelUnavailableError(AppException):
    """A model or its vocabulary cannot be loaded."""

    def __init__(self, message: str = "A model is not available.") -> None:
        super().__init__(message, status_code=503, error_code="MODEL_UNAVAILABLE")


class DataFileError(AppException):
    """A data file is missing or cannot be read or written."""

    def __init__(self, message: str = "A data file could not be read or written.") -> None:
        super().__init__(message, status_code=500, error_code="DATA_FILE_ERROR")


class DownloadError(AppException):
    """A dataset download failed or its checksum did not match."""

    def __init__(self, message: str = "A dataset could not be downloaded.") -> None:
        super().__init__(message, status_code=502, error_code="DOWNLOAD_FAILED")


class ServiceUnavailableError(AppException):
    """An external service cannot be reached."""

    def __init__(self, message: str = "The service is temporarily unavailable. Please try again later.") -> None:
        super().__init__(message, status_code=503, error_code="SERVICE_UNAVAILABLE")


class ServiceTimeoutError(AppException):
    """An external service took too long to answer."""

    def __init__(self, message: str = "The service took too long to answer. Please try again later.") -> None:
        super().__init__(message, status_code=504, error_code="SERVICE_TIMEOUT")


class UpstreamServiceError(AppException):
    """An external service answered with an error."""

    def __init__(self, message: str = "An external service returned an error.") -> None:
        super().__init__(message, status_code=502, error_code="UPSTREAM_ERROR")


class SearchLimitError(AppException):
    """The web search provider's usage limit was reached."""

    def __init__(self, message: str = "The web search limit was reached. Please try again later.") -> None:
        super().__init__(message, status_code=429, error_code="SEARCH_LIMIT_REACHED")


class SearchNotConfiguredError(AppException):
    """A search source is missing a required setting."""

    def __init__(self, message: str = "Evidence search is not configured. Set WIKIPEDIA_CONTACT in .env.") -> None:
        super().__init__(message, status_code=503, error_code="SEARCH_NOT_CONFIGURED")


class LlmNotConfiguredError(AppException):
    """The LLM has no API key or the key is rejected."""

    def __init__(self, message: str = "The language model is not configured. Set GOOGLE_API_KEY in .env.") -> None:
        super().__init__(message, status_code=503, error_code="LLM_NOT_CONFIGURED")


class LlmRateLimitError(AppException):
    """The LLM provider's rate limit or quota was reached."""

    def __init__(self, message: str = "The language model is busy. Please try again later.") -> None:
        super().__init__(message, status_code=429, error_code="LLM_RATE_LIMITED")
