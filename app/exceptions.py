class AppException(Exception):
    """Base class for all controlled application exceptions."""

    def __init__(self, message: str, status_code: int = 400, error_code: str = "APP_ERROR") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class ModelUnavailableError(AppException):
    """The claim filter model or vocabulary cannot be loaded."""

    def __init__(self, message: str = "The claim filter model is not available.") -> None:
        super().__init__(message, status_code=503, error_code="MODEL_UNAVAILABLE")


class DataFileError(AppException):
    """A data file is missing or cannot be read or written."""

    def __init__(self, message: str = "A data file could not be read or written.") -> None:
        super().__init__(message, status_code=500, error_code="DATA_FILE_ERROR")


class DownloadError(AppException):
    """A dataset download failed or its checksum did not match."""

    def __init__(self, message: str = "A dataset could not be downloaded.") -> None:
        super().__init__(message, status_code=502, error_code="DOWNLOAD_FAILED")
