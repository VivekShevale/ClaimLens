"""Exception handlers: every error becomes the shared failure response with the right status code."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.constants import REQUEST_ID_HEADER
from app.exceptions import AppException
from app.schemas.common_schema import ErrorBody, ErrorDetail, ErrorResponse
from app.utils.log_utils import LogUtils

logger = LogUtils.get_logger(__name__)

HTTP_ERROR_CODES = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}


class ErrorHandlers:
    """Turn every exception into an ErrorResponse; messages are always safe to show the user."""

    @staticmethod
    def build_response(
        request: Request, status_code: int, message: str, code: str, details: list[ErrorDetail] | None = None
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        content = ErrorResponse(
            message=message, error=ErrorBody(code=code, details=details), request_id=request_id
        ).model_dump(mode="json", exclude_none=True)
        # Unexpected errors are answered outside the request ID middleware, so the header is set here too.
        headers = {REQUEST_ID_HEADER: request_id} if request_id else None
        return JSONResponse(status_code=status_code, content=content, headers=headers)

    @staticmethod
    async def handle_app_exception(request: Request, exc: AppException) -> JSONResponse:
        """Expected failures raised by the app: missing model, search limit, LLM busy, ..."""
        log = logger.error if exc.status_code >= 500 else logger.warning
        log("action=api.request status=failed path=%s code=%s", request.url.path, exc.error_code)
        return ErrorHandlers.build_response(request, exc.status_code, exc.message, exc.error_code)

    @staticmethod
    async def handle_validation_exception(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Invalid request body; never echoes the submitted values."""
        details = [
            ErrorDetail(field=".".join(str(part) for part in error["loc"] if part != "body"), message=error["msg"])
            for error in exc.errors()
        ]
        logger.warning("action=api.request status=failed path=%s code=VALIDATION_ERROR", request.url.path)
        return ErrorHandlers.build_response(request, 422, "The request is not valid.", "VALIDATION_ERROR", details)

    @staticmethod
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        """Framework errors such as an unknown path or a wrong method."""
        code = HTTP_ERROR_CODES.get(exc.status_code, "HTTP_ERROR")
        return ErrorHandlers.build_response(request, exc.status_code, str(exc.detail), code)

    @staticmethod
    async def handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
        """Anything else: full traceback to the log, a generic message to the user."""
        logger.exception("action=api.request status=failed path=%s code=INTERNAL_ERROR", request.url.path)
        return ErrorHandlers.build_response(request, 500, "An unexpected error occurred.", "INTERNAL_ERROR")

    @staticmethod
    def register_handlers(app: FastAPI) -> None:
        """Register every handler once, from main.py."""
        app.add_exception_handler(AppException, ErrorHandlers.handle_app_exception)
        app.add_exception_handler(RequestValidationError, ErrorHandlers.handle_validation_exception)
        app.add_exception_handler(StarletteHTTPException, ErrorHandlers.handle_http_exception)
        app.add_exception_handler(Exception, ErrorHandlers.handle_unexpected_exception)
