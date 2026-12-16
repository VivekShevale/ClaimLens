"""Request IDs: one per request, in the response header, the response body and the error responses."""

import uuid
from contextvars import ContextVar
from functools import partial

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.constants import REQUEST_ID_HEADER, REQUEST_ID_RE

REQUEST_ID: ContextVar[str | None] = ContextVar("request_id", default=None)


class RequestUtils:
    """Read the current request's ID anywhere in the request's code."""

    @staticmethod
    def get_request_id() -> str | None:
        return REQUEST_ID.get()

    @staticmethod
    def choose_request_id(scope: Scope) -> str:
        """Keep a caller's well-formed ID so one request can be traced across services; otherwise make one."""
        for name, value in scope.get("headers", []):
            if name.decode("latin-1").lower() == REQUEST_ID_HEADER.lower():
                incoming = value.decode("latin-1")
                if REQUEST_ID_RE.fullmatch(incoming):
                    return incoming
        return uuid.uuid4().hex


class RequestIdMiddleware:
    """Pure ASGI middleware: gives each HTTP request an ID and returns it in the X-Request-ID header."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def send_with_request_id(self, send: Send, request_id: str, message: Message) -> None:
        if message["type"] == "http.response.start":
            headers = MutableHeaders(scope=message)
            if REQUEST_ID_HEADER not in headers:
                headers.append(REQUEST_ID_HEADER, request_id)
        await send(message)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = RequestUtils.choose_request_id(scope)
        # The scope state outlives this middleware, so the error handler for unexpected errors can still read it.
        scope.setdefault("state", {})["request_id"] = request_id
        REQUEST_ID.set(request_id)
        await self.app(scope, receive, partial(self.send_with_request_id, send, request_id))
