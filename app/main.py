"""Web app: the fact-check page and its API."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.constants import APP_NAME, REQUEST_ID_HEADER
from app.exceptions import ModelUnavailableError
from app.pipeline.fact_check_pipeline import FactCheckPipeline
from app.routes.fact_check_routes import fact_check_router
from app.routes.health_routes import health_router
from app.routes.page_routes import page_router
from app.utils.error_handlers import ErrorHandlers
from app.utils.log_utils import LogUtils
from app.utils.request_utils import RequestIdMiddleware

LogUtils.configure_logging()
logger = LogUtils.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the models before the first request; without them the app still starts and checks return 503."""
    try:
        await asyncio.to_thread(FactCheckPipeline.warm_up)
    except ModelUnavailableError:
        logger.error("action=app.startup status=failed reason=models_unavailable")
    logger.info("action=app.startup status=success")
    yield
    logger.info("action=app.shutdown status=success")


app = FastAPI(
    title=APP_NAME,
    lifespan=lifespan,
    docs_url="/docs" if settings.api_docs_enabled else None,
    redoc_url=None,
    openapi_url="/openapi.json" if settings.api_docs_enabled else None,
)
app.add_middleware(RequestIdMiddleware)
if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", REQUEST_ID_HEADER],
        expose_headers=[REQUEST_ID_HEADER],
    )
ErrorHandlers.register_handlers(app)

app.include_router(page_router)
app.include_router(health_router)
app.include_router(fact_check_router)
