from fastapi import APIRouter
from fastapi.responses import FileResponse

from app.paths import INDEX_PAGE

page_router = APIRouter(tags=["Pages"])


@page_router.get("/", response_class=FileResponse, include_in_schema=False)
async def index_page() -> FileResponse:
    """The fact-check web page."""
    return FileResponse(INDEX_PAGE, media_type="text/html")
