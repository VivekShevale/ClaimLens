"""Fact-check requests: run the pipeline off the event loop and shape the response."""

import asyncio

from app.constants import MAX_CONCURRENT_CHECKS
from app.pipeline.fact_check_pipeline import FactCheckPipeline
from app.schemas.evidence_schema import ClaimCheckResult
from app.schemas.fact_check_schema import ClaimResult, FactCheckData, FactCheckRequest, FactCheckResponse
from app.services.report_service import ReportService
from app.utils.request_utils import RequestUtils

# Shared by every request in this worker; extra requests wait here instead of all loading the GPU at once.
CHECK_SLOTS = asyncio.Semaphore(MAX_CONCURRENT_CHECKS)


class FactCheckHelper:
    """Runs a fact-check for the API."""

    @staticmethod
    def to_claim_result(result: ClaimCheckResult) -> ClaimResult:
        return ClaimResult(**result.model_dump(), cited=ReportService.deciding_passages(result))

    @staticmethod
    async def check_text(request: FactCheckRequest) -> FactCheckResponse:
        """Check the text's claims; the pipeline blocks (models, sync SDKs), so it runs in a thread."""
        async with CHECK_SLOTS:
            run = await asyncio.to_thread(FactCheckPipeline.run, request.text)
        data = FactCheckData(
            report=run.report,
            rewritten=run.rewritten,
            results=[FactCheckHelper.to_claim_result(result) for result in run.results],
            metrics=run.metrics,
        )
        return FactCheckResponse(
            message="Fact-check completed.", data=data, request_id=RequestUtils.get_request_id()
        )
