from pydantic import BaseModel, ConfigDict, Field

from app.constants import MAX_TEXT_CHARS
from app.schemas.evidence_schema import ClaimCheckResult, EvidencePassage
from app.schemas.pipeline_schema import RunMetrics


class FactCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS, description="The text to fact-check.")


class ClaimResult(ClaimCheckResult):
    cited: list[EvidencePassage]


class FactCheckData(BaseModel):
    report: str
    rewritten: bool
    results: list[ClaimResult]
    metrics: RunMetrics


class FactCheckResponse(BaseModel):
    success: bool = True
    message: str
    data: FactCheckData
    request_id: str | None = None


class HealthData(BaseModel):
    models: bool
    wikipedia: bool
    web_search: bool
    llm: bool


class HealthResponse(BaseModel):
    success: bool = True
    message: str
    data: HealthData
    request_id: str | None = None
