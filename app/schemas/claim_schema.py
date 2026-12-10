from pydantic import BaseModel, ConfigDict, Field


class FindClaimsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, description="The text to search for claims.")
    min_check_worthy: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="Lowest check-worthiness to keep, 0 to 1. Use about 0.3 for short posts.",
    )
    top_k: int | None = Field(default=None, ge=1, description="Keep at most this many claims.")
