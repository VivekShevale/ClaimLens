from pydantic import BaseModel, Field


class SentenceClaims(BaseModel):
    index: int = Field(description="The number of the sentence these claims come from.")
    claims: list[str] = Field(description="The sentence's checkable facts, each a full sentence standing on its own.")


class RewrittenClaims(BaseModel):
    sentences: list[SentenceClaims] = Field(description="One entry for every numbered sentence, in order.")
