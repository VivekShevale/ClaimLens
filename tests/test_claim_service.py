import pytest
from pydantic import ValidationError

from app.paths import FINAL_MODEL
from app.services.claim_service import ClaimService
from app.tools.claim_tools import find_claims

SPEECH = (
    "Thank you all for coming here tonight. "
    "Unemployment has doubled since 2019 and the deficit reached 3 trillion dollars. "
    "I believe we can build a better future together."
)


def test_split_sentences_keeps_abbreviations_and_drops_fragments() -> None:
    text = "The U.S. economy grew by 3 percent last year. Thanks! Unemployment fell to 4.5% in 2015."
    assert ClaimService.split_sentences(text) == [
        "The U.S. economy grew by 3 percent last year.",
        "Unemployment fell to 4.5% in 2015.",
    ]


def test_split_sentences_handles_empty_text() -> None:
    assert ClaimService.split_sentences("") == []


@pytest.mark.skipif(not FINAL_MODEL.exists(), reason="final model not trained or downloaded")
def test_find_claims_ranks_factual_claims_above_pleasantries() -> None:
    claims = ClaimService.find_claims(SPEECH, min_check_worthy=0.0, top_k=None)
    assert len(claims) == 3
    assert claims[0].sentence.startswith("Unemployment has doubled")
    scores = [claim.p_check_worthy for claim in claims]
    assert scores == sorted(scores, reverse=True)
    assert ClaimService.find_claims(SPEECH, min_check_worthy=0.5, top_k=1) == claims[:1]


@pytest.mark.skipif(not FINAL_MODEL.exists(), reason="final model not trained or downloaded")
def test_find_claims_tool_returns_plain_dicts() -> None:
    claims = find_claims.invoke({"text": SPEECH, "top_k": 1})
    assert len(claims) == 1
    assert set(claims[0]) == {"sentence", "p_check_worthy", "p_factual"}
    assert claims[0]["sentence"].startswith("Unemployment has doubled")


def test_find_claims_tool_schema_describes_arguments() -> None:
    schema = find_claims.args
    assert set(schema) == {"text", "min_check_worthy", "top_k"}
    assert all(field["description"] for field in schema.values())
    assert find_claims.description.startswith("Find the check-worthy factual claims")


@pytest.mark.parametrize("bad_input", [
    {"text": ""},
    {"text": SPEECH, "min_check_worthy": 1.5},
    {"text": SPEECH, "top_k": 0},
    {"text": SPEECH, "unknown": 1},
])
def test_find_claims_tool_rejects_invalid_input(bad_input: dict) -> None:
    with pytest.raises(ValidationError):
        find_claims.invoke(bad_input)
