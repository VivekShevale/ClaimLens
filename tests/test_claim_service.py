import pytest
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from app.paths import FINAL_MODEL
from app.schemas.claim_schema import RewrittenClaims, SentenceClaims
from app.services.claim_service import ClaimService
from app.services.llm_service import LlmService

SPEECH = (
    "Thank you all for coming here tonight. "
    "Unemployment has doubled since 2019 and the deficit reached 3 trillion dollars. "
    "I believe we can build a better future together."
)


@pytest.mark.skipif(not FINAL_MODEL.exists(), reason="final model not trained or downloaded")
def test_find_claims_ranks_factual_claims_above_pleasantries() -> None:
    claims = ClaimService.find_claims(SPEECH, min_factual=0.0, top_k=None)
    assert len(claims) == 3
    assert claims[0].sentence.startswith("Unemployment has doubled")
    scores = [claim.p_check_worthy for claim in claims]
    assert scores == sorted(scores, reverse=True)
    assert ClaimService.find_claims(SPEECH, min_factual=0.3, top_k=1) == claims[:1]


@pytest.mark.skipif(not FINAL_MODEL.exists(), reason="final model not trained or downloaded")
def test_find_claims_keeps_general_facts_and_drops_pleasantries() -> None:
    text = (
        "Good evening everyone, it's great to be here. The Eiffel Tower was completed in 1889 and it stands in "
        "Berlin. Marie Curie was the first woman to win a Nobel Prize. I think we all deserve a better future."
    )
    sentences = [claim.sentence for claim in ClaimService.find_claims(text, min_factual=0.3, top_k=None)]
    assert sentences == [
        "The Eiffel Tower was completed in 1889 and it stands in Berlin.",
        "Marie Curie was the first woman to win a Nobel Prize.",
    ]


SENTENCES = [
    "The Eiffel Tower was completed in 1889 and it stands in Berlin.",
    "He was born in 1832.",
    "Experts say the economy will grow next year.",
]


class FakeLlm:
    """Stands in for Gemini: returns a prepared reply and records the prompt."""

    def __init__(self, reply: RewrittenClaims) -> None:
        self.reply = reply
        self.messages: list[BaseMessage] = []

    def invoke_structured(self, messages: list[BaseMessage], schema: type[BaseModel]) -> BaseModel:
        self.messages = messages
        return self.reply


def test_rewrite_claims_splits_resolves_and_drops(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLlm(RewrittenClaims(sentences=[
        SentenceClaims(index=1, claims=["The Eiffel Tower was completed in 1889.", "The Eiffel Tower is in Berlin."]),
        SentenceClaims(index=2, claims=["Gustave Eiffel was born in 1832."]),
        SentenceClaims(index=3, claims=[]),
    ]))
    monkeypatch.setattr(LlmService, "invoke_structured", llm.invoke_structured)
    claims = ClaimService.rewrite_claims("Some text.", SENTENCES)
    assert claims == [
        "The Eiffel Tower was completed in 1889.",
        "The Eiffel Tower is in Berlin.",
        "Gustave Eiffel was born in 1832.",
    ]
    assert "2. He was born in 1832." in llm.messages[1].content
    assert "<text>\nSome text.\n</text>" in llm.messages[1].content


def test_rewrite_claims_keeps_skipped_sentences_and_drops_bad_claims(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLlm(RewrittenClaims(sentences=[
        SentenceClaims(index=1, claims=["  ", "x" * 301, SENTENCES[0], SENTENCES[0]]),
        SentenceClaims(index=7, claims=["Not one of the sentences."]),
    ]))
    monkeypatch.setattr(LlmService, "invoke_structured", llm.invoke_structured)
    assert ClaimService.rewrite_claims("Some text.", SENTENCES[:2]) == SENTENCES[:2]


def test_rewrite_claims_keeps_a_sentence_whose_claims_are_all_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLlm(RewrittenClaims(sentences=[SentenceClaims(index=1, claims=["x" * 301, " "])]))
    monkeypatch.setattr(LlmService, "invoke_structured", llm.invoke_structured)
    assert ClaimService.rewrite_claims("Some text.", SENTENCES[:1]) == SENTENCES[:1]


def test_rewrite_claims_reads_zero_based_and_repeated_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLlm(RewrittenClaims(sentences=[
        SentenceClaims(index=0, claims=["The Eiffel Tower was completed in 1889."]),
        SentenceClaims(index=0, claims=["The Eiffel Tower is in Berlin."]),
        SentenceClaims(index=1, claims=["Gustave Eiffel was born in 1832."]),
    ]))
    monkeypatch.setattr(LlmService, "invoke_structured", llm.invoke_structured)
    assert ClaimService.rewrite_claims("Some text.", SENTENCES[:2]) == [
        "The Eiffel Tower was completed in 1889.",
        "The Eiffel Tower is in Berlin.",
        "Gustave Eiffel was born in 1832.",
    ]

