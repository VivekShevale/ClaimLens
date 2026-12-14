import pytest
import torch
from pydantic import ValidationError
from tavily import UsageLimitExceededError

from app.config import settings
from app.enums import EvidenceSource, FeverLabel, Verdict
from app.exceptions import SearchLimitError, SearchNotConfiguredError
from app.schemas.evidence_schema import CheckClaimRequest, EvidencePassage, SourceDocument
from app.services.evidence_service import EvidenceService
from app.services.nli_service import NliService
from app.services.rerank_service import RerankService
from app.services.web_search_service import WebSearchService
from app.services.wikipedia_service import WikipediaService

PAGE = SourceDocument(
    title="Eiffel Tower",
    url="https://en.wikipedia.org/wiki/Eiffel_Tower",
    text=(
        "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It is named after Gustave Eiffel.\n"
        "== History ==\n"
        "The tower was built for the 1889 World's Fair. Short line.\n"
        + " ".join(["menu"] * 100)
    ),
    source=EvidenceSource.WIKIPEDIA,
)


def make_passage(p_supports: float, p_refutes: float) -> EvidencePassage:
    return EvidencePassage(
        text="text", title="title", url="url", source=EvidenceSource.WEB, relevance=1.0,
        stance=FeverLabel.SUPPORTS, p_supports=p_supports, p_refutes=p_refutes,
        p_not_enough_info=round(1 - p_supports - p_refutes, 3),
    )


def fake_rerank_score(claim: str, passages: list[str]) -> list[float]:
    return [float(len(passages) - i) for i in range(len(passages))]


def fake_nli_predict(claim: str, evidence: list[str]) -> torch.Tensor:
    return torch.tensor([[0.97, 0.01, 0.02]] + [[0.1, 0.1, 0.8]] * (len(evidence) - 1))


def fake_wikipedia_search(query: str) -> list[SourceDocument]:
    return [PAGE]


def empty_search(query: str) -> list[SourceDocument]:
    return []


class LimitedTavilyClient:
    def search(self, *args: object, **kwargs: object) -> dict:
        raise UsageLimitExceededError("limit")


def test_document_sentences_skips_headings_fragments_and_long_runs() -> None:
    assert EvidenceService.document_sentences(PAGE) == [
        "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
        "It is named after Gustave Eiffel.",
        "The tower was built for the 1889 World's Fair.",
    ]


def test_split_documents_drops_repeated_sentences() -> None:
    sentences = EvidenceService.split_documents([PAGE, PAGE])
    assert len(sentences) == 3
    assert sentences[0].title == "Eiffel Tower"


@pytest.mark.parametrize("probs, verdict", [
    ([(0.9, 0.0)], Verdict.SUPPORTED),
    ([(0.0, 0.97)], Verdict.REFUTED),
    ([(0.0, 0.85)], Verdict.NOT_ENOUGH_EVIDENCE),
    ([(0.0, 0.85), (0.0, 0.82)], Verdict.REFUTED),
    ([(0.9, 0.0), (0.0, 0.97)], Verdict.CONFLICTING),
    ([(0.95, 0.0), (0.0, 0.98), (0.0, 1.0), (0.0, 1.0)], Verdict.REFUTED),
    ([(0.9, 0.0), (0.9, 0.0), (0.0, 0.97)], Verdict.SUPPORTED),
    ([(0.9, 0.0), (0.9, 0.0), (0.0, 0.9), (0.0, 0.9), (0.0, 0.9)], Verdict.CONFLICTING),
    ([(0.5, 0.3)], Verdict.NOT_ENOUGH_EVIDENCE),
    ([], Verdict.NOT_ENOUGH_EVIDENCE),
])
def test_decide_verdict_weighs_both_sides(probs: list[tuple[float, float]], verdict: Verdict) -> None:
    passages = [make_passage(p_supports, p_refutes) for p_supports, p_refutes in probs]
    assert EvidenceService.decide_verdict(passages) == verdict


def test_check_claim_keeps_top_sentences_and_cites_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WikipediaService, "search", fake_wikipedia_search)
    monkeypatch.setattr(RerankService, "score", fake_rerank_score)
    monkeypatch.setattr(NliService, "predict", fake_nli_predict)
    result = EvidenceService.check_claim("The Eiffel Tower is in Paris.", [EvidenceSource.WIKIPEDIA], top_k=2)
    assert result.verdict == Verdict.SUPPORTED
    assert len(result.evidence) == 2
    assert result.evidence[0].stance == FeverLabel.SUPPORTS
    assert result.evidence[0].url == PAGE.url


def test_check_claim_without_evidence_is_not_enough_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WebSearchService, "search", empty_search)
    result = EvidenceService.check_claim("An obscure claim.", [EvidenceSource.WEB], top_k=3)
    assert result.verdict == Verdict.NOT_ENOUGH_EVIDENCE
    assert result.evidence == []


def test_wikipedia_needs_a_contact(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "wikipedia_contact", "")
    WikipediaService.get_client.cache_clear()
    with pytest.raises(SearchNotConfiguredError):
        WikipediaService.get_client()
    WikipediaService.get_client.cache_clear()


def test_web_search_limit_maps_to_search_limit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WebSearchService, "get_client", LimitedTavilyClient)
    with pytest.raises(SearchLimitError):
        WebSearchService.search("claim")


@pytest.mark.parametrize("payload", [
    {"claim": ""},
    {"claim": "x" * 301},
    {"claim": "A claim.", "sources": []},
    {"claim": "A claim.", "sources": ["twitter"]},
    {"claim": "A claim.", "top_k": 0},
    {"claim": "A claim.", "extra": True},
])
def test_check_claim_request_rejects_bad_input(payload: dict) -> None:
    with pytest.raises(ValidationError):
        CheckClaimRequest(**payload)
