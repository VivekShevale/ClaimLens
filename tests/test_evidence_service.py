import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from tavily import UsageLimitExceededError
from tavily.errors import MissingAPIKeyError

from app.config import settings
from app.enums import EvidenceSource, FeverLabel, Verdict
from app.exceptions import SearchLimitError, SearchNotConfiguredError
from app.schemas.evidence_schema import ClaimEvidence, EvidencePassage, SearchResult, SourceDocument
from app.services import rerank_service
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


def fake_wikipedia_search(query: str) -> SearchResult:
    return SearchResult(documents=[PAGE], requests=2)


def empty_search(query: str) -> SearchResult:
    return SearchResult(documents=[], requests=1, credits=1.0)


def limited_search(query: str) -> SearchResult:
    raise SearchLimitError()


def unconfigured_search(query: str) -> SearchResult:
    raise SearchNotConfiguredError()


class FixedSearch:
    """Search that always returns the same documents."""

    def __init__(self, documents: list[SourceDocument]) -> None:
        self.documents = documents

    def search(self, query: str) -> SearchResult:
        return SearchResult(documents=self.documents, requests=1)


class LimitedTavilyClient:
    def search(self, *args: object, **kwargs: object) -> dict:
        raise UsageLimitExceededError("limit")


def test_document_sentences_skips_headings_fragments_and_long_runs() -> None:
    assert EvidenceService.document_sentences(PAGE) == [
        "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
        "It is named after Gustave Eiffel.",
        "The tower was built for the 1889 World's Fair.",
    ]


def test_document_sentences_skips_markdown_headings() -> None:
    page = PAGE.model_copy(update={"text": "## History\nThe tower was built for the 1889 World's Fair."})
    assert EvidenceService.document_sentences(page) == ["The tower was built for the 1889 World's Fair."]


@pytest.mark.parametrize("sentence, quotes", [
    ('A fact-checker rated the claim "The Eiffel Tower is located in Berlin" false.', True),
    ('Posts said "the Eiffel Tower is in Berlin, Germany" last week.', True),
    ("The Eiffel Tower is in Paris, not in Berlin.", False),
    ('The official guide states "the Eiffel Tower is in Paris".', False),
    ('The tower is nicknamed "La dame de fer".', False),
])
def test_quotes_claim_spots_reports_about_the_claim(sentence: str, quotes: bool) -> None:
    claim_words = EvidenceService.content_words("The Eiffel Tower is in Berlin.")
    assert EvidenceService.quotes_claim(sentence, claim_words) is quotes


def test_passage_text_uses_only_wikipedia_titles() -> None:
    web_page = PAGE.model_copy(update={"title": "FALSE: The Eiffel Tower is in Berlin", "source": EvidenceSource.WEB})
    assert EvidenceService.passage_text(PAGE) == f"Eiffel Tower: {PAGE.text}"
    assert EvidenceService.passage_text(web_page) == PAGE.text


def test_gather_evidence_drops_sentences_quoting_the_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    debunk = PAGE.model_copy(update={
        "text": 'Readers asked about "The Eiffel Tower is in Berlin" this week. The tower stands in Paris, France.',
        "source": EvidenceSource.WEB,
    })
    monkeypatch.setattr(WikipediaService, "search", empty_search)
    monkeypatch.setattr(WebSearchService, "search", FixedSearch([debunk]).search)
    evidence = EvidenceService.gather_evidence("The Eiffel Tower is in Berlin.")
    assert [sentence.text for sentence in evidence.sentences] == ["The tower stands in Paris, France."]


def test_wikipedia_sentences_quoting_the_claim_are_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    quote = PAGE.model_copy(update={"text": 'He wrote "The Eiffel Tower is in Berlin" in a satire.'})
    monkeypatch.setattr(WikipediaService, "search", FixedSearch([quote]).search)
    monkeypatch.setattr(WebSearchService, "search", empty_search)
    evidence = EvidenceService.gather_evidence("The Eiffel Tower is in Berlin.")
    assert len(evidence.sentences) == 1


class MalformedTavilyClient:
    def search(self, *args: object, **kwargs: object) -> dict:
        return {"usage": {"credits": 1}, "results": [
            {"title": "No URL", "content": "Some text about the claim."},
            {"url": "https://example.org/a", "title": None, "content": None, "raw_content": None},
        ]}


def test_web_search_skips_results_without_a_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WebSearchService, "get_client", MalformedTavilyClient)
    result = WebSearchService.search("claim")
    assert [(document.url, document.title, document.text) for document in result.documents] == [
        ("https://example.org/a", "https://example.org/a", ""),
    ]
    assert (result.requests, result.credits) == (1, 1.0)


class MissingKeyTavilyClient:
    def search(self, *args: object, **kwargs: object) -> dict:
        raise MissingAPIKeyError()


def test_missing_tavily_key_maps_to_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WebSearchService, "get_client", MissingKeyTavilyClient)
    with pytest.raises(SearchNotConfiguredError):
        WebSearchService.search("claim")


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


def test_evidence_steps_keep_top_sentences_and_cite_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WikipediaService, "search", fake_wikipedia_search)
    monkeypatch.setattr(WebSearchService, "search", empty_search)
    monkeypatch.setattr(RerankService, "score", fake_rerank_score)
    monkeypatch.setattr(NliService, "predict", fake_nli_predict)
    evidence = EvidenceService.gather_evidence("The Eiffel Tower is in Paris.")
    assert len(evidence.sentences) == 3
    ranked = EvidenceService.rank_evidence(evidence, top_k=2)
    assert [sentence.relevance for sentence in ranked.ranked] == [3.0, 2.0]
    result = EvidenceService.weigh_evidence(ranked)
    assert result.verdict == Verdict.SUPPORTED
    assert len(result.evidence) == 2
    assert result.evidence[0].stance == FeverLabel.SUPPORTS
    assert result.evidence[0].url == PAGE.url
    assert result.failed_sources == []


def test_failing_source_is_skipped_and_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WikipediaService, "search", fake_wikipedia_search)
    monkeypatch.setattr(WebSearchService, "search", limited_search)
    evidence = EvidenceService.gather_evidence("The Eiffel Tower is in Paris.")
    assert len(evidence.sentences) == 3
    assert evidence.failed_sources == [EvidenceSource.WEB]
    wikipedia, web = evidence.searches
    assert (wikipedia.source, wikipedia.requests, wikipedia.failed) == (EvidenceSource.WIKIPEDIA, 2, False)
    assert (web.source, web.requests, web.credits, web.failed) == (EvidenceSource.WEB, 1, 0.0, True)
    assert wikipedia.duration_ms >= 0


def test_claim_without_evidence_is_not_enough_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WikipediaService, "search", empty_search)
    monkeypatch.setattr(WebSearchService, "search", limited_search)
    result = EvidenceService.weigh_evidence(EvidenceService.gather_evidence("An obscure claim."))
    assert result.verdict == Verdict.NOT_ENOUGH_EVIDENCE
    assert result.evidence == []


def test_claim_is_not_checked_when_every_source_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WikipediaService, "search", unconfigured_search)
    monkeypatch.setattr(WebSearchService, "search", limited_search)
    result = EvidenceService.weigh_evidence(EvidenceService.gather_evidence("A claim."))
    assert result.verdict == Verdict.NOT_CHECKED
    assert result.failed_sources == [EvidenceSource.WIKIPEDIA, EvidenceSource.WEB]


def test_rank_evidence_without_sentences_skips_the_model() -> None:
    evidence = ClaimEvidence(claim="A claim.")
    assert EvidenceService.rank_evidence(evidence, top_k=3) is evidence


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


def get_model_in_thread(index: int) -> object:
    return RerankService.get_model()


class SlowModel:
    loads = 0

    def __init__(self, model_dir: object) -> None:
        SlowModel.loads += 1
        time.sleep(0.2)


def test_parallel_callers_load_the_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rerank_service, "PairClassifier", SlowModel)
    RerankService.load_model.cache_clear()
    with ThreadPoolExecutor(max_workers=4) as pool:
        models = list(pool.map(get_model_in_thread, range(4)))
    RerankService.load_model.cache_clear()
    assert SlowModel.loads == 1
    assert all(model is models[0] for model in models)
