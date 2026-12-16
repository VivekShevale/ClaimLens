import pytest

from app.config import settings
from app.enums import EvidenceSource, FeverLabel, Verdict
from app.exceptions import LlmNotConfiguredError, LlmRateLimitError, ModelUnavailableError
from app.pipeline.fact_check_pipeline import FactCheckPipeline
from app.schemas.evidence_schema import ClaimCheckResult, ClaimEvidence, EvidencePassage, SearchCall
from app.services.claim_service import Claim, ClaimService
from app.services.evidence_service import EvidenceService
from app.services.llm_service import LlmService
from app.services.report_service import ReportService

TEXT = "Thanks for coming. The Eiffel Tower, finished in 1889, is in Berlin."
SENTENCE = "The Eiffel Tower, finished in 1889, is in Berlin."
CLAIMS = ["The Eiffel Tower was finished in 1889.", "The Eiffel Tower is in Berlin."]
PARIS = "The Eiffel Tower is a wrought-iron lattice tower in Paris."
URL = "https://en.wikipedia.org/wiki/Eiffel_Tower"


def make_passage(text: str, p_supports: float, p_refutes: float, url: str = URL) -> EvidencePassage:
    return EvidencePassage(
        text=text, title="Eiffel Tower", url=url, source=EvidenceSource.WIKIPEDIA, relevance=1.0,
        stance=FeverLabel.SUPPORTS if p_supports > p_refutes else FeverLabel.REFUTES,
        p_supports=p_supports, p_refutes=p_refutes, p_not_enough_info=round(1 - p_supports - p_refutes, 3),
    )


def fake_find_claims(text: str, min_factual: float, top_k: int | None) -> list[Claim]:
    return [Claim(SENTENCE, 0.9, 0.99)]


def no_claims(text: str, min_factual: float, top_k: int | None) -> list[Claim]:
    return []


def fake_rewrite_claims(text: str, sentences: list[str]) -> list[str]:
    return CLAIMS


def busy_rewrite_claims(text: str, sentences: list[str]) -> list[str]:
    raise LlmRateLimitError()


def broken_find_claims(text: str, min_factual: float, top_k: int | None) -> list[Claim]:
    raise ModelUnavailableError()


def fake_gather_evidence(claim: str) -> ClaimEvidence:
    failed = [EvidenceSource.WEB] if "Berlin" in claim else []
    searches = [
        SearchCall(source=EvidenceSource.WIKIPEDIA, duration_ms=10.0, requests=4, credits=0.0, failed=False),
        SearchCall(source=EvidenceSource.WEB, duration_ms=20.0, requests=1, credits=1.0, failed=False),
    ]
    return ClaimEvidence(claim=claim, failed_sources=failed, searches=searches)


def fake_rank_evidence(evidence: ClaimEvidence, top_k: int) -> ClaimEvidence:
    return evidence


def fake_weigh_evidence(evidence: ClaimEvidence) -> ClaimCheckResult:
    if "Berlin" in evidence.claim:
        passages = [make_passage(PARIS, 0.01, 0.97)]
        return ClaimCheckResult(
            claim=evidence.claim, verdict=Verdict.REFUTED, evidence=passages, failed_sources=evidence.failed_sources
        )
    passages = [make_passage("It was completed in 1889.", 0.98, 0.0), make_passage("Unrelated.", 0.1, 0.1)]
    return ClaimCheckResult(claim=evidence.claim, verdict=Verdict.SUPPORTED, evidence=passages)


@pytest.fixture
def fake_services(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ClaimService, "find_claims", fake_find_claims)
    monkeypatch.setattr(ClaimService, "rewrite_claims", fake_rewrite_claims)
    monkeypatch.setattr(EvidenceService, "gather_evidence", fake_gather_evidence)
    monkeypatch.setattr(EvidenceService, "rank_evidence", fake_rank_evidence)
    monkeypatch.setattr(EvidenceService, "weigh_evidence", fake_weigh_evidence)


def test_graph_has_one_node_per_step() -> None:
    graph = FactCheckPipeline.build_graph().get_graph()
    assert list(graph.nodes) == [
        "__start__", "find_claims", "rewrite_claims", "search_evidence",
        "rerank_evidence", "check_claims", "write_report", "__end__",
    ]


def test_pipeline_reports_each_claim_with_its_evidence(fake_services: None) -> None:
    run = FactCheckPipeline.run(TEXT)
    report = run.report
    assert report.startswith("## Fact-check report")
    assert "**Claim:** The Eiffel Tower was finished in 1889.\n**Verdict:** supported" in report
    assert '- "It was completed in 1889." (Eiffel Tower; supports, 98%)' in report
    assert "Unrelated." not in report
    assert f'- "{PARIS}" (Eiffel Tower; refutes, 97%)' in report
    assert "**Note:** Web search failed for this claim." in report
    assert report.count(f"**Sources:** {URL}") == 2
    assert list(run.metrics.steps_ms) == [
        "find_claims", "rewrite_claims", "search_evidence", "rerank_evidence", "check_claims", "write_report",
    ]
    assert run.metrics.total_ms >= sum(run.metrics.steps_ms.values())
    assert run.metrics.llm_calls == 0
    assert [(usage.source, usage.calls, usage.requests, usage.credits) for usage in run.metrics.searches] == [
        (EvidenceSource.WIKIPEDIA, 2, 8, 0.0), (EvidenceSource.WEB, 2, 2, 2.0),
    ]


def test_text_without_claims_skips_the_llm_and_search(fake_services: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ClaimService, "find_claims", no_claims)
    monkeypatch.setattr(ClaimService, "rewrite_claims", busy_rewrite_claims)
    run = FactCheckPipeline.run("Thanks for coming, everyone.")
    assert run.report == "## Fact-check report\n\nThe text has no factual claims to check."
    assert list(run.metrics.steps_ms) == ["find_claims", "write_report"]
    assert run.metrics.searches == []


def test_busy_llm_falls_back_to_the_sentences(fake_services: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ClaimService, "rewrite_claims", busy_rewrite_claims)
    report = FactCheckPipeline.run(TEXT).report
    assert "checked as written" in report
    assert f"**Claim:** {SENTENCE}" in report


def test_broken_claim_model_stops_the_run(fake_services: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ClaimService, "find_claims", broken_find_claims)
    with pytest.raises(ModelUnavailableError):
        FactCheckPipeline.run(TEXT)


def test_report_explains_claims_without_deciding_evidence() -> None:
    results = [
        ClaimCheckResult(claim="A.", verdict=Verdict.NOT_ENOUGH_EVIDENCE, evidence=[make_passage("x", 0.5, 0.3)]),
        ClaimCheckResult(
            claim="B.", verdict=Verdict.NOT_CHECKED, evidence=[],
            failed_sources=[EvidenceSource.WIKIPEDIA, EvidenceSource.WEB],
        ),
    ]
    report = ReportService.write_report(results, rewritten=True)
    assert "**Verdict:** not enough evidence\n**Why:**\n- No retrieved sentence" in report
    assert "**Verdict:** could not be checked\n**Why:**\n- The evidence search failed" in report
    assert "**Note:**" not in report
    assert report.count("**Sources:** none") == 2


def test_report_quotes_both_sides_of_a_conflict() -> None:
    passages = [make_passage("For.", 0.9, 0.0, "https://a"), make_passage("Against.", 0.0, 0.96, "https://b")]
    result = ClaimCheckResult(claim="C.", verdict=Verdict.CONFLICTING, evidence=passages)
    report = ReportService.write_report([result], rewritten=True)
    assert '- "For."' in report and '- "Against."' in report
    assert "**Sources:** https://a, https://b" in report


def test_llm_needs_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "google_api_key", None)
    LlmService.get_chat_model.cache_clear()
    with pytest.raises(LlmNotConfiguredError):
        LlmService.get_chat_model()
    LlmService.get_chat_model.cache_clear()
