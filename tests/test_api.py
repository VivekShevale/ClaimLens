from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.enums import EvidenceSource, FeverLabel, Verdict
from app.exceptions import ModelUnavailableError, SearchLimitError
from app.helpers import health_helper
from app.main import app
from app.pipeline.fact_check_pipeline import FactCheckPipeline
from app.schemas.evidence_schema import ClaimCheckResult, EvidencePassage
from app.schemas.pipeline_schema import FactCheckRun, RunMetrics

URL = "https://en.wikipedia.org/wiki/Eiffel_Tower"
METRICS = RunMetrics(
    total_ms=10.0, steps_ms={"find_claims": 2.0}, llm_calls=1, llm_ms=3.0, input_tokens=100, output_tokens=20,
    reasoning_tokens=0, total_tokens=120, searches=[],
)


def make_passage(text: str, p_supports: float, p_refutes: float) -> EvidencePassage:
    return EvidencePassage(
        text=text, title="Eiffel Tower", url=URL, source=EvidenceSource.WIKIPEDIA, relevance=1.0,
        stance=FeverLabel.SUPPORTS if p_supports > p_refutes else FeverLabel.REFUTES,
        p_supports=p_supports, p_refutes=p_refutes, p_not_enough_info=round(1 - p_supports - p_refutes, 3),
    )


def fake_run(text: str) -> FactCheckRun:
    evidence = [make_passage("It stands in Paris.", 0.01, 0.97), make_passage("It is tall.", 0.2, 0.1)]
    result = ClaimCheckResult(claim="The Eiffel Tower is in Berlin.", verdict=Verdict.REFUTED, evidence=evidence)
    return FactCheckRun(report="## Fact-check report", rewritten=True, results=[result], metrics=METRICS)


def no_models_run(text: str) -> FactCheckRun:
    raise ModelUnavailableError()


def search_limit_run(text: str) -> FactCheckRun:
    raise SearchLimitError()


def crashing_run(text: str) -> FactCheckRun:
    raise RuntimeError("secret internal detail")


def skip_warm_up() -> None:
    return None


def failing_warm_up() -> None:
    raise ModelUnavailableError()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(FactCheckPipeline, "warm_up", skip_warm_up)
    monkeypatch.setattr(FactCheckPipeline, "run", fake_run)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_index_page_is_served(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "/api/v1/fact-checks" in response.text


def test_fact_check_returns_results_with_cited_evidence(client: TestClient) -> None:
    response = client.post("/api/v1/fact-checks", json={"text": "  The Eiffel Tower is in Berlin.  "})
    body = response.json()
    assert response.status_code == 200
    assert body["success"] is True
    assert body["request_id"] == response.headers["X-Request-ID"]
    result = body["data"]["results"][0]
    assert result["verdict"] == "refuted"
    assert [passage["text"] for passage in result["cited"]] == ["It stands in Paris."]
    assert len(result["evidence"]) == 2
    assert body["data"]["metrics"]["total_tokens"] == 120


def test_well_formed_request_id_is_kept(client: TestClient) -> None:
    response = client.post("/api/v1/fact-checks", json={"text": "A claim."}, headers={"X-Request-ID": "trace-42"})
    assert response.headers["X-Request-ID"] == "trace-42"
    assert response.json()["request_id"] == "trace-42"
    bad = client.post("/api/v1/fact-checks", json={"text": "A claim."}, headers={"X-Request-ID": "bad id\n"})
    assert bad.headers["X-Request-ID"] != "bad id\n"


@pytest.mark.parametrize("payload, field", [
    ({"text": ""}, "text"),
    ({"text": "   "}, "text"),
    ({"text": "x" * 5001}, "text"),
    ({}, "text"),
    ({"text": "A claim.", "admin": True}, "admin"),
])
def test_invalid_requests_get_422_without_echoing_input(client: TestClient, payload: dict, field: str) -> None:
    response = client.post("/api/v1/fact-checks", json=payload)
    body = response.json()
    assert response.status_code == 422
    assert body["success"] is False
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert [detail["field"] for detail in body["error"]["details"]] == [field]
    assert "xxxxx" not in response.text


def test_app_errors_keep_their_status_and_code(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FactCheckPipeline, "run", no_models_run)
    response = client.post("/api/v1/fact-checks", json={"text": "A claim."})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "MODEL_UNAVAILABLE"
    monkeypatch.setattr(FactCheckPipeline, "run", search_limit_run)
    assert client.post("/api/v1/fact-checks", json={"text": "A claim."}).status_code == 429


def test_unexpected_errors_hide_the_details(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FactCheckPipeline, "run", crashing_run)
    response = client.post("/api/v1/fact-checks", json={"text": "A claim."})
    body = response.json()
    assert response.status_code == 500
    assert body == {
        "success": False, "message": "An unexpected error occurred.", "error": {"code": "INTERNAL_ERROR"},
        "request_id": response.headers["X-Request-ID"],
    }
    assert "secret" not in response.text


def test_unknown_path_uses_the_error_format(client: TestClient) -> None:
    response = client.get("/api/v1/unknown")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


def test_health_reports_configuration(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert set(response.json()["data"]) == {"models", "wikipedia", "web_search", "llm"}


def test_health_is_503_without_models(client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(health_helper, "NLI_MODEL_DIR", tmp_path / "missing")
    response = client.get("/api/v1/health")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "MODEL_UNAVAILABLE"


def test_app_starts_when_models_fail_to_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FactCheckPipeline, "warm_up", failing_warm_up)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        assert test_client.get("/").status_code == 200
