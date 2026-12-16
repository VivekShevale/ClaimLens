"""Fact-check pipeline: a fixed LangGraph flow from text to report, one node per step."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.constants import (
    DEFAULT_MIN_FACTUAL,
    EVIDENCE_TOP_K,
    MAX_CHECKED_CLAIMS,
    MAX_CLAIM_SENTENCES,
    SEARCH_WORKERS,
)
from app.exceptions import (
    AppException,
    LlmNotConfiguredError,
    LlmRateLimitError,
    ServiceTimeoutError,
    ServiceUnavailableError,
    UpstreamServiceError,
)
from app.schemas.pipeline_schema import FactCheckRun, FactCheckState
from app.services.claim_service import ClaimService
from app.services.evidence_service import EvidenceService
from app.services.nli_service import NliService
from app.services.report_service import ReportService
from app.services.rerank_service import RerankService
from app.utils.log_utils import LogUtils
from app.utils.run_tracker import RunTracker

logger = LogUtils.get_logger(__name__)

# Rewriting only improves the claims; without the LLM the sentences are checked as written and the report says so.
LLM_ERRORS = (
    LlmNotConfiguredError,
    LlmRateLimitError,
    ServiceTimeoutError,
    ServiceUnavailableError,
    UpstreamServiceError,
)


class FactCheckPipeline:
    """Finds the claims in a text, checks each against evidence and reports verdicts with sources."""

    @staticmethod
    def find_claims(state: FactCheckState) -> dict:
        """Node: keep the factual sentences, most check-worthy first."""
        claims = ClaimService.find_claims(state["text"], DEFAULT_MIN_FACTUAL, MAX_CLAIM_SENTENCES)
        return {"sentences": [claim.sentence for claim in claims]}

    @staticmethod
    def route_after_find(state: FactCheckState) -> str:
        return "rewrite_claims" if state["sentences"] else "write_report"

    @staticmethod
    def rewrite_claims(state: FactCheckState) -> dict:
        """Node: split compound sentences and resolve pronouns with the LLM."""
        try:
            claims = ClaimService.rewrite_claims(state["text"], state["sentences"])
            rewritten = True
        except LLM_ERRORS as exc:
            logger.warning("action=pipeline.rewrite status=failed reason=%s fallback=sentences", exc.error_code)
            claims = state["sentences"]
            rewritten = False
        return {"claims": claims[:MAX_CHECKED_CLAIMS], "rewritten": rewritten}

    @staticmethod
    def search_evidence(state: FactCheckState) -> dict:
        """Node: search Wikipedia and the web for every claim at once."""
        with ThreadPoolExecutor(max_workers=SEARCH_WORKERS) as pool:
            evidence = list(pool.map(EvidenceService.gather_evidence, state["claims"]))
        return {"evidence": evidence}

    @staticmethod
    def rerank_evidence(state: FactCheckState) -> dict:
        """Node: keep each claim's most relevant sentences."""
        return {"evidence": [EvidenceService.rank_evidence(item, EVIDENCE_TOP_K) for item in state["evidence"]]}

    @staticmethod
    def check_claims(state: FactCheckState) -> dict:
        """Node: weigh each claim's sentences with NLI and give a verdict."""
        return {"results": [EvidenceService.weigh_evidence(item) for item in state["evidence"]]}

    @staticmethod
    def write_report(state: FactCheckState) -> dict:
        """Node: Markdown report built from the verdicts and their evidence."""
        return {"report": ReportService.write_report(state.get("results", []), state.get("rewritten", True))}

    @staticmethod
    @lru_cache(maxsize=1)
    def build_graph() -> CompiledStateGraph:
        """find -> rewrite -> search -> rerank -> check -> report; a text without claims goes straight to the report."""
        graph = StateGraph(FactCheckState)
        graph.add_node("find_claims", FactCheckPipeline.find_claims)
        graph.add_node("rewrite_claims", FactCheckPipeline.rewrite_claims)
        graph.add_node("search_evidence", FactCheckPipeline.search_evidence)
        graph.add_node("rerank_evidence", FactCheckPipeline.rerank_evidence)
        graph.add_node("check_claims", FactCheckPipeline.check_claims)
        graph.add_node("write_report", FactCheckPipeline.write_report)
        graph.add_edge(START, "find_claims")
        graph.add_conditional_edges(
            "find_claims", FactCheckPipeline.route_after_find, ["rewrite_claims", "write_report"]
        )
        graph.add_edge("rewrite_claims", "search_evidence")
        graph.add_edge("search_evidence", "rerank_evidence")
        graph.add_edge("rerank_evidence", "check_claims")
        graph.add_edge("check_claims", "write_report")
        graph.add_edge("write_report", END)
        return graph.compile()

    @staticmethod
    def run(text: str) -> FactCheckRun:
        """Fact-check a text; returns the Markdown report with the run's time and token usage."""
        tracker = RunTracker()
        try:
            state = FactCheckPipeline.build_graph().invoke({"text": text}, config={"callbacks": [tracker]})
        except AppException as exc:
            # The state is lost with the error, so search usage cannot be reported here.
            metrics = tracker.metrics(searches=[])
            logger.error(
                "action=pipeline.run status=failed reason=%s duration_ms=%s steps_ms=%s total_tokens=%s",
                exc.error_code, metrics.total_ms, metrics.steps_ms, metrics.total_tokens,
            )
            raise
        searches = [call for evidence in state.get("evidence", []) for call in evidence.searches]
        metrics = tracker.metrics(searches)
        search_summary = {usage.source.value: usage.model_dump(exclude={"source"}) for usage in metrics.searches}
        verdicts = Counter(result.verdict.value for result in state.get("results", []))
        logger.info(
            "action=pipeline.run status=success duration_ms=%s steps_ms=%s claims=%s verdicts=%s llm_calls=%s "
            "llm_ms=%s input_tokens=%s output_tokens=%s reasoning_tokens=%s total_tokens=%s searches=%s",
            metrics.total_ms, metrics.steps_ms, len(state.get("claims", [])), dict(verdicts), metrics.llm_calls,
            metrics.llm_ms, metrics.input_tokens, metrics.output_tokens, metrics.reasoning_tokens,
            metrics.total_tokens, search_summary,
        )
        return FactCheckRun(
            report=state["report"],
            rewritten=state.get("rewritten", True),
            results=state.get("results", []),
            metrics=metrics,
        )

    @staticmethod
    def warm_up() -> None:
        """Load the models and build the graph, so the first check does not wait for them."""
        ClaimService.get_classifier()
        RerankService.get_model()
        NliService.get_label_order()
        FactCheckPipeline.build_graph()
        logger.info("action=pipeline.warm_up status=success")
