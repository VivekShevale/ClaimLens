"""Run tracking: time per pipeline step and LLM tokens through LangChain callbacks, plus search usage."""

import threading
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

from app.constants import TIME_DECIMALS
from app.enums import EvidenceSource
from app.schemas.evidence_schema import SearchCall
from app.schemas.pipeline_schema import RunMetrics, SearchUsage


class RunTracker(UsageMetadataCallbackHandler):
    """Collects one run's step times and token usage; LangGraph hands it to every node and model call."""

    def __init__(self) -> None:
        super().__init__()
        self.lock = threading.Lock()
        self.started = time.perf_counter()
        self.step_starts: dict[UUID, tuple[str, float]] = {}
        self.steps_ms: dict[str, float] = {}
        self.llm_starts: dict[UUID, float] = {}
        self.llm_ms = 0.0
        self.llm_calls = 0

    @staticmethod
    def elapsed_ms(started: float) -> float:
        return (time.perf_counter() - started) * 1000

    def on_chain_start(
        self, serialized: dict[str, Any], inputs: dict[str, Any], *, run_id: UUID,
        metadata: dict[str, Any] | None = None, **kwargs: Any,
    ) -> None:
        """Start timing a graph node."""
        node = (metadata or {}).get("langgraph_node")
        # Prompts and parsers inside a node are chains too; only the node's own run is named after the node.
        if node and kwargs.get("name") == node:
            with self.lock:
                self.step_starts[run_id] = (node, time.perf_counter())

    def finish_step(self, run_id: UUID) -> None:
        with self.lock:
            step = self.step_starts.pop(run_id, None)
            if step:
                node, started = step
                self.steps_ms[node] = self.steps_ms.get(node, 0.0) + RunTracker.elapsed_ms(started)

    def on_chain_end(self, outputs: dict[str, Any], *, run_id: UUID, **kwargs: Any) -> None:
        self.finish_step(run_id)

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self.finish_step(run_id)

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[BaseMessage]], *, run_id: UUID, **kwargs: Any
    ) -> None:
        """Start timing an LLM call."""
        with self.lock:
            self.llm_starts[run_id] = time.perf_counter()

    def finish_llm_call(self, run_id: UUID) -> None:
        with self.lock:
            started = self.llm_starts.pop(run_id, None)
            if started is not None:
                self.llm_ms += RunTracker.elapsed_ms(started)
                self.llm_calls += 1

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        """Add the call's token usage (the parent class sums it per model) and its time."""
        super().on_llm_end(response, run_id=run_id, **kwargs)
        self.finish_llm_call(run_id)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self.finish_llm_call(run_id)

    @staticmethod
    def summarize_searches(calls: list[SearchCall]) -> list[SearchUsage]:
        """Totals per search source; searches are plain API calls, so the pipeline hands them over from its state."""
        usage = []
        for source in EvidenceSource:
            source_calls = [call for call in calls if call.source == source]
            if not source_calls:
                continue
            usage.append(SearchUsage(
                source=source,
                calls=len(source_calls),
                failed_calls=sum(call.failed for call in source_calls),
                requests=sum(call.requests for call in source_calls),
                credits=sum(call.credits for call in source_calls),
                total_ms=round(sum(call.duration_ms for call in source_calls), TIME_DECIMALS),
            ))
        return usage

    def metrics(self, searches: list[SearchCall]) -> RunMetrics:
        """Totals for the run so far, in milliseconds, tokens, requests and credits."""
        with self.lock:
            # The parent class sums usage per model; the run reports the total over all models.
            usages = list(self.usage_metadata.values())
            return RunMetrics(
                total_ms=round(RunTracker.elapsed_ms(self.started), TIME_DECIMALS),
                steps_ms={node: round(ms, TIME_DECIMALS) for node, ms in self.steps_ms.items()},
                llm_calls=self.llm_calls,
                llm_ms=round(self.llm_ms, TIME_DECIMALS),
                input_tokens=sum(usage.get("input_tokens", 0) for usage in usages),
                output_tokens=sum(usage.get("output_tokens", 0) for usage in usages),
                reasoning_tokens=sum(usage.get("output_token_details", {}).get("reasoning", 0) for usage in usages),
                total_tokens=sum(usage.get("total_tokens", 0) for usage in usages),
                searches=RunTracker.summarize_searches(searches),
            )
