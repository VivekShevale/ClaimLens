from typing import TypedDict

from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from app.cli import format_metrics
from app.enums import EvidenceSource
from app.schemas.evidence_schema import SearchCall
from app.utils.run_tracker import RunTracker

REPLY = AIMessage(
    content="done",
    response_metadata={"model_name": "fake-model"},
    usage_metadata={
        "input_tokens": 120, "output_tokens": 30, "total_tokens": 150, "output_token_details": {"reasoning": 10},
    },
)


SEARCHES = [
    SearchCall(source=EvidenceSource.WIKIPEDIA, duration_ms=200.0, requests=4, credits=0.0, failed=False),
    SearchCall(source=EvidenceSource.WEB, duration_ms=1000.0, requests=1, credits=1.0, failed=False),
    SearchCall(source=EvidenceSource.WIKIPEDIA, duration_ms=300.0, requests=3, credits=0.0, failed=False),
    SearchCall(source=EvidenceSource.WEB, duration_ms=500.0, requests=1, credits=0.0, failed=True),
]


class SketchState(TypedDict, total=False):
    answer: str


def ask_model(state: SketchState) -> dict:
    # No config is passed on: the model must still report to the run's callbacks.
    model = GenericFakeChatModel(messages=iter([REPLY]))
    return {"answer": model.invoke("question").text}


def format_answer(state: SketchState) -> dict:
    return {"answer": state["answer"].upper()}


def build_sketch_graph() -> object:
    graph = StateGraph(SketchState)
    graph.add_node("ask_model", ask_model)
    graph.add_node("format_answer", format_answer)
    graph.add_edge(START, "ask_model")
    graph.add_edge("ask_model", "format_answer")
    graph.add_edge("format_answer", END)
    return graph.compile()


def test_tracker_times_each_node_and_counts_tokens() -> None:
    tracker = RunTracker()
    state = build_sketch_graph().invoke({}, config={"callbacks": [tracker]})
    metrics = tracker.metrics(searches=[])
    assert state["answer"] == "DONE"
    assert list(metrics.steps_ms) == ["ask_model", "format_answer"]
    assert metrics.llm_calls == 1
    assert (metrics.input_tokens, metrics.output_tokens, metrics.reasoning_tokens, metrics.total_tokens) == (
        120, 30, 10, 150,
    )
    assert metrics.total_ms >= metrics.llm_ms


def test_format_metrics_is_one_line_for_time_and_one_for_tokens() -> None:
    tracker = RunTracker()
    build_sketch_graph().invoke({}, config={"callbacks": [tracker]})
    lines = format_metrics(tracker.metrics(searches=SEARCHES)).splitlines()
    assert lines[0].startswith("Time: ") and "ask_model" in lines[0] and "format_answer" in lines[0]
    assert lines[1].startswith("Tokens: 1 LLM call(s)") and "120 in, 30 out (10 reasoning), 150 total" in lines[1]
    assert lines[2] == (
        "Search: wikipedia 2 search(es), 7 request(s), 0 credit(s), 0.5 s; "
        "web 2 search(es), 2 request(s), 1 credit(s), 1.5 s (1 failed)"
    )


def test_search_usage_is_summed_per_source() -> None:
    usage = RunTracker.summarize_searches(SEARCHES)
    assert [(item.source, item.calls, item.failed_calls, item.requests, item.credits, item.total_ms)
            for item in usage] == [
        (EvidenceSource.WIKIPEDIA, 2, 0, 7, 0.0, 500.0),
        (EvidenceSource.WEB, 2, 1, 2, 1.0, 1500.0),
    ]
    assert RunTracker.summarize_searches([]) == []
