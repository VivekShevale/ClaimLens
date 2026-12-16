"""Command line: fact-check a text or a text file and print the report."""

import argparse
import sys
from pathlib import Path

from app.constants import (
    RUN_SEARCH_SUMMARY,
    RUN_SOURCE_FAILURES,
    RUN_SOURCE_USAGE,
    RUN_STEP_TIME,
    RUN_TIME_SUMMARY,
    RUN_TOKEN_SUMMARY,
)
from app.exceptions import AppException
from app.pipeline.fact_check_pipeline import FactCheckPipeline
from app.schemas.pipeline_schema import RunMetrics, SearchUsage
from app.utils.log_utils import LogUtils


def read_text(args: argparse.Namespace) -> str:
    if args.file is None:
        return args.text
    try:
        return Path(args.file).read_text(encoding="utf-8")
    except OSError:
        sys.exit(f"Cannot read {args.file}.")
    except UnicodeDecodeError:
        sys.exit(f"{args.file} is not UTF-8 text. Save it as UTF-8 and try again.")


def format_search_usage(usage: SearchUsage) -> str:
    line = RUN_SOURCE_USAGE.format(
        source=usage.source.value, calls=usage.calls, requests=usage.requests, credits=usage.credits,
        seconds=usage.total_ms / 1000,
    )
    return line + (RUN_SOURCE_FAILURES.format(failed=usage.failed_calls) if usage.failed_calls else "")


def format_metrics(metrics: RunMetrics) -> str:
    steps = ", ".join(
        RUN_STEP_TIME.format(step=step, seconds=ms / 1000) for step, ms in metrics.steps_ms.items()
    )
    tokens = RUN_TOKEN_SUMMARY.format(
        calls=metrics.llm_calls, seconds=metrics.llm_ms / 1000, input=metrics.input_tokens,
        output=metrics.output_tokens, reasoning=metrics.reasoning_tokens, total=metrics.total_tokens,
    )
    lines = [RUN_TIME_SUMMARY.format(total=metrics.total_ms / 1000, steps=steps), tokens]
    if metrics.searches:
        sources = "; ".join(format_search_usage(usage) for usage in metrics.searches)
        lines.append(RUN_SEARCH_SUMMARY.format(sources=sources))
    return "\n".join(lines)


def main() -> None:
    # Windows consoles default to cp1252, which cannot print many characters quoted from web pages.
    sys.stdout.reconfigure(encoding="utf-8")
    LogUtils.configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("text", nargs="?", help="the text to fact-check")
    source.add_argument("--file", help="a UTF-8 text file to fact-check")
    text = read_text(parser.parse_args()).strip()
    if not text:
        sys.exit("The text is empty.")
    try:
        run = FactCheckPipeline.run(text)
    except AppException as exc:
        sys.exit(f"{exc.error_code}: {exc.message}")
    print(run.report)
    # Stats go to stderr, so redirecting stdout saves only the report.
    print("\n" + format_metrics(run.metrics), file=sys.stderr)


if __name__ == "__main__":
    main()
