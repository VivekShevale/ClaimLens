"""Command line: fact-check a text or a text file and print the report."""

import argparse
import sys
from pathlib import Path

from app.exceptions import AppException
from app.pipeline.fact_check_pipeline import FactCheckPipeline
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
        print(FactCheckPipeline.run(text))
    except AppException as exc:
        sys.exit(f"{exc.error_code}: {exc.message}")


if __name__ == "__main__":
    main()
