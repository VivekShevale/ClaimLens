"""Build data/processed/ct22_<subtask>.csv from the CheckThat! 2022 Task 1 English tweet zips."""

import argparse
import io
import re
import zipfile
from pathlib import Path

import pandas as pd

from app.constants import CT22_OUTPUT_CSV, CT22_SPLIT_OF, MIN_TWEET_WORDS
from app.enums import Ct22Subtask
from app.exceptions import DataFileError
from app.paths import CT22_RAW
from app.utils.log_utils import LogUtils
from app.utils.text_utils import TextUtils

logger = LogUtils.get_logger(__name__)


def read_zip(zip_path: Path, subtask: Ct22Subtask) -> list[pd.DataFrame]:
    """Read every TSV in one zip, tagged with its CT22 split."""
    frames = []
    try:
        with zipfile.ZipFile(zip_path) as archive:
            for name in archive.namelist():
                match = re.search(rf"{subtask.value}_(\w+)\.tsv$", name)
                if match is None:
                    raise DataFileError(f"Unexpected file {name} in {zip_path}.")
                df = pd.read_csv(io.BytesIO(archive.read(name)), sep="\t", quoting=3, dtype=str)
                frames.append(df.assign(ct22_split=match.group(1)))
    except (OSError, zipfile.BadZipFile, pd.errors.ParserError) as exc:
        logger.error("action=ct22.load status=failed file=%s", zip_path.name)
        raise DataFileError() from exc
    return frames


def load_tweets(subtask: Ct22Subtask) -> pd.DataFrame:
    frames = [frame for path in sorted((CT22_RAW / subtask.value).glob("*.zip")) for frame in read_zip(path, subtask)]
    if not frames:
        raise DataFileError(f"No zip files in {CT22_RAW / subtask.value}: run python -m scripts.download_data first.")
    raw = pd.concat(frames, ignore_index=True)
    df = pd.DataFrame({
        "tweet_id": raw["tweet_id"],
        "text": raw["tweet_text"].map(TextUtils.clean_tweet),
        "label": raw["class_label"].astype(int),
        "ct22_split": raw["ct22_split"],
    })
    df["split"] = df["ct22_split"].map(CT22_SPLIT_OF)
    return df


def main() -> None:
    LogUtils.configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subtask", choices=[subtask.value for subtask in Ct22Subtask])
    subtask = Ct22Subtask(parser.parse_args().subtask)

    df = load_tweets(subtask)
    before = len(df)
    # Emoji-only or link-only tweets have no words left after cleaning.
    df = df[df["text"].str.split().str.len() >= MIN_TWEET_WORDS]
    df = df.drop_duplicates("tweet_id").drop_duplicates("text")
    out_path = CT22_OUTPUT_CSV[subtask]
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False, encoding="utf-8")
    except OSError as exc:
        logger.error("action=ct22.save status=failed file=%s", out_path.name)
        raise DataFileError() from exc
    logger.info("action=ct22.save status=success removed=%s rows=%s file=%s", before - len(df), len(df), out_path.name)
    logger.info("Rows per split and label:\n%s", pd.crosstab(df["split"], df["label"], margins=True))


if __name__ == "__main__":
    main()
