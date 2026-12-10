"""Build data/processed/claimbuster.csv: crowdsourced -> train/val, groundtruth -> test."""

import re

import pandas as pd
from sklearn.model_selection import train_test_split

from app.constants import (
    CLAIMBUSTER_OUTPUT_COLUMNS,
    CLAIMBUSTER_RAW_COLUMNS,
    CLAIMBUSTER_SPLIT_SEED,
    CLAIMBUSTER_VAL_SIZE,
    LABEL_OF_VERDICT,
)
from app.enums import DataSplit
from app.exceptions import DataFileError
from app.paths import CLAIMBUSTER_CSV, CLAIMBUSTER_RAW
from app.utils.log_utils import LogUtils
from app.utils.text_utils import TextUtils

logger = LogUtils.get_logger(__name__)


def dedup_key(text: str) -> str:
    """Key that matches the same sentence written with different case or punctuation."""
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def load(name: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(CLAIMBUSTER_RAW / name, usecols=list(CLAIMBUSTER_RAW_COLUMNS))
    except (OSError, ValueError) as exc:
        logger.error("action=claimbuster.load status=failed file=%s", name)
        raise DataFileError(f"Could not read {name}: run python -m scripts.download_data first.") from exc
    df = df.rename(columns=CLAIMBUSTER_RAW_COLUMNS)
    df["text"] = df["text"].map(TextUtils.clean_text)
    df = df[df["text"].str.len() > 0].copy()
    df["key"] = df["text"].map(dedup_key)
    return df


def drop_duplicates(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Keep one copy of each sentence; drop sentences labelled differently each time."""
    n_labels = df.groupby("key")["verdict"].transform("nunique")
    conflicting = df[n_labels > 1]["key"].nunique()
    before = len(df)
    df = df[n_labels == 1].drop_duplicates("key")
    logger.info("action=claimbuster.dedup file=%s removed=%s conflicting=%s", name, before - len(df), conflicting)
    return df


def build_splits(crowd: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Remove test sentences from training, split train/val and add the model labels."""
    leaked = crowd["key"].isin(test["key"])
    logger.info("action=claimbuster.leakage removed=%s", leaked.sum())
    crowd = crowd[~leaked]
    train, val = train_test_split(
        crowd,
        test_size=CLAIMBUSTER_VAL_SIZE,
        stratify=crowd["verdict"],
        random_state=CLAIMBUSTER_SPLIT_SEED,
    )
    parts = [train.assign(split=DataSplit.TRAIN.value), val.assign(split=DataSplit.VAL.value)]
    final = pd.concat([*parts, test.assign(split=DataSplit.TEST.value)], ignore_index=True)
    final["label"] = final["verdict"].map(LABEL_OF_VERDICT)
    final["checkworthy"] = (final["verdict"] == 1).astype(int)
    return final[CLAIMBUSTER_OUTPUT_COLUMNS]


def main() -> None:
    LogUtils.configure_logging()
    crowd = drop_duplicates(load("crowdsourced.csv"), "crowdsourced")
    test = drop_duplicates(load("groundtruth.csv"), "groundtruth")
    final = build_splits(crowd, test)
    try:
        CLAIMBUSTER_CSV.parent.mkdir(parents=True, exist_ok=True)
        final.to_csv(CLAIMBUSTER_CSV, index=False, encoding="utf-8")
    except OSError as exc:
        logger.error("action=claimbuster.save status=failed file=%s", CLAIMBUSTER_CSV.name)
        raise DataFileError() from exc
    logger.info("action=claimbuster.save status=success rows=%s file=%s", len(final), CLAIMBUSTER_CSV.name)
    logger.info("Rows per split and verdict:\n%s", pd.crosstab(final["split"], final["verdict"], margins=True))


if __name__ == "__main__":
    main()
