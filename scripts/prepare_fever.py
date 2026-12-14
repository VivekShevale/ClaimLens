"""Build data/processed/fever_nli.csv: (claim, evidence, label) pairs for the NLI model."""

import json
import re

import pandas as pd

from app.constants import FEVER_LABEL_IDS, FEVER_SPLIT_OF
from app.enums import DataSplit
from app.exceptions import DataFileError
from app.paths import FEVER_CSV, FEVER_RAW
from app.utils.log_utils import LogUtils
from app.utils.text_utils import TextUtils

logger = LogUtils.get_logger(__name__)


def claim_key(claim: str) -> str:
    """Key that matches the same claim written with different case or punctuation."""
    return re.sub(r"[^a-z0-9 ]", "", claim.lower()).strip()


def format_evidence(evidence: list[list[str]]) -> str:
    """Join evidence sentences as 'Page title: sentence', since sentences often start with 'He' or 'It'."""
    parts = []
    for page, _, sentence in evidence:
        title = TextUtils.detokenize_ptb(page.replace("_", " "))
        parts.append(f"{title}: {TextUtils.detokenize_ptb(sentence)}")
    return " ".join(parts)


def load_split(name: str, split: DataSplit) -> pd.DataFrame:
    try:
        with open(FEVER_RAW / name, encoding="utf-8") as file:
            rows = [json.loads(line) for line in file]
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("action=fever.load status=failed file=%s", name)
        raise DataFileError(f"Could not read {name}: run python -m scripts.download_data first.") from exc
    df = pd.DataFrame({
        "claim": [TextUtils.clean_text(row["claim"]) for row in rows],
        "evidence": [format_evidence(row["evidence"]) for row in rows],
        "label": [FEVER_LABEL_IDS[row["label"]] for row in rows],
    })
    df = df[(df["claim"].str.len() > 0) & (df["evidence"].str.len() > 0)].drop_duplicates(["claim", "evidence"])
    return df.assign(split=split.value, key=df["claim"].map(claim_key))


def remove_leakage(frames: dict[DataSplit, pd.DataFrame]) -> pd.DataFrame:
    """Drop training claims that also appear in val or test, and val claims that appear in test."""
    test_keys = set(frames[DataSplit.TEST]["key"])
    val = frames[DataSplit.VAL]
    val_leaked = val["key"].isin(test_keys)
    train = frames[DataSplit.TRAIN]
    train_leaked = train["key"].isin(test_keys | set(val["key"]))
    logger.info("action=fever.leakage removed_train=%s removed_val=%s", train_leaked.sum(), val_leaked.sum())
    final = pd.concat([train[~train_leaked], val[~val_leaked], frames[DataSplit.TEST]], ignore_index=True)
    return final.drop(columns="key")


def main() -> None:
    LogUtils.configure_logging()
    frames = {split: load_split(name, split) for name, split in FEVER_SPLIT_OF.items()}
    final = remove_leakage(frames)
    try:
        FEVER_CSV.parent.mkdir(parents=True, exist_ok=True)
        final.to_csv(FEVER_CSV, index=False, encoding="utf-8")
    except OSError as exc:
        logger.error("action=fever.save status=failed file=%s", FEVER_CSV.name)
        raise DataFileError() from exc
    logger.info("action=fever.save status=success rows=%s file=%s", len(final), FEVER_CSV.name)
    logger.info("Rows per split and label:\n%s", pd.crosstab(final["split"], final["label"], margins=True))


if __name__ == "__main__":
    main()
