"""Keep the 50k most common GloVe 6B 300d words plus every training word, as float16."""

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from app.constants import GLOVE_MEMBER, GLOVE_TOP_N
from app.enums import DataSplit
from app.exceptions import DataFileError
from app.ml import tokenize
from app.paths import CLAIMBUSTER_CSV, CT22_CLAIM_CSV, GLOVE_SUBSET
from app.utils.log_utils import LogUtils

logger = LogUtils.get_logger(__name__)


def train_tokens() -> set[str]:
    """Every token in the training text of the datasets that exist."""
    texts = []
    for path in (CLAIMBUSTER_CSV, CT22_CLAIM_CSV):
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
        except (OSError, pd.errors.ParserError) as exc:
            logger.error("action=glove.load_train status=failed file=%s", path.name)
            raise DataFileError() from exc
        texts += df.loc[df["split"] == DataSplit.TRAIN.value, "text"].tolist()
    return {token for text in texts for token in tokenize(text)}


def read_vectors(zip_path: Path, wanted: set[str]) -> tuple[list[str], list[np.ndarray]]:
    """Stream GloVe out of the zip, keeping the top words and the wanted ones. GloVe is sorted by frequency."""
    words, vectors = [], []
    try:
        with zipfile.ZipFile(zip_path) as archive, archive.open(GLOVE_MEMBER) as raw:
            for rank, line in enumerate(io.TextIOWrapper(raw, encoding="utf-8")):
                word, rest = line.rstrip("\n").split(" ", 1)
                if rank < GLOVE_TOP_N or word in wanted:
                    words.append(word)
                    vectors.append(np.array(rest.split(" "), dtype=np.float32))
    except (OSError, KeyError, zipfile.BadZipFile) as exc:
        logger.error("action=glove.read status=failed file=%s", zip_path.name)
        raise DataFileError() from exc
    return words, vectors


def main() -> None:
    LogUtils.configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path, help="path to glove.6B.zip")
    zip_path = parser.parse_args().zip_path

    wanted = train_tokens()
    words, vectors = read_vectors(zip_path, wanted)
    try:
        GLOVE_SUBSET.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(GLOVE_SUBSET, words=np.array(words), vectors=np.stack(vectors).astype(np.float16))
    except OSError as exc:
        logger.error("action=glove.save status=failed file=%s", GLOVE_SUBSET.name)
        raise DataFileError() from exc
    found = len(wanted & set(words))
    logger.info(
        "action=glove.save status=success words=%s train_tokens=%s found=%s file=%s",
        len(words),
        len(wanted),
        found,
        GLOVE_SUBSET.name,
    )


if __name__ == "__main__":
    main()
