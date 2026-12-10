import re

from app.enums import Ct22Subtask, DataSplit
from app.paths import CT22_CHECKWORTHY_CSV, CT22_CLAIM_CSV

# The ClaimBuster transcripts used >= and <= signs as opening and closing quote marks.
QUOTE_MAP = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
    "\u2265": '"',
    "\u2264": '"',
})

# A Mac-encoding apostrophe that re-decoding cannot undo (it's, 1990's).
BROKEN_SEQUENCES = {"\u00c3\x8f\u00e2\u201a\u00ac": "'"}
NON_ASCII_RUN = re.compile(r"[^\x00-\x7f]+")
WHITESPACE_RE = re.compile(r"\s+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
MOJIBAKE_MAX_PASSES = 3

# Numbers, the two halves of "n't" words, 's/'re/'ve/'ll/'d/'m, words, then any other single character.
TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+(?=n't\b)|n't\b|'(?:s|re|ve|ll|d|m)\b|[a-z]+|[^\sa-z\d]")
PAD_ID = 0
UNK_ID = 1

# Split after . ! ? only before an uppercase letter, digit or quote, so "U.S. economy" stays whole.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
MIN_SENTENCE_WORDS = 4
SCORE_DECIMALS = 3

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
LOG_FILE_MAX_BYTES = 5 * 1024 * 1024
LOG_FILE_BACKUP_COUNT = 5

ZENODO_URL = "https://zenodo.org/api/records/3609356/files/{}/content"
CT22_URL = (
    "https://gitlab.com/api/v4/projects/checkthat_lab%2Fclef2022-checkthat-lab%2Fclef2022-checkthat-lab"
    "/repository/files/task1%2Fdata%2Fsubtasks-english%2F{}/raw?ref=main"
)
GLOVE_URL = "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip"
CLAIMBUSTER_MD5 = {
    "crowdsourced.csv": "af9649bc3cc93edbc804893720a50bde",
    "groundtruth.csv": "1577f6d45bf33eabe9cf760f0fb66da3",
    "all_sentences.csv": "686ac1dd5123d9ca0d229ee9760d4962",
}
CT22_FILE_CODES = {Ct22Subtask.CLAIM: "1B_claim", Ct22Subtask.CHECKWORTHY: "1A_checkworthy"}
DOWNLOAD_USER_AGENT = "claimlens-data-download"
DOWNLOAD_TIMEOUT_SECONDS = 60
CHECKSUM_CHUNK_BYTES = 1 << 20

CLAIMBUSTER_VAL_SIZE = 0.10
CLAIMBUSTER_SPLIT_SEED = 42
CLAIMBUSTER_RAW_COLUMNS = {"Sentence_id": "sentence_id", "Text": "text", "Verdict": "verdict"}
# ClaimBuster verdict -1 / 0 / 1 -> model label non-factual / unimportant / check-worthy.
LABEL_OF_VERDICT = {-1: 0, 0: 1, 1: 2}
CLAIMBUSTER_OUTPUT_COLUMNS = ["sentence_id", "text", "verdict", "label", "checkworthy", "split"]

# CT22 train + dev are used for training; dev_test + test only to evaluate.
CT22_SPLIT_OF = {
    "train": DataSplit.TRAIN.value,
    "dev": DataSplit.TRAIN.value,
    "dev_test": DataSplit.TEST.value,
    "test_gold": DataSplit.TEST.value,
}
CT22_OUTPUT_CSV = {Ct22Subtask.CLAIM: CT22_CLAIM_CSV, Ct22Subtask.CHECKWORTHY: CT22_CHECKWORTHY_CSV}
MIN_TWEET_WORDS = 3

GLOVE_MEMBER = "glove.6B.300d.txt"
GLOVE_TOP_N = 50_000
