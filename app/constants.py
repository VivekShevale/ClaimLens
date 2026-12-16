import re

from app.enums import Ct22Subtask, DataSplit, FeverLabel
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

# Markdown that Tavily keeps in page text. Citation links such as [\[20\]](#cite_note-20) go first, so their
# number is not left behind as link text.
MARKDOWN_CITATION_LINK_RE = re.compile(r"\[\\?\[\d+\\?\]\]\([^)]*\)")
MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
CITATION_MARK_RE = re.compile(r"\\?\[\d+\\?\]")
MARKDOWN_ESCAPE_RE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|])")
MARKDOWN_EMPHASIS_RE = re.compile(r"\*{1,3}|_{2,3}")
# Section headings: "== History ==" in Wikipedia text, "## History" in Markdown.
HEADING_MARKS = ("=", "#")
MIN_SENTENCE_WORDS = 4
# Keeps 94% of factual sentences on ClaimBuster validation; a missed claim costs more than an extra check.
DEFAULT_MIN_FACTUAL = 0.3
SCORE_DECIMALS = 3
TIME_DECIMALS = 1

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

FEVER_URL = "https://huggingface.co/datasets/copenlu/fever_gold_evidence/resolve/main/{}"
# FEVER file -> our split; the labelled test file is never used for training or tuning.
FEVER_LABEL_IDS = {label.value: index for index, label in enumerate(FeverLabel)}
FEVER_SPLIT_OF = {"train.jsonl": DataSplit.TRAIN, "valid.jsonl": DataSplit.VAL, "test.jsonl": DataSplit.TEST}
# Penn Treebank escapes used in FEVER's Wikipedia text.
PTB_TOKENS = {
    "-LRB-": "(",
    "-RRB-": ")",
    "-LSB-": "[",
    "-RSB-": "]",
    "-LCB-": "{",
    "-RCB-": "}",
    "``": '"',
    "''": '"',
}
PTB_TOKEN_RE = re.compile("|".join(re.escape(token) for token in PTB_TOKENS))

NLI_MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_MODEL_REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
NLI_MODEL_FILES = [
    "config.json",
    "model.safetensors",
    "spm.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "README.md",
]
NLI_LABEL_OF_MODEL = {
    "entailment": FeverLabel.SUPPORTS,
    "contradiction": FeverLabel.REFUTES,
    "neutral": FeverLabel.NOT_ENOUGH_INFO,
}

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
RERANKER_MODEL_FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "README.md",
]

# Sampling is tuned and tested together with the prompt, so it changes only through code. Google advises the
# default temperature for Gemini 3 models; lower values can make them loop.
LLM_TEMPERATURE = 1.0

# Every claim costs one web search, so the number checked per text is capped.
MAX_CLAIM_SENTENCES = 5
MAX_CHECKED_CLAIMS = 8
# Wikipedia rejects search queries longer than this.
MAX_CLAIM_CHARS = 300
EVIDENCE_TOP_K = 5
SEARCH_WORKERS = 4
# A web sentence quoting the claim reports on it, usually to debunk it, and NLI misreads it as support. A quote
# counts as the claim when it holds most of the claim's content words and is mostly made of them, so a quoted
# correction ("the Eiffel Tower is in Paris") is kept.
QUOTED_SPAN_RE = re.compile(r'"([^"]+)"')
WORD_RE = re.compile(r"[a-z0-9]+")
QUOTED_CLAIM_OVERLAP = 0.8
QUOTED_SPAN_OVERLAP = 0.6
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "did", "do", "does", "for", "from", "had", "has",
    "have", "he", "her", "his", "in", "is", "it", "its", "of", "on", "or", "she", "that", "the", "their", "they",
    "this", "to", "was", "were", "which", "who", "with",
})

APP_NAME = "ClaimLens"
# Longer texts take minutes and many paid searches; the CLI has no limit.
MAX_TEXT_CHARS = 5000
# Each check loads the models and spends search credits, so only a few run at once and the rest wait.
MAX_CONCURRENT_CHECKS = 2
REQUEST_ID_HEADER = "X-Request-ID"
REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")

REPORT_HEADING = "## Fact-check report"
REPORT_NO_CLAIMS = "The text has no factual claims to check."
REPORT_NOT_REWRITTEN = "_The claim rewriter was unavailable, so the sentences were checked as written._"
REPORT_CLAIM = "**Claim:** {claim}\n**Verdict:** {verdict}\n**Why:**\n{why}\n**Sources:** {sources}"
REPORT_QUOTE = '- "{text}" ({title}; {stance}, {confidence:.0%})'
REPORT_NO_DECIDING_EVIDENCE = "- No retrieved sentence clearly supports or refutes the claim."
REPORT_SEARCH_FAILED = "- The evidence search failed, so the claim could not be checked."
REPORT_FAILED_SOURCES = "**Note:** {sources} search failed for this claim."
REPORT_NO_SOURCES = "none"
REPORT_MAX_QUOTES = 2

RUN_TIME_SUMMARY = "Time: {total:.1f} s ({steps})"
RUN_STEP_TIME = "{step} {seconds:.1f} s"
RUN_SEARCH_SUMMARY = "Search: {sources}"
RUN_SOURCE_USAGE = "{source} {calls} search(es), {requests} request(s), {credits:g} credit(s), {seconds:.1f} s"
RUN_SOURCE_FAILURES = " ({failed} failed)"
RUN_TOKEN_SUMMARY = (
    "Tokens: {calls} LLM call(s) in {seconds:.1f} s, {input} in, {output} out ({reasoning} reasoning), {total} total"
)

NLI_MAX_TOKENS = 256
RERANK_MAX_TOKENS = 256
MODEL_BATCH_SIZE = 32

EVIDENCE_MIN_CONFIDENCE = 0.8
# Off-topic evidence is often misread as a contradiction, so one refuting passage must be very sure.
SINGLE_REFUTE_MIN_CONFIDENCE = 0.95
MIN_REFUTING_PASSAGES = 2
# When evidence points both ways, a side wins only with this many times the other side's passages.
MAJORITY_RATIO = 2
MIN_EVIDENCE_WORDS = 5
MAX_SENTENCES_PER_DOCUMENT = 300
MAX_EVIDENCE_WORDS = 80

WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_PAGE_URL = "https://en.wikipedia.org/wiki/{}"
WIKIPEDIA_SEARCH_LIMIT = 3
WEB_SEARCH_MAX_RESULTS = 5
# Stock-photo, social and AI-generated pages repeat claims without being sources for them.
WEB_SEARCH_EXCLUDED_DOMAINS = [
    "alamy.com",
    "brainly.com",
    "facebook.com",
    "instagram.com",
    "mebro.app",
    "pinterest.com",
    "quora.com",
    "tiktok.com",
]
# Format required by the Wikimedia User-Agent policy: name/version (contact) library/version.
WIKIPEDIA_USER_AGENT = "ClaimLensBot/0.1 ({}) httpx/{}"

GLOVE_MEMBER = "glove.6B.300d.txt"
GLOVE_TOP_N = 50_000
