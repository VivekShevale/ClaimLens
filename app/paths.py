"""Every file location in the project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
LOGS_DIR = ROOT / "logs"
TEMPLATES_DIR = ROOT / "app" / "templates"
INDEX_PAGE = TEMPLATES_DIR / "index.html"
ENV_FILE = ROOT / ".env"

CLAIMBUSTER_RAW = RAW_DIR / "claimbuster"
CT22_RAW = RAW_DIR / "ct22_english"
FEVER_RAW = RAW_DIR / "fever"

CLAIMBUSTER_CSV = PROCESSED_DIR / "claimbuster.csv"
CT22_CLAIM_CSV = PROCESSED_DIR / "ct22_claim.csv"
CT22_CHECKWORTHY_CSV = PROCESSED_DIR / "ct22_checkworthy.csv"
GLOVE_SUBSET = PROCESSED_DIR / "glove_6B_300d_50k.npz"
FEVER_CSV = PROCESSED_DIR / "fever_nli.csv"

# Final claim filter: v4, trained in notebooks/04_combined_training.ipynb.
FINAL_MODEL = MODELS_DIR / "bilstm_combined_classifier.pt"
FINAL_VOCAB = MODELS_DIR / "vocab_combined.json"

# NLI model: ready-made DeBERTa-v3-base (MNLI + FEVER + ANLI), evaluated in notebooks/05_nli_fever.ipynb.
NLI_MODEL_DIR = MODELS_DIR / "nli_deberta_base"
NLI_EVAL_CSV = REPORTS_DIR / "nli_fever_eval.csv"

# Cross-encoder that ranks evidence sentences by relevance to a claim.
RERANKER_MODEL_DIR = MODELS_DIR / "reranker_minilm"
