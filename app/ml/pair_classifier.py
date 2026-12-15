"""Hugging Face sentence-pair classifier (NLI model or cross-encoder) loaded for inference."""

import threading
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.constants import MODEL_BATCH_SIZE
from app.exceptions import ModelUnavailableError
from app.utils.log_utils import LogUtils

logger = LogUtils.get_logger(__name__)

# Agent tools run in parallel threads. Loading changes torch's global default dtype for a moment, so two loads at
# once can mix float16 and float32 weights; every model load goes through this lock.
MODEL_LOAD_LOCK = threading.Lock()


class PairClassifier:
    """A saved pair classifier that returns raw logits for (first, second) text pairs."""

    def __init__(self, model_dir: Path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Half precision halves GPU memory and gives the same predictions for inference.
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            model = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=dtype)
        except OSError as exc:
            logger.error("action=ml.load_pair_model status=failed model=%s", model_dir.name)
            raise ModelUnavailableError() from exc
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def predict_logits(self, first: list[str], second: list[str], max_tokens: int) -> torch.Tensor:
        """Return float32 logits on the CPU, one row per pair."""
        logits = []
        for start in range(0, len(first), MODEL_BATCH_SIZE):
            end = start + MODEL_BATCH_SIZE
            enc = self.tokenizer(
                first[start:end], second[start:end], truncation=True, max_length=max_tokens,
                padding=True, return_tensors="pt",
            ).to(self.device)
            logits.append(self.model(**enc).logits.float().cpu())
        return torch.cat(logits)
