"""NLI: does a piece of evidence support or refute a claim, or not settle it?"""

from functools import lru_cache

import torch

from app.constants import NLI_LABEL_OF_MODEL, NLI_MAX_TOKENS
from app.enums import FeverLabel
from app.ml import MODEL_LOAD_LOCK, PairClassifier
from app.paths import NLI_MODEL_DIR
from app.utils.log_utils import LogUtils

logger = LogUtils.get_logger(__name__)


class NliService:
    """Scores (evidence, claim) pairs with the ready-made NLI model."""

    @staticmethod
    def get_model() -> PairClassifier:
        """Return the model, loading it on first use; parallel callers wait for one load."""
        with MODEL_LOAD_LOCK:
            return NliService.load_model()

    @staticmethod
    @lru_cache(maxsize=1)
    def load_model() -> PairClassifier:
        """Load the NLI model once."""
        return PairClassifier(NLI_MODEL_DIR)

    @staticmethod
    @lru_cache(maxsize=1)
    def get_label_order() -> list[int]:
        """Model output columns in FeverLabel order."""
        label2id = NliService.get_model().model.config.label2id
        model_label_of = {label: name for name, label in NLI_LABEL_OF_MODEL.items()}
        return [label2id[model_label_of[label]] for label in FeverLabel]

    @staticmethod
    def predict(claim: str, evidence: list[str]) -> torch.Tensor:
        """Return [n_evidence, 3] probabilities in FeverLabel order."""
        model = NliService.get_model()
        try:
            # NLI asks whether the premise entails the hypothesis, so the evidence goes first.
            logits = model.predict_logits(evidence, [claim] * len(evidence), NLI_MAX_TOKENS)
        except RuntimeError:
            logger.exception("action=nli.predict status=failed passages=%s", len(evidence))
            raise
        return torch.softmax(logits, dim=1)[:, NliService.get_label_order()]
