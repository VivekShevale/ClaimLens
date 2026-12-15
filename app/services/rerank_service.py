"""Reranker: score how relevant each evidence sentence is to a claim."""

from functools import lru_cache

from app.constants import RERANK_MAX_TOKENS
from app.ml import MODEL_LOAD_LOCK, PairClassifier
from app.paths import RERANKER_MODEL_DIR
from app.utils.log_utils import LogUtils

logger = LogUtils.get_logger(__name__)


class RerankService:
    """Ranks passages for a claim with a cross-encoder."""

    @staticmethod
    def get_model() -> PairClassifier:
        """Return the model, loading it on first use; parallel callers wait for one load."""
        with MODEL_LOAD_LOCK:
            return RerankService.load_model()

    @staticmethod
    @lru_cache(maxsize=1)
    def load_model() -> PairClassifier:
        """Load the cross-encoder once."""
        return PairClassifier(RERANKER_MODEL_DIR)

    @staticmethod
    def score(claim: str, passages: list[str]) -> list[float]:
        """Return one relevance score per passage; higher is more relevant, only the order matters."""
        model = RerankService.get_model()
        try:
            logits = model.predict_logits([claim] * len(passages), passages, RERANK_MAX_TOKENS)
        except RuntimeError:
            logger.exception("action=rerank.score status=failed passages=%s", len(passages))
            raise
        return logits[:, 0].tolist()
