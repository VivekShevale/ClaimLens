"""Claim service: split text into sentences and rank them with the claim filter."""

from dataclasses import dataclass
from functools import lru_cache
from operator import attrgetter

import torch

from app.constants import MIN_SENTENCE_WORDS, SCORE_DECIMALS, SENTENCE_END
from app.enums import ClaimLabel
from app.ml import ClaimClassifier
from app.paths import FINAL_MODEL, FINAL_VOCAB
from app.utils.log_utils import LogUtils
from app.utils.text_utils import TextUtils

logger = LogUtils.get_logger(__name__)


@dataclass(frozen=True)
class Claim:
    """A sentence with its claim filter scores."""

    sentence: str
    p_check_worthy: float
    p_factual: float


class ClaimService:
    """Finds and scores check-worthy claims with the final BiLSTM."""

    @staticmethod
    @lru_cache(maxsize=1)
    def get_classifier() -> ClaimClassifier:
        """Load the final claim filter once."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return ClaimClassifier(FINAL_MODEL, FINAL_VOCAB, device)

    @staticmethod
    def split_sentences(text: str) -> list[str]:
        sentences = (sentence.strip() for sentence in SENTENCE_END.split(TextUtils.clean_text(text)))
        return [sentence for sentence in sentences if len(sentence.split()) >= MIN_SENTENCE_WORDS]

    @staticmethod
    def score_sentences(sentences: list[str]) -> list[Claim]:
        classifier = ClaimService.get_classifier()
        try:
            probs = classifier.predict_proba(sentences)
        except RuntimeError:
            logger.exception("action=claims.score status=failed sentences=%s", len(sentences))
            raise
        check_worthy = classifier.label_names.index(ClaimLabel.CHECK_WORTHY.value)
        non_factual = classifier.label_names.index(ClaimLabel.NON_FACTUAL.value)
        p_check_worthy = probs[:, check_worthy].tolist()
        p_factual = (1 - probs[:, non_factual]).tolist()
        return [
            Claim(sentence, round(cw, SCORE_DECIMALS), round(factual, SCORE_DECIMALS))
            for sentence, cw, factual in zip(sentences, p_check_worthy, p_factual)
        ]

    @staticmethod
    def find_claims(text: str, min_check_worthy: float, top_k: int | None) -> list[Claim]:
        """Return sentences with P(check-worthy) >= min_check_worthy, best first."""
        sentences = ClaimService.split_sentences(text)
        if not sentences:
            return []
        scored = ClaimService.score_sentences(sentences)
        claims = [claim for claim in scored if claim.p_check_worthy >= min_check_worthy]
        claims.sort(key=attrgetter("p_check_worthy"), reverse=True)
        logger.info("action=claims.find status=success sentences=%s claims=%s", len(sentences), len(claims))
        return claims[:top_k]
