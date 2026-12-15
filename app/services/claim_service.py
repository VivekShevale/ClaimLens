"""Claim service: find the claims in a text with the claim filter, then rewrite them to stand on their own."""

from dataclasses import dataclass
from functools import lru_cache
from operator import attrgetter

import torch

from app.constants import MAX_CLAIM_CHARS, MIN_SENTENCE_WORDS, SCORE_DECIMALS
from app.enums import ClaimLabel
from app.ml import MODEL_LOAD_LOCK, ClaimClassifier
from app.paths import FINAL_MODEL, FINAL_VOCAB
from app.prompts.claim_prompt import CLAIM_REWRITE_PROMPT
from app.schemas.claim_schema import RewrittenClaims
from app.services.llm_service import LlmService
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
    def get_classifier() -> ClaimClassifier:
        """Return the claim filter, loading it on first use; parallel callers wait for one load."""
        with MODEL_LOAD_LOCK:
            return ClaimService.load_classifier()

    @staticmethod
    @lru_cache(maxsize=1)
    def load_classifier() -> ClaimClassifier:
        """Load the final claim filter once."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return ClaimClassifier(FINAL_MODEL, FINAL_VOCAB, device)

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
    def find_claims(text: str, min_factual: float, top_k: int | None) -> list[Claim]:
        """Return factual sentences, most check-worthy first."""
        sentences = TextUtils.split_sentences(text, MIN_SENTENCE_WORDS)
        if not sentences:
            return []
        scored = ClaimService.score_sentences(sentences)
        # Check-worthiness was learned from political debates and is low for general facts such as history,
        # so sentences are kept by how factual they are and only ranked by check-worthiness.
        claims = [claim for claim in scored if claim.p_factual >= min_factual]
        claims.sort(key=attrgetter("p_check_worthy"), reverse=True)
        logger.info("action=claims.find status=success sentences=%s claims=%s", len(sentences), len(claims))
        return claims[:top_k]

    @staticmethod
    def number_sentences(sentences: list[str]) -> str:
        return "\n".join(f"{number}. {sentence}" for number, sentence in enumerate(sentences, start=1))

    @staticmethod
    def claims_by_number(reply: RewrittenClaims, count: int) -> dict[int, list[str]]:
        """The reply's claims per sentence number, merging repeated entries; a 0-based reply is shifted to 1-based."""
        numbers = [entry.index for entry in reply.sentences]
        shift = 1 if numbers and min(numbers) == 0 and max(numbers) < count else 0
        claims: dict[int, list[str]] = {}
        for entry in reply.sentences:
            claims.setdefault(entry.index + shift, []).extend(entry.claims)
        return claims

    @staticmethod
    def valid_claims(claims: list[str]) -> list[str]:
        cleaned = (claim.strip() for claim in claims)
        return [claim for claim in cleaned if claim and len(claim) <= MAX_CLAIM_CHARS]

    @staticmethod
    def rewrite_claims(text: str, sentences: list[str]) -> list[str]:
        """Split each sentence into claims that stand on their own; a sentence the LLM mangles is kept as written."""
        prompt = CLAIM_REWRITE_PROMPT.invoke({"text": text, "sentences": ClaimService.number_sentences(sentences)})
        reply = LlmService.invoke_structured(prompt.to_messages(), RewrittenClaims)
        claims_by_number = ClaimService.claims_by_number(reply, len(sentences))
        claims = []
        for number, sentence in enumerate(sentences, start=1):
            proposed = claims_by_number.get(number)
            # An empty list is the LLM saying "nothing checkable"; claims that are all invalid are not.
            if proposed is None or (proposed and not ClaimService.valid_claims(proposed)):
                proposed = [sentence]
            for claim in ClaimService.valid_claims(proposed):
                if claim not in claims:
                    claims.append(claim)
        logger.info("action=claims.rewrite status=success sentences=%s claims=%s", len(sentences), len(claims))
        return claims
