"""Evidence check: search for a claim, keep the most relevant sentences and weigh them with NLI."""

import torch

from app.constants import (
    EVIDENCE_MIN_CONFIDENCE,
    MAJORITY_RATIO,
    MAX_EVIDENCE_WORDS,
    MAX_SENTENCES_PER_DOCUMENT,
    MIN_EVIDENCE_WORDS,
    MIN_REFUTING_PASSAGES,
    SCORE_DECIMALS,
    SINGLE_REFUTE_MIN_CONFIDENCE,
)
from app.enums import EvidenceSource, FeverLabel, Verdict
from app.schemas.evidence_schema import ClaimCheckResult, EvidencePassage, SourceDocument
from app.services.nli_service import NliService
from app.services.rerank_service import RerankService
from app.services.web_search_service import WebSearchService
from app.services.wikipedia_service import WikipediaService
from app.utils.log_utils import LogUtils
from app.utils.text_utils import TextUtils

logger = LogUtils.get_logger(__name__)


class EvidenceService:
    """Checks one claim against evidence from Wikipedia and the web."""

    @staticmethod
    def gather_documents(claim: str, sources: list[EvidenceSource]) -> list[SourceDocument]:
        documents = []
        if EvidenceSource.WIKIPEDIA in sources:
            documents += WikipediaService.search(claim)
        if EvidenceSource.WEB in sources:
            documents += WebSearchService.search(claim)
        return documents

    @staticmethod
    def document_sentences(document: SourceDocument) -> list[str]:
        """Usable sentences of one document, skipping section headings and long runs such as menus."""
        sentences = []
        for line in document.text.splitlines():
            if line.lstrip().startswith("="):
                continue
            for sentence in TextUtils.split_sentences(line, MIN_EVIDENCE_WORDS):
                if len(sentence.split()) <= MAX_EVIDENCE_WORDS:
                    sentences.append(sentence)
        return sentences[:MAX_SENTENCES_PER_DOCUMENT]

    @staticmethod
    def split_documents(documents: list[SourceDocument]) -> list[SourceDocument]:
        """One document per sentence, without repeats across pages."""
        seen = set()
        sentences = []
        for document in documents:
            for sentence in EvidenceService.document_sentences(document):
                if sentence not in seen:
                    seen.add(sentence)
                    sentences.append(document.model_copy(update={"text": sentence}))
        return sentences

    @staticmethod
    def build_passages(
        sentences: list[SourceDocument], relevance: list[float], probs: torch.Tensor
    ) -> list[EvidencePassage]:
        labels = list(FeverLabel)
        return [
            EvidencePassage(
                **sentence.model_dump(),
                relevance=round(score, SCORE_DECIMALS),
                stance=labels[int(row.argmax())],
                p_supports=round(float(row[0]), SCORE_DECIMALS),
                p_refutes=round(float(row[1]), SCORE_DECIMALS),
                p_not_enough_info=round(float(row[2]), SCORE_DECIMALS),
            )
            for sentence, score, row in zip(sentences, relevance, probs)
        ]

    @staticmethod
    def decide_verdict(passages: list[EvidencePassage]) -> Verdict:
        """Weigh the passages; refuting needs more proof, since off-topic text is often misread as a contradiction."""
        supporting = [passage for passage in passages if passage.p_supports >= EVIDENCE_MIN_CONFIDENCE]
        refuting = [passage.p_refutes for passage in passages if passage.p_refutes >= EVIDENCE_MIN_CONFIDENCE]
        supported = bool(supporting)
        refuted = len(refuting) >= MIN_REFUTING_PASSAGES or any(p >= SINGLE_REFUTE_MIN_CONFIDENCE for p in refuting)
        if supported and refuted:
            # One stray sentence (often about someone else) should not outweigh several clear ones.
            if len(supporting) >= MAJORITY_RATIO * len(refuting):
                return Verdict.SUPPORTED
            if len(refuting) >= MAJORITY_RATIO * len(supporting):
                return Verdict.REFUTED
            return Verdict.CONFLICTING
        if supported:
            return Verdict.SUPPORTED
        if refuted:
            return Verdict.REFUTED
        return Verdict.NOT_ENOUGH_EVIDENCE

    @staticmethod
    def check_claim(claim: str, sources: list[EvidenceSource], top_k: int) -> ClaimCheckResult:
        """Search for evidence, keep the top_k most relevant sentences and give a verdict with citations."""
        sentences = EvidenceService.split_documents(EvidenceService.gather_documents(claim, sources))
        if not sentences:
            logger.info("action=evidence.check status=success sentences=0 verdict=not_enough_evidence")
            return ClaimCheckResult(claim=claim, verdict=Verdict.NOT_ENOUGH_EVIDENCE, evidence=[])
        # The page title tells the models what "he" or "it" in a sentence refers to.
        texts = [f"{sentence.title}: {sentence.text}" for sentence in sentences]
        scores = RerankService.score(claim, texts)
        top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:top_k]
        probs = NliService.predict(claim, [texts[i] for i in top])
        passages = EvidenceService.build_passages([sentences[i] for i in top], [scores[i] for i in top], probs)
        verdict = EvidenceService.decide_verdict(passages)
        logger.info(
            "action=evidence.check status=success sentences=%s kept=%s verdict=%s",
            len(sentences), len(passages), verdict.value,
        )
        return ClaimCheckResult(claim=claim, verdict=verdict, evidence=passages)
