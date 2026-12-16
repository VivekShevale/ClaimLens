"""Evidence check for one claim: search, keep the most relevant sentences, weigh them with NLI."""

import time
from operator import itemgetter

import torch

from app.constants import (
    EVIDENCE_MIN_CONFIDENCE,
    HEADING_MARKS,
    MAJORITY_RATIO,
    MAX_CLAIM_CHARS,
    MAX_EVIDENCE_WORDS,
    MAX_SENTENCES_PER_DOCUMENT,
    MIN_EVIDENCE_WORDS,
    MIN_REFUTING_PASSAGES,
    QUOTED_CLAIM_OVERLAP,
    QUOTED_SPAN_OVERLAP,
    QUOTED_SPAN_RE,
    SCORE_DECIMALS,
    SINGLE_REFUTE_MIN_CONFIDENCE,
    STOPWORDS,
    TIME_DECIMALS,
    WORD_RE,
)
from app.enums import EvidenceSource, FeverLabel, Verdict
from app.exceptions import (
    SearchLimitError,
    SearchNotConfiguredError,
    ServiceTimeoutError,
    ServiceUnavailableError,
    UpstreamServiceError,
)
from app.schemas.evidence_schema import (
    ClaimCheckResult,
    ClaimEvidence,
    EvidencePassage,
    RankedSentence,
    SearchCall,
    SearchResult,
    SourceDocument,
)
from app.services.nli_service import NliService
from app.services.rerank_service import RerankService
from app.services.web_search_service import WebSearchService
from app.services.wikipedia_service import WikipediaService
from app.utils.log_utils import LogUtils
from app.utils.text_utils import TextUtils

logger = LogUtils.get_logger(__name__)

# A source that fails this way is skipped and named in the report; the claim is still checked with the other one.
SEARCH_ERRORS = (
    SearchLimitError,
    SearchNotConfiguredError,
    ServiceTimeoutError,
    ServiceUnavailableError,
    UpstreamServiceError,
)


class EvidenceService:
    """Checks one claim against evidence from Wikipedia and the web."""

    @staticmethod
    def search_source(source: EvidenceSource, query: str) -> SearchResult:
        if source == EvidenceSource.WIKIPEDIA:
            return WikipediaService.search(query)
        return WebSearchService.search(query)

    @staticmethod
    def document_sentences(document: SourceDocument) -> list[str]:
        """Usable sentences of one document, skipping section headings and long runs such as menus."""
        sentences = []
        for line in document.text.splitlines():
            if line.lstrip().startswith(HEADING_MARKS):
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
    def content_words(text: str) -> set[str]:
        return set(WORD_RE.findall(text.lower())) - STOPWORDS

    @staticmethod
    def quotes_claim(sentence: str, claim_words: set[str]) -> bool:
        """True when the sentence quotes the claim, as fact-check and news pages do when reporting it."""
        if not claim_words:
            return False
        for span in QUOTED_SPAN_RE.findall(sentence):
            span_words = EvidenceService.content_words(span)
            shared = len(claim_words & span_words)
            if shared >= QUOTED_CLAIM_OVERLAP * len(claim_words) and shared >= QUOTED_SPAN_OVERLAP * len(span_words):
                return True
        return False

    @staticmethod
    def is_report_about_claim(sentence: SourceDocument, claim_words: set[str]) -> bool:
        # Wikipedia quotes people and documents, not viral claims, so only web sentences are filtered.
        return sentence.source == EvidenceSource.WEB and EvidenceService.quotes_claim(sentence.text, claim_words)

    @staticmethod
    def timed_search(source: EvidenceSource, query: str) -> tuple[SearchResult | None, SearchCall]:
        """Search one source and record what it cost; a failing source returns no result."""
        started = time.perf_counter()
        try:
            result = EvidenceService.search_source(source, query)
        except SEARCH_ERRORS as exc:
            logger.warning("action=evidence.gather status=failed source=%s reason=%s", source.value, exc.error_code)
            result = None
        duration_ms = round((time.perf_counter() - started) * 1000, TIME_DECIMALS)
        call = SearchCall(
            source=source,
            duration_ms=duration_ms,
            # How far a failed search got is unknown; it made at least one request.
            requests=result.requests if result else 1,
            credits=result.credits if result else 0.0,
            failed=result is None,
        )
        return result, call

    @staticmethod
    def gather_evidence(claim: str) -> ClaimEvidence:
        """Search every source for the claim and split the pages into sentences; a failing source is skipped."""
        documents = []
        searches = []
        for source in EvidenceSource:
            result, call = EvidenceService.timed_search(source, claim[:MAX_CLAIM_CHARS])
            searches.append(call)
            if result:
                documents += result.documents
        failed_sources = [call.source for call in searches if call.failed]
        claim_words = EvidenceService.content_words(claim)
        sentences = [
            sentence for sentence in EvidenceService.split_documents(documents)
            if not EvidenceService.is_report_about_claim(sentence, claim_words)
        ]
        logger.info("action=evidence.gather status=success pages=%s sentences=%s", len(documents), len(sentences))
        return ClaimEvidence(claim=claim, sentences=sentences, failed_sources=failed_sources, searches=searches)

    @staticmethod
    def passage_text(sentence: SourceDocument) -> str:
        # A Wikipedia title names the subject, telling the models what "he" or "it" refers to. Web titles are left
        # out: they often repeat the claim itself ("FALSE: The Eiffel Tower is in Berlin"), which NLI reads as support.
        if sentence.source == EvidenceSource.WIKIPEDIA:
            return f"{sentence.title}: {sentence.text}"
        return sentence.text

    @staticmethod
    def rank_evidence(evidence: ClaimEvidence, top_k: int) -> ClaimEvidence:
        """Keep the top_k sentences the cross-encoder finds most relevant to the claim."""
        if not evidence.sentences:
            return evidence
        texts = [EvidenceService.passage_text(sentence) for sentence in evidence.sentences]
        scores = RerankService.score(evidence.claim, texts)
        top = sorted(zip(evidence.sentences, scores), key=itemgetter(1), reverse=True)[:top_k]
        ranked = [
            RankedSentence(**sentence.model_dump(), relevance=round(score, SCORE_DECIMALS)) for sentence, score in top
        ]
        return evidence.model_copy(update={"ranked": ranked})

    @staticmethod
    def build_passages(sentences: list[RankedSentence], probs: torch.Tensor) -> list[EvidencePassage]:
        labels = list(FeverLabel)
        return [
            EvidencePassage(
                **sentence.model_dump(),
                stance=labels[int(row.argmax())],
                p_supports=round(float(row[0]), SCORE_DECIMALS),
                p_refutes=round(float(row[1]), SCORE_DECIMALS),
                p_not_enough_info=round(float(row[2]), SCORE_DECIMALS),
            )
            for sentence, row in zip(sentences, probs)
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
    def weigh_evidence(evidence: ClaimEvidence) -> ClaimCheckResult:
        """Run NLI on the ranked sentences and give a verdict with the passages behind it."""
        failed_sources = evidence.failed_sources
        if not evidence.ranked:
            # With every source down, "not enough evidence" would wrongly suggest the claim was looked up.
            all_failed = len(failed_sources) == len(EvidenceSource)
            verdict = Verdict.NOT_CHECKED if all_failed else Verdict.NOT_ENOUGH_EVIDENCE
            logger.info("action=evidence.weigh status=success passages=0 verdict=%s", verdict.value)
            return ClaimCheckResult(claim=evidence.claim, verdict=verdict, evidence=[], failed_sources=failed_sources)
        texts = [EvidenceService.passage_text(sentence) for sentence in evidence.ranked]
        passages = EvidenceService.build_passages(evidence.ranked, NliService.predict(evidence.claim, texts))
        verdict = EvidenceService.decide_verdict(passages)
        logger.info("action=evidence.weigh status=success passages=%s verdict=%s", len(passages), verdict.value)
        return ClaimCheckResult(
            claim=evidence.claim, verdict=verdict, evidence=passages, failed_sources=failed_sources
        )
