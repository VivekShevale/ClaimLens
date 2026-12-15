"""Report: turn the claim verdicts into Markdown, quoting the evidence behind each verdict."""

from operator import attrgetter

from app.constants import (
    EVIDENCE_MIN_CONFIDENCE,
    REPORT_CLAIM,
    REPORT_FAILED_SOURCES,
    REPORT_HEADING,
    REPORT_MAX_QUOTES,
    REPORT_NO_CLAIMS,
    REPORT_NO_DECIDING_EVIDENCE,
    REPORT_NO_SOURCES,
    REPORT_NOT_REWRITTEN,
    REPORT_QUOTE,
    REPORT_SEARCH_FAILED,
)
from app.enums import FeverLabel, Verdict
from app.schemas.evidence_schema import ClaimCheckResult, EvidencePassage


class ReportService:
    """Writes the fact-check report from verdicts only, so nothing in it is invented."""

    @staticmethod
    def deciding_passages(result: ClaimCheckResult) -> list[EvidencePassage]:
        """The confident passages behind the verdict, strongest first."""
        supporting = [passage for passage in result.evidence if passage.p_supports >= EVIDENCE_MIN_CONFIDENCE]
        refuting = [passage for passage in result.evidence if passage.p_refutes >= EVIDENCE_MIN_CONFIDENCE]
        supporting.sort(key=attrgetter("p_supports"), reverse=True)
        refuting.sort(key=attrgetter("p_refutes"), reverse=True)
        if result.verdict == Verdict.SUPPORTED:
            return supporting[:REPORT_MAX_QUOTES]
        if result.verdict == Verdict.REFUTED:
            return refuting[:REPORT_MAX_QUOTES]
        if result.verdict == Verdict.CONFLICTING:
            return supporting[:1] + refuting[:1]
        return []

    @staticmethod
    def quote(passage: EvidencePassage) -> str:
        supports = passage.p_supports >= passage.p_refutes
        stance = FeverLabel.SUPPORTS if supports else FeverLabel.REFUTES
        confidence = passage.p_supports if supports else passage.p_refutes
        return REPORT_QUOTE.format(
            text=passage.text, title=passage.title, stance=stance.value.lower(), confidence=confidence
        )

    @staticmethod
    def claim_section(result: ClaimCheckResult) -> str:
        passages = ReportService.deciding_passages(result)
        if passages:
            why = "\n".join(ReportService.quote(passage) for passage in passages)
        elif result.verdict == Verdict.NOT_CHECKED:
            why = REPORT_SEARCH_FAILED
        else:
            why = REPORT_NO_DECIDING_EVIDENCE
        urls = list(dict.fromkeys(passage.url for passage in passages))
        section = REPORT_CLAIM.format(
            claim=result.claim, verdict=result.verdict.value, why=why, sources=", ".join(urls) or REPORT_NO_SOURCES
        )
        if result.failed_sources and result.verdict != Verdict.NOT_CHECKED:
            failed = " and ".join(source.value for source in result.failed_sources)
            section += "\n" + REPORT_FAILED_SOURCES.format(sources=failed.capitalize())
        return section

    @staticmethod
    def write_report(results: list[ClaimCheckResult], rewritten: bool) -> str:
        """Markdown report: a section per claim, or a note that the text has nothing to check."""
        parts = [REPORT_HEADING]
        if not results:
            parts.append(REPORT_NO_CLAIMS)
            return "\n\n".join(parts)
        if not rewritten:
            parts.append(REPORT_NOT_REWRITTEN)
        parts += [ReportService.claim_section(result) for result in results]
        return "\n\n".join(parts)
