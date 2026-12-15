"""Text cleaning shared by the data scripts and the pipeline: mojibake, quotes, accents, sentences, tweets, FEVER."""

import html
import re
import unicodedata
from functools import lru_cache

from sacremoses import MosesDetokenizer

from app.constants import (
    BROKEN_SEQUENCES,
    CITATION_MARK_RE,
    MARKDOWN_CITATION_LINK_RE,
    MARKDOWN_EMPHASIS_RE,
    MARKDOWN_ESCAPE_RE,
    MARKDOWN_IMAGE_RE,
    MARKDOWN_LINK_RE,
    MENTION_RE,
    MOJIBAKE_MAX_PASSES,
    NON_ASCII_RUN,
    PTB_TOKEN_RE,
    PTB_TOKENS,
    QUOTE_MAP,
    SENTENCE_END,
    URL_RE,
    WHITESPACE_RE,
)


class TextUtils:
    """Clean raw sentences and tweets before they reach the model."""

    @staticmethod
    def to_cp1252_bytes(text: str) -> bytes:
        """Encode as Windows-1252, keeping the bytes it has no character for (e.g. 0x9d) as they are."""
        out = bytearray()
        for char in text:
            try:
                out += char.encode("cp1252")
            except UnicodeEncodeError:
                if ord(char) > 0xFF:
                    raise
                out.append(ord(char))
        return bytes(out)

    @staticmethod
    def fix_mojibake_run(run: str) -> str:
        """Undo UTF-8 text that was decoded as Windows-1252, possibly several times: 'â€™' -> '’'."""
        for _ in range(MOJIBAKE_MAX_PASSES):
            try:
                fixed = TextUtils.to_cp1252_bytes(run).decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                break
            if fixed == run:
                break
            run = fixed
        return run

    @staticmethod
    def fix_mojibake_match(match: re.Match[str]) -> str:
        return TextUtils.fix_mojibake_run(match.group())

    @staticmethod
    def clean_text(text: str) -> str:
        """Repair mojibake, straighten quotes, fold to ASCII and collapse whitespace."""
        text = str(text)
        for broken, fixed in BROKEN_SEQUENCES.items():
            text = text.replace(broken, fixed)
        text = NON_ASCII_RUN.sub(TextUtils.fix_mojibake_match, text)
        # A lone Â is what is left of a broken non-breaking space.
        text = text.translate(QUOTE_MAP).replace("Â", " ")
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
        return WHITESPACE_RE.sub(" ", text).strip()

    @staticmethod
    def split_sentences(text: str, min_words: int) -> list[str]:
        """Clean text and split it into sentences of at least min_words words."""
        sentences = (sentence.strip() for sentence in SENTENCE_END.split(TextUtils.clean_text(text)))
        return [sentence for sentence in sentences if len(sentence.split()) >= min_words]

    @staticmethod
    def strip_markdown(text: str) -> str:
        """Remove images, citation marks and emphasis from Markdown, keeping the text of links."""
        text = MARKDOWN_CITATION_LINK_RE.sub("", text)
        text = MARKDOWN_IMAGE_RE.sub("", text)
        text = MARKDOWN_LINK_RE.sub(r"\1", text)
        text = CITATION_MARK_RE.sub("", text)
        text = MARKDOWN_ESCAPE_RE.sub(r"\1", text)
        return MARKDOWN_EMPHASIS_RE.sub("", text)

    @staticmethod
    def clean_tweet(text: str) -> str:
        """Remove links, @mentions and '#', decode HTML entities, then clean_text."""
        text = html.unescape(str(text))
        # A lost character in these tweets is almost always an apostrophe.
        text = text.replace("�", "'")
        text = URL_RE.sub(" ", text)
        text = MENTION_RE.sub(" ", text)
        text = text.replace("#", " ")
        return TextUtils.clean_text(text)

    @staticmethod
    @lru_cache(maxsize=1)
    def get_detokenizer() -> MosesDetokenizer:
        """Create the English detokeniser once."""
        return MosesDetokenizer(lang="en")

    @staticmethod
    def ptb_token_match(match: re.Match[str]) -> str:
        return f" {PTB_TOKENS[match.group()]} "

    @staticmethod
    def detokenize_ptb(text: str) -> str:
        """Turn Penn Treebank text back into normal text: '-LRB- 2016 -RRB- ,' -> '(2016),'."""
        text = PTB_TOKEN_RE.sub(TextUtils.ptb_token_match, str(text))
        return TextUtils.clean_text(TextUtils.get_detokenizer().detokenize(text.split()))
