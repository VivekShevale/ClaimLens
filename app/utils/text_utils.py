"""Text cleaning shared by the data scripts and the agent: mojibake, quotes, accents, tweets."""

import html
import re
import unicodedata

from app.constants import (
    BROKEN_SEQUENCES,
    MENTION_RE,
    MOJIBAKE_MAX_PASSES,
    NON_ASCII_RUN,
    QUOTE_MAP,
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
    def clean_tweet(text: str) -> str:
        """Remove links, @mentions and '#', decode HTML entities, then clean_text."""
        text = html.unescape(str(text))
        # A lost character in these tweets is almost always an apostrophe.
        text = text.replace("�", "'")
        text = URL_RE.sub(" ", text)
        text = MENTION_RE.sub(" ", text)
        text = text.replace("#", " ")
        return TextUtils.clean_text(text)
