"""Tokeniser that splits text the way GloVe 6B was tokenised: don't -> do n't, it's -> it 's."""

from app.constants import TOKEN_RE


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())
