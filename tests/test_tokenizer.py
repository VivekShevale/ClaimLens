import pytest

from app.ml import tokenize


@pytest.mark.parametrize("text, expected", [
    ("don't", ["do", "n't"]),
    ("can't", ["ca", "n't"]),
    ("won't", ["wo", "n't"]),
    ("it's", ["it", "'s"]),
    ("we're", ["we", "'re"]),
    ("I'm", ["i", "'m"]),
    ("they'd", ["they", "'d"]),
    ("we'll", ["we", "'ll"]),
    ("you've", ["you", "'ve"]),
    ("the world's", ["the", "world", "'s"]),
])
def test_contractions_split_like_glove(text: str, expected: list[str]) -> None:
    assert tokenize(text) == expected


def test_numbers_stay_whole_and_symbols_split_off() -> None:
    assert tokenize("Unemployment fell to 4.5% or $1,000.50 in 2015.") == [
        "unemployment", "fell", "to", "4.5", "%", "or", "$", "1,000.50", "in", "2015", "."]


def test_lowercases_and_handles_empty_text() -> None:
    assert tokenize("GDP Grew") == ["gdp", "grew"]
    assert tokenize("") == []
