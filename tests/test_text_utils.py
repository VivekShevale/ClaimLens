import pytest

from app.utils.text_utils import TextUtils


@pytest.mark.parametrize("broken, fixed", [
    ("Thereâ€™s no doubt", "There's no doubt"),
    ("say, â€œwe do it", 'say, "we do it'),
    ("not be naÃ¯ve", "not be naive"),
    ("itÃ\x8fâ‚¬s not", "it's not"),
    ("Mr. Bush said, â‰¥Well, we cut.â‰¤", 'Mr. Bush said, "Well, we cut."'),
    ("the numbers Ã‚ $100 billion", "the numbers $100 billion"),
    ("Was â€“ what was", "Was - what was"),
])
def test_clean_text_repairs_mojibake(broken: str, fixed: str) -> None:
    assert TextUtils.clean_text(broken) == fixed


def test_clean_text_straightens_quotes_and_whitespace() -> None:
    assert TextUtils.clean_text("  “He’s   here” \n") == '"He\'s here"'


def test_clean_text_leaves_plain_ascii_alone() -> None:
    text = "Unemployment fell to 4.5% in 2015, and we're 50 percent of the world's cocaine."
    assert TextUtils.clean_text(text) == text


def test_clean_tweet_removes_links_mentions_hashtags_and_entities() -> None:
    tweet = "@WHO says #COVID19 vaccines are safe &amp; effective https://t.co/abc123 \U0001F489"
    assert TextUtils.clean_tweet(tweet) == "says COVID19 vaccines are safe & effective"


def test_clean_tweet_turns_lost_characters_into_apostrophes() -> None:
    assert TextUtils.clean_tweet("i�m not") == "i'm not"


@pytest.mark.parametrize("ptb, plain", [
    ("Jackie -LRB-2016 film-RRB-", "Jackie (2016 film)"),
    ("He said `` hi '' -LRB- in 2016 -RRB- , and it 's 145,170 .", 'He said "hi" (in 2016), and it\'s 145,170.'),
    ("See -LSB- 1 -RSB- ; done", "See [1]; done"),
])
def test_detokenize_ptb_restores_plain_text(ptb: str, plain: str) -> None:
    assert TextUtils.detokenize_ptb(ptb) == plain


def test_split_sentences_keeps_abbreviations_and_drops_fragments() -> None:
    text = "The U.S. economy grew by 3 percent last year. Thanks! Unemployment fell to 4.5% in 2015."
    assert TextUtils.split_sentences(text, 4) == [
        "The U.S. economy grew by 3 percent last year.",
        "Unemployment fell to 4.5% in 2015.",
    ]


def test_split_sentences_handles_empty_text() -> None:
    assert TextUtils.split_sentences("", 4) == []


@pytest.mark.parametrize("markdown, plain", [
    ("completed in 1889.[\\[20\\]](#cite_note-times1_4_89-20) Because", "completed in 1889. Because"),
    ("built by [Gustave Eiffel](https://example.org/eiffel)'s company", "built by Gustave Eiffel's company"),
    ("![tower](https://example.org/a.png)The tower", "The tower"),
    ("is **330 metres** tall[3] and *famous*", "is 330 metres tall and famous"),
    ("costs 1\\.5 million", "costs 1.5 million"),
])
def test_strip_markdown_keeps_only_the_text(markdown: str, plain: str) -> None:
    assert TextUtils.strip_markdown(markdown) == plain

