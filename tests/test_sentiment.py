from src.sentiment import (
    stars_to_sentiment,
    vader_sentiment
)


def test_negative_stars():
    assert stars_to_sentiment(1) == "negative"
    assert stars_to_sentiment(2) == "negative"


def test_neutral_stars():
    assert stars_to_sentiment(3) == "neutral"


def test_positive_stars():
    assert stars_to_sentiment(4) == "positive"
    assert stars_to_sentiment(5) == "positive"


def test_vader_positive():
    result = vader_sentiment(
        ["Absolutely amazing food and excellent service!"]
    )

    assert result[0]["label"] == "positive"


def test_vader_negative():
    result = vader_sentiment(
        ["Terrible food and horrible service."]
    )

    assert result[0]["label"] == "negative"


def test_vader_output_length():
    texts = ["Great food", "Bad service", "It was okay"]

    assert len(vader_sentiment(texts)) == len(texts)
