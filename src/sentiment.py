import torch

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline


# Model configuration
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"


def stars_to_sentiment(stars):
    """Convert review ratings into sentiment labels."""

    if stars <= 2:
        return "negative"
    elif stars == 3:
        return "neutral"
    else:
        return "positive"


def vader_sentiment(texts):
    """Predict sentiment using VADER."""

    analyzer = SentimentIntensityAnalyzer()
    results = []

    for text in texts:

        scores = analyzer.polarity_scores(text)
        compound = scores["compound"]

        if compound >= 0.05:
            label = "positive"
        elif compound <= -0.05:
            label = "negative"
        else:
            label = "neutral"

        results.append({
            "label": label,
            "score": compound
        })

    return results


def load_transformer():
    """Load a pretrained sentiment transformer."""

    device = 0 if torch.cuda.is_available() else -1

    return pipeline(
        task="sentiment-analysis",
        model=MODEL_NAME,
        device=device
    )


def transformer_sentiment(texts, classifier, batch_size=16):
    """Predict sentiment using a transformer."""

    predictions = classifier(
        list(texts),
        batch_size=batch_size,
        truncation=True,
        max_length=512
    )

    return [
        {
            "label": prediction["label"].lower(),
            "score": prediction["score"]
        }
        for prediction in predictions
    ]
