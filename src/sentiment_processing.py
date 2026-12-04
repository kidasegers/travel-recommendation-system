import time
from pathlib import Path

import pandas as pd

from src.sentiment import (
    load_transformer,
    transformer_sentiment
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

CHUNK_SIZE = 1000
BATCH_SIZE = 16


def process_reviews():
    """Generate sentiment predictions for all reviews."""

    reviews = pd.read_parquet(
        DATA_DIR / "reviews.parquet"
    )

    classifier = load_transformer()

    results = []
    start = time.perf_counter()

    for i in range(0, len(reviews), CHUNK_SIZE):

        chunk = reviews.iloc[i:i + CHUNK_SIZE].copy()

        predictions = transformer_sentiment(
            chunk["text"].tolist(),
            classifier,
            batch_size=BATCH_SIZE
        )

        chunk["sentiment"] = [
            p["label"] for p in predictions
        ]

        chunk["sentiment_confidence"] = [
            p["score"] for p in predictions
        ]

        results.append(chunk)

        elapsed = time.perf_counter() - start

        print(
            f"Processed {min(i + CHUNK_SIZE, len(reviews)):,}"
            f" / {len(reviews):,} reviews "
            f"| {elapsed:.1f} seconds"
        )

    reviews = pd.concat(results, ignore_index=True)

    reviews.to_parquet(
        DATA_DIR / "reviews_with_sentiment.parquet",
        index=False
    )

    return reviews


def aggregate_sentiment(reviews):
    """Calculate sentiment features per business."""

    sentiment_counts = pd.crosstab(
        reviews["business_id"],
        reviews["sentiment"]
    )

    sentiment_counts = sentiment_counts.reindex(
        columns=["positive", "neutral", "negative"],
        fill_value=0
    )

    sentiment_counts["sentiment_review_count"] = (
        sentiment_counts.sum(axis=1)
    )

    for label in ["positive", "neutral", "negative"]:

        sentiment_counts[f"{label}_ratio"] = (
            sentiment_counts[label]
            / sentiment_counts["sentiment_review_count"]
        )

    sentiment_counts["sentiment_score"] = (
        sentiment_counts["positive_ratio"]
        - sentiment_counts["negative_ratio"]
    )

    return sentiment_counts.reset_index()


if __name__ == "__main__":

    reviews = process_reviews()

    business_sentiment = aggregate_sentiment(reviews)

    business_sentiment.to_parquet(
        DATA_DIR / "business_sentiment.parquet",
        index=False
    )

    print("Sentiment processing completed!")
