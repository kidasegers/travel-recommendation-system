import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.database import db


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"


@lru_cache(maxsize=1)
def load_sentiment():
    """Load business-level sentiment features."""

    return pd.read_parquet(
        DATA_DIR / "business_sentiment.parquet"
    )


def get_candidates(city, category, min_rating=3.5,
                   min_reviews=10):
    """Retrieve matching businesses from MongoDB."""

    category_pattern = (
        r"(^|,\s*)" + re.escape(category) + r"\s*(,|$)"
    )

    query = {
        "city": city,
        "is_open": 1,
        "stars": {"$gte": min_rating},
        "review_count": {"$gte": min_reviews},
        "categories": {
            "$regex": category_pattern,
            "$options": "i"
        }
    }

    return pd.DataFrame(
        list(db.businesses.find(query, {"_id": 0}))
    )


def calculate_scores(df):
    """Calculate recommendation features."""

    df = df.copy()

    # Normalised rating
    df["rating_score"] = (df["stars"] - 1) / 4

    # Logarithmic popularity score
    popularity = np.log1p(df["review_count"])

    df["popularity_score"] = (
        popularity / popularity.max()
    )

    # Sentiment normalisation
    df["normalised_sentiment"] = (
        df["sentiment_score"] + 1
    ) / 2

    # Sentiment reliability
    n = df["sentiment_review_count"].fillna(0)

    df["sentiment_reliability"] = n / (n + 10)

    return df


def recommend(
    city,
    category,
    min_rating=3.5,
    min_reviews=10,
    rating_weight=0.5,
    popularity_weight=0.3,
    sentiment_weight=0.2,
    limit=10
):
    """Generate ranked travel recommendations."""

    weights = [
        rating_weight,
        popularity_weight,
        sentiment_weight
    ]

    if any(w < 0 for w in weights):
        raise ValueError("Weights must be non-negative.")

    if rating_weight + popularity_weight <= 0:
        raise ValueError(
            "Rating or popularity weight must be positive."
        )

    candidates = get_candidates(
        city, category, min_rating, min_reviews
    )

    if candidates.empty:
        return candidates

    sentiment = load_sentiment()

    df = candidates.merge(
        sentiment,
        on="business_id",
        how="left"
    )

    df = calculate_scores(df)

    # Reduce sentiment influence when evidence is limited
    effective_sentiment_weight = (
        sentiment_weight * df["sentiment_reliability"]
    )

    # Weighted recommendation score
    df["recommendation_score"] = (
        rating_weight * df["rating_score"]
        + popularity_weight * df["popularity_score"]
        + effective_sentiment_weight
        * df["normalised_sentiment"].fillna(0)
    ) / (
        rating_weight
        + popularity_weight
        + effective_sentiment_weight
    )

    return df.sort_values(
        "recommendation_score",
        ascending=False
    ).head(limit).reset_index(drop=True)
