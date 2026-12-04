from functools import lru_cache
from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.recommender import recommend


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"


@lru_cache(maxsize=1)
def load_review_texts():
    """Combine available reviews per business."""

    reviews = pd.read_parquet(
        DATA_DIR / "reviews.parquet",
        columns=["business_id", "text"]
    )

    review_texts = (
        reviews.groupby("business_id")["text"]
        .apply(lambda texts: " ".join(texts.head(20)))
    )

    return review_texts


def create_business_documents(df):
    """Create a text document for each business."""

    df = df.copy()

    review_texts = load_review_texts()

    df["review_text"] = (
        df["business_id"]
        .map(review_texts)
        .fillna("")
    )

    df["document"] = (
        df["name"].fillna("") + " "
        + df["categories"].fillna("") + " "
        + df["attributes"].apply(
            lambda x: str(x) if isinstance(x, dict) else ""
        ) + " "
        + df["review_text"]
    )

    return df


def calculate_content_similarity(documents, query):
    """Calculate TF-IDF cosine similarity."""

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=20000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    document_vectors = vectorizer.fit_transform(documents)

    query_vector = vectorizer.transform([query])

    similarities = cosine_similarity(
        query_vector,
        document_vectors
    ).flatten()

    return similarities


def content_recommend(
    city,
    category,
    query,
    min_rating=3.5,
    min_reviews=10,
    content_weight=0.5,
    limit=10,
    **weights
):
    """Combine weighted and content-based recommendations."""

    if not 0 <= content_weight <= 1:
        raise ValueError(
            "Content weight must be between 0 and 1."
        )

    candidates = recommend(
        city=city,
        category=category,
        min_rating=min_rating,
        min_reviews=min_reviews,
        limit=200000,
        **weights
    )

    if candidates.empty:
        return candidates

    if not query.strip():
        return candidates.head(limit)

    df = create_business_documents(candidates)

    df["content_score"] = calculate_content_similarity(
        df["document"],
        query
    )

    df["hybrid_score"] = (
        (1 - content_weight) * df["recommendation_score"]
        + content_weight * df["content_score"]
    )

    return df.sort_values(
        "hybrid_score",
        ascending=False
    ).head(limit).reset_index(drop=True)
