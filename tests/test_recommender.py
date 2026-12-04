import pandas as pd
import numpy as np
import pytest

from src.recommender import (
    calculate_scores,
    recommend
)


def create_test_data():
    return pd.DataFrame({
        "stars": [5.0, 3.0, 1.0],
        "review_count": [100, 50, 10],
        "sentiment_score": [1.0, 0.0, np.nan],
        "sentiment_review_count": [100, 10, np.nan]
    })


def test_rating_normalisation():
    result = calculate_scores(create_test_data())

    assert result["rating_score"].tolist() == [
        1.0, 0.5, 0.0
    ]


def test_popularity_range():
    result = calculate_scores(create_test_data())

    assert result["popularity_score"].between(0, 1).all()


def test_popularity_order():
    result = calculate_scores(create_test_data())

    assert (
        result.loc[0, "popularity_score"]
        > result.loc[1, "popularity_score"]
        > result.loc[2, "popularity_score"]
    )


def test_sentiment_reliability():
    result = calculate_scores(create_test_data())

    assert result.loc[1, "sentiment_reliability"] == 0.5


def test_missing_sentiment():
    result = calculate_scores(create_test_data())

    assert result.loc[2, "sentiment_reliability"] == 0


def test_invalid_weights():
    with pytest.raises(ValueError):
        recommend(
            city="Philadelphia",
            category="Restaurants",
            rating_weight=-0.5
        )
