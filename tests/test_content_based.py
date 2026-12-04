from src.content_based import (
    calculate_content_similarity,
    content_recommend
)

import numpy as np
import pytest


def test_similarity_ranking():
    documents = [
        "Italian pizza pasta",
        "Japanese sushi ramen",
        "Coffee and pastries"
    ]

    scores = calculate_content_similarity(
        documents,
        "Italian pizza"
    )

    assert np.argmax(scores) == 0


def test_similarity_range():
    documents = [
        "Italian pizza",
        "Japanese sushi"
    ]

    scores = calculate_content_similarity(
        documents,
        "pizza"
    )

    assert np.all(scores >= 0)
    assert np.all(scores <= 1 + 1e-9)


def test_identical_document():
    scores = calculate_content_similarity(
        ["Italian pizza pasta"],
        "Italian pizza pasta"
    )

    assert scores[0] == pytest.approx(1.0)


def test_unrelated_query():
    scores = calculate_content_similarity(
        ["Italian pizza", "Japanese sushi"],
        "airplane"
    )

    assert np.allclose(scores, 0)


def test_invalid_content_weight():
    with pytest.raises(ValueError):
        content_recommend(
            city="Philadelphia",
            category="Restaurants",
            query="Pizza",
            content_weight=1.5
        )
