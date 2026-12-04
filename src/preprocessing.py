import json
from pathlib import Path

import pandas as pd

from src.database import db


# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def load_businesses():
    """Load business documents from MongoDB."""
    return pd.DataFrame(
        list(db.businesses.find({}, {"_id": 0}))
    )


def load_reviews():
    """Load review documents from MongoDB."""
    return pd.DataFrame(
        list(db.reviews.find({}, {"_id": 0}))
    )


def parse_categories(value):
    """Convert category strings into lists."""

    if isinstance(value, str):
        return [
            category.strip()
            for category in value.split(",")
            if category.strip()
        ]

    if isinstance(value, list):
        return value

    return []


def clean_businesses(df):
    """Clean and transform business data."""

    df = df.copy()

    # Remove missing essential values
    df = df.dropna(
        subset=["business_id", "name", "city", "stars"]
    )

    # Remove duplicate identifiers
    df = df.drop_duplicates(subset="business_id")

    # Standardise text fields
    for column in ["name", "city", "state"]:
        df[column] = df[column].str.strip()

    # Validate numerical features
    df["stars"] = pd.to_numeric(
        df["stars"], errors="coerce"
    )

    df["review_count"] = pd.to_numeric(
        df["review_count"], errors="coerce"
    )

    df = df[df["stars"].between(1, 5)]
    df = df[df["review_count"] >= 0]

    # Convert categories into lists
    df["categories"] = df["categories"].apply(
        parse_categories
    )

    # Handle missing attributes
    df["attributes"] = df["attributes"].apply(
        lambda x: x if isinstance(x, dict) else {}
    )

    # Preserve unknown opening hours
    df["hours"] = df["hours"].apply(
        lambda x: x if isinstance(x, dict) else None
    )

    # Convert open status to Boolean
    df["is_open"] = df["is_open"].map({
        1: True,
        0: False
    }).astype("boolean")

    # Validate geographical coordinates
    df["latitude"] = pd.to_numeric(
        df["latitude"], errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"], errors="coerce"
    )

    df.loc[
        ~df["latitude"].between(-90, 90),
        "latitude"
    ] = float("nan")

    df.loc[
        ~df["longitude"].between(-180, 180),
        "longitude"
    ] = float("nan")

    # Feature engineering
    df["category_count"] = df["categories"].str.len()

    return df.reset_index(drop=True)


def clean_reviews(df):
    """Clean and transform review data."""

    df = df.copy()

    # Remove missing essential values
    df = df.dropna(
        subset=["review_id", "business_id", "text", "stars"]
    )

    # Remove duplicate identifiers
    df = df.drop_duplicates(subset="review_id")

    # Clean review text
    df["text"] = df["text"].str.strip()
    df = df[df["text"] != ""]

    # Validate ratings
    df["stars"] = pd.to_numeric(
        df["stars"], errors="coerce"
    )

    df = df[df["stars"].between(1, 5)]

    # Convert dates
    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

    # Feature engineering
    df["review_length"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    return df.reset_index(drop=True)


def validate_relationships(businesses, reviews):
    """Retain reviews belonging to valid businesses."""

    valid_reviews = reviews["business_id"].isin(
        businesses["business_id"]
    )

    print(f"Unmatched reviews: {(~valid_reviews).sum():,}")

    return reviews[valid_reviews].reset_index(drop=True)


def save_processed_data(businesses, reviews):
    """Export processed datasets to Parquet."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    businesses = businesses.copy()

    # Serialise nested dictionaries for Parquet compatibility
    for column in ["attributes", "hours"]:
        businesses[column] = businesses[column].apply(
            lambda x: json.dumps(x)
            if isinstance(x, dict) else None
        )

    businesses.to_parquet(
        OUTPUT_DIR / "businesses.parquet",
        index=False
    )

    reviews.to_parquet(
        OUTPUT_DIR / "reviews.parquet",
        index=False
    )

    print("Processed datasets saved successfully!")


def run_preprocessing():
    """Execute the complete preprocessing pipeline."""

    print("Loading data from MongoDB...")

    businesses = load_businesses()
    reviews = load_reviews()

    print(f"Raw businesses: {len(businesses):,}")
    print(f"Raw reviews: {len(reviews):,}")

    print("Cleaning data...")

    businesses = clean_businesses(businesses)
    reviews = clean_reviews(reviews)

    reviews = validate_relationships(businesses, reviews)

    print(f"Clean businesses: {len(businesses):,}")
    print(f"Clean reviews: {len(reviews):,}")

    save_processed_data(businesses, reviews)


if __name__ == "__main__":
    run_preprocessing()
