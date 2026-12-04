import sys
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.database import db
from src.recommender import recommend
from src.content_based import content_recommend


# Page configuration
st.set_page_config(
    page_title="Travel Explorer",
    page_icon="🌍",
    layout="wide"
)


PROFILES = {
    "Balanced": {
        "rating_weight": 0.5,
        "popularity_weight": 0.3,
        "sentiment_weight": 0.2
    },
    "Quality focused": {
        "rating_weight": 0.8,
        "popularity_weight": 0.1,
        "sentiment_weight": 0.1
    },
    "Popular places": {
        "rating_weight": 0.3,
        "popularity_weight": 0.6,
        "sentiment_weight": 0.1
    },
    "Review focused": {
        "rating_weight": 0.3,
        "popularity_weight": 0.1,
        "sentiment_weight": 0.6
    }
}


CATEGORIES = [
    "Restaurants",
    "Coffee & Tea",
    "Hotels",
    "Museums",
    "Shopping",
    "Parks",
    "Nightlife",
    "Arts & Entertainment",
    "Bakeries",
    "Bars"
]


@st.cache_data(ttl=600)
def load_cities():
    """Retrieve available destinations."""

    return sorted(
        db.businesses.distinct(
            "city",
            {"is_open": 1}
        )
    )


@st.cache_data(ttl=600)
def search_businesses(
    city,
    category,
    query,
    min_rating,
    min_reviews,
    profile,
    content_weight,
    limit
):
    """Retrieve personalised recommendations."""

    weights = PROFILES[profile]

    parameters = {
        "city": city,
        "category": category,
        "min_rating": min_rating,
        "min_reviews": min_reviews,
        "limit": limit,
        **weights
    }

    if query.strip():
        return content_recommend(
            query=query,
            content_weight=content_weight,
            **parameters
        )

    return recommend(**parameters)


# Header
st.title("🌍 Travel Explorer")

st.markdown(
    "Discover personalised travel recommendations "
    "powered by AI, reviews and business data."
)


# Sidebar
st.sidebar.header("Travel preferences")

cities = load_cities()

if not cities:
    st.error("No destinations available.")
    st.stop()

default_city = (
    cities.index("Philadelphia")
    if "Philadelphia" in cities
    else 0
)

city = st.sidebar.selectbox(
    "Destination",
    cities,
    index=default_city
)

category = st.sidebar.selectbox(
    "Category",
    CATEGORIES
)

min_rating = st.sidebar.slider(
    "Minimum rating",
    min_value=1.0,
    max_value=5.0,
    value=4.0,
    step=0.5
)

min_reviews = st.sidebar.slider(
    "Minimum number of reviews",
    min_value=1,
    max_value=200,
    value=20
)

profile = st.sidebar.selectbox(
    "Preference profile",
    list(PROFILES.keys())
)

content_weight = st.sidebar.slider(
    "Text relevance weight",
    min_value=0.0,
    max_value=1.0,
    value=0.6,
    step=0.1
)

limit = st.sidebar.slider(
    "Number of recommendations",
    min_value=5,
    max_value=30,
    value=10
)


# Search
query = st.text_input(
    "What are you looking for?",
    placeholder="e.g. Italian pizza pasta"
)

st.caption(
    "Leave the search empty for general recommendations."
)


# Generate recommendations
with st.spinner("Finding the best places for you..."):

    results = search_businesses(
        city,
        category,
        query,
        min_rating,
        min_reviews,
        profile,
        content_weight,
        limit
    )


if results.empty:

    st.warning(
        "No matching businesses found. "
        "Try adjusting your filters."
    )

    st.stop()


score_column = (
    "hybrid_score"
    if "hybrid_score" in results.columns
    else "recommendation_score"
)


# Summary metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Recommendations",
    len(results)
)

col2.metric(
    "Average rating",
    f"{results['stars'].mean():.2f}"
)

col3.metric(
    "Total Yelp reviews",
    f"{results['review_count'].sum():,}"
)

col4.metric(
    "With AI sentiment",
    int(results["sentiment_score"].notna().sum())
)


# Application tabs
tab1, tab2, tab3 = st.tabs([
    "Recommendations",
    "Map",
    "Analytics"
])


# Recommendation cards
with tab1:

    st.subheader(f"Discover {category} in {city}")

    for rank, (_, row) in enumerate(
        results.iterrows(), start=1
    ):

        with st.container(border=True):

            left, right = st.columns([3, 1])

            with left:

                st.subheader(
                    f"{rank}. {row['name']}"
                )

                st.write(
                    f"⭐ {row['stars']:.1f} / 5"
                    f" · {row['review_count']:,} reviews"
                )

                st.caption(
                    f"{row['address']}, "
                    f"{row['city']}, {row['state']}"
                )

                st.caption(row["categories"])

            with right:

                score = float(row[score_column])

                st.metric(
                    "Match score",
                    f"{score:.3f}"
                )

                st.progress(
                    min(max(score, 0.0), 1.0)
                )

            if pd.notna(row["sentiment_score"]):

                st.write(
                    f"Positive reviews: "
                    f"{row['positive_ratio']:.0%}"
                    f" · Negative reviews: "
                    f"{row['negative_ratio']:.0%}"
                )

                st.caption(
                    f"Based on "
                    f"{int(row['sentiment_review_count'])}"
                    f" AI-analysed reviews"
                )

            else:

                st.caption(
                    "AI sentiment unavailable"
                )

            with st.expander("Score breakdown"):

                st.write(
                    f"Rating score: "
                    f"{row['rating_score']:.3f}"
                )

                st.write(
                    f"Popularity score: "
                    f"{row['popularity_score']:.3f}"
                )

                st.write(
                    f"Sentiment reliability: "
                    f"{row['sentiment_reliability']:.1%}"
                )

                if "content_score" in results.columns:

                    st.write(
                        f"Text similarity: "
                        f"{row['content_score']:.3f}"
                    )


# Map
with tab2:

    st.subheader("Explore recommended locations")

    map_data = results[
        ["latitude", "longitude"]
    ].dropna()

    if not map_data.empty:

        st.map(map_data)

    else:

        st.info("No location data available.")


# Analytics
with tab3:

    st.subheader("Recommendation scores")

    chart_data = results.set_index("name")[
        score_column
    ]

    st.bar_chart(chart_data)

    st.subheader("Detailed results")

    columns = [
        "name",
        "stars",
        "review_count",
        "recommendation_score",
        "sentiment_score"
    ]

    if "content_score" in results.columns:

        columns.extend([
            "content_score",
            "hybrid_score"
        ])

    st.dataframe(
        results[columns],
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        label="Download recommendations",
        data=results[columns].to_csv(index=False),
        file_name="recommendations.csv",
        mime="text/csv"
    )


# Footer
st.divider()

st.caption(
    "Powered by MongoDB, Python, RoBERTa, "
    "TF-IDF and cosine similarity. "
    "Based on historical Yelp Open Dataset data."
)
