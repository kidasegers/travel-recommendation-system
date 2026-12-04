# Travel Explorer — AI-Powered Travel Recommendation System

An end-to-end data engineering and applied AI project
that generates personalised travel recommendations
using business metadata, customer reviews, NLP and
content-based filtering.

## Overview

Travel Explorer helps users discover restaurants,
cafés, hotels, museums and other destinations based
on their individual preferences.

The system combines business ratings, popularity,
AI generated sentiment scores and natural-language
search to generate personalised recommendations.

## Features

- NoSQL data storage using MongoDB
- Automated data ingestion and preprocessing
- Exploratory data analysis
- Transformer-based sentiment analysis
- Comparison of VADER and RoBERTa
- Personalised weighted recommendation algorithm
- TF-IDF and cosine similarity
- Natural-language search
- Interactive Streamlit dashboard
- Geographical visualisation
- CSV export
- 22 automated unit tests
- Docker Compose deployment

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Database | MongoDB |
| Database driver | PyMongo |
| Data processing | Pandas, NumPy |
| Data storage | JSON, Parquet |
| NLP | Hugging Face, RoBERTa, VADER |
| Machine learning | Scikit-learn |
| Deep learning | PyTorch, CUDA |
| Visualisation | Matplotlib, Seaborn |
| Frontend | Streamlit |
| Testing | Pytest |
| Deployment | Docker, Docker Compose |

## Dataset

The project uses the Yelp Open Dataset.

https://www.yelp.com/dataset

The dataset contains business metadata, geographical
coordinates, categories, ratings and customer reviews.

A subset of 100,000 reviews is used for sentiment
processing.

Raw and processed datasets are excluded from this
repository.

## Architecture

```mermaid
flowchart TD
    A[Yelp JSON Dataset] --> B[Data Ingestion]
    B --> C[(MongoDB)]
    C --> D[Preprocessing]
    D --> E[Parquet Files]
    E --> F[RoBERTa Sentiment Analysis]
    F --> G[Business Sentiment Features]
    C --> H[Recommendation Engine]
    G --> H
    E --> I[TF-IDF and Cosine Similarity]
    I --> H
    H --> J[Streamlit Dashboard]
    J --> K[User]
```

## Recommendation Methodology

The recommendation engine combines:

- Normalised business ratings
- Logarithmic popularity scores
- AI-generated sentiment scores
- Sentiment reliability
- User preference profiles
- TF-IDF content similarity

Sentiment reliability depends on the number of
analysed reviews. Businesses without sentiment data
are ranked using the available features.

Users can adjust the importance of textual relevance
and select different preference profiles.

## Application Screenshots

### Recommendations

![Recommendations](docs/recommendations.png)

### Personalised Search

![Search](docs/personalized_search.png)

### Interactive Map

![Map](docs/map.png)

### Analytics

![Analytics](docs/analytics.png)

## Project Structure

```text
travel-recommendation/
├── dashboard/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── notebooks/
├── src/
│   ├── database.py
│   ├── ingestion.py
│   ├── preprocessing.py
│   ├── queries.py
│   ├── sentiment.py
│   ├── sentiment_processing.py
│   ├── recommender.py
│   └── content_based.py
├── tests/
├── compose.yaml
├── Dockerfile
├── requirements.txt
├── requirements-app.txt
└── README.md
```

## Installation

### Prerequisites

- Python
- Docker Desktop
- Git
- Yelp Open Dataset

### Data Preparation

Download the Yelp Open Dataset and place the
business and review JSON files in `data/raw/`.

Create and activate a Python virtual environment.

Install the development dependencies, including a
compatible PyTorch build for your hardware.

Create a `.env` file containing:

```env
MONGO_URI=mongodb://localhost:27017
MONGO_DB=travel_recommendation
```

Start MongoDB:

```bash
docker compose up -d mongodb
```

Run the data pipeline:

```bash
python -m src.ingestion
python -m src.preprocessing
python -m src.sentiment_processing
```

### Launch the Application

Once the data pipeline has completed:

```bash
docker compose up -d --build
```

Open:

http://localhost:8501

### Run Tests

```bash
python -m pytest -v
```

## Limitations

- Sentiment analysis covers only a subset of reviews.
- Star ratings are approximate sentiment labels.
- Recommendation weights are manually selected.
- TF-IDF primarily captures lexical similarity.
- Historical business information may be outdated.
- Recommendation quality has not been validated
  using real user interaction data.
- Deployment is intended for local development.

## Future Improvements

- Semantic search using sentence embeddings
- Vector database integration
- Improved sentiment coverage
- Learning-to-rank models
- User feedback and recommendation evaluation
- CI/CD integration
- Cloud deployment

## Author

Kida Segers

MSc Mathematical Engineering — KU Leuven

Interests: Applied AI, Machine Learning, Data Science
and Data & AI Consulting.
