from src.database import db


def get_cities():
    """Retrieve all unique cities."""

    return sorted(db.businesses.distinct("city"))


def get_top_cities(limit=10):
    """Find cities with the most open businesses."""

    pipeline = [
        {"$match": {"is_open": 1}},
        {
            "$group": {
                "_id": {
                    "city": "$city",
                    "state": "$state"
                },
                "business_count": {"$sum": 1},
                "average_rating": {"$avg": "$stars"}
            }
        },
        {"$sort": {"business_count": -1}},
        {"$limit": limit},
        {
            "$project": {
                "_id": 0,
                "city": "$_id.city",
                "state": "$_id.state",
                "business_count": 1,
                "average_rating": 1
            }
        }
    ]

    return list(db.businesses.aggregate(pipeline))


def get_top_categories(limit=20):
    """Find the most common business categories."""

    pipeline = [
        {
            "$match": {
                "categories": {"$type": "string"},
                "is_open": 1
            }
        },
        {
            "$project": {
                "categories": {
                    "$split": ["$categories", ","]
                }
            }
        },
        {"$unwind": "$categories"},
        {
            "$project": {
                "category": {
                    "$trim": {"input": "$categories"}
                }
            }
        },
        {"$match": {"category": {"$ne": ""}}},
        {
            "$group": {
                "_id": "$category",
                "business_count": {"$sum": 1}
            }
        },
        {"$sort": {"business_count": -1}},
        {"$limit": limit},
        {
            "$project": {
                "_id": 0,
                "category": "$_id",
                "business_count": 1
            }
        }
    ]

    return list(db.businesses.aggregate(pipeline))


def get_top_businesses(
    city,
    min_rating=4.0,
    min_reviews=50,
    limit=10
):
    """Retrieve highly rated businesses in a city."""

    pipeline = [
        {
            "$match": {
                "city": city,
                "is_open": 1,
                "stars": {"$gte": min_rating},
                "review_count": {"$gte": min_reviews}
            }
        },
        {
            "$sort": {
                "stars": -1,
                "review_count": -1
            }
        },
        {"$limit": limit},
        {
            "$project": {
                "_id": 0,
                "business_id": 1,
                "name": 1,
                "city": 1,
                "state": 1,
                "stars": 1,
                "review_count": 1,
                "categories": 1
            }
        }
    ]

    return list(db.businesses.aggregate(pipeline))


def get_rating_distribution():
    """Calculate the distribution of business ratings."""

    pipeline = [
        {
            "$group": {
                "_id": "$stars",
                "business_count": {"$sum": 1}
            }
        },
        {"$sort": {"_id": 1}},
        {
            "$project": {
                "_id": 0,
                "stars": "$_id",
                "business_count": 1
            }
        }
    ]

    return list(db.businesses.aggregate(pipeline))


def get_review_statistics(limit=20):
    """Calculate review statistics per business."""

    pipeline = [
        {
            "$group": {
                "_id": "$business_id",
                "sample_review_count": {"$sum": 1},
                "average_review_rating": {
                    "$avg": "$stars"
                },
                "average_usefulness": {
                    "$avg": "$useful"
                }
            }
        },
        {"$sort": {"sample_review_count": -1}},
        {"$limit": limit},
        {
            "$lookup": {
                "from": "businesses",
                "localField": "_id",
                "foreignField": "business_id",
                "as": "business"
            }
        },
        {"$unwind": "$business"},
        {
            "$project": {
                "_id": 0,
                "business_id": "$_id",
                "name": "$business.name",
                "city": "$business.city",
                "state": "$business.state",
                "sample_review_count": 1,
                "average_review_rating": 1,
                "average_usefulness": 1,
                "overall_rating": "$business.stars",
                "overall_review_count": "$business.review_count"
            }
        }
    ]

    return list(db.reviews.aggregate(pipeline))
