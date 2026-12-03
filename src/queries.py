from src.database import db

# Select collection
businesses = db["businesses"]

# Create a document
restaurant = {
    "business_id": "DEMO001",
    "name": "Seoul Garden",
    "city": "Seoul",
    "rating": 4.5,
    "categories": ["Restaurant", "Korean"],
    "attributes": {
        "wifi": True,
        "vegetarian": False,
        "price_range": 2
    }
}

# Insert document if it does not exist yet
businesses.update_one(
    {"business_id": "DEMO001"},
    {"$set": restaurant},
    upsert=True
)

# Retrieve document
result = businesses.find_one({"business_id": "DEMO001"})

print(result)
