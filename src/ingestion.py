import json
from pathlib import Path

from pymongo import UpdateOne
from src.database import db


# Configuration
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
BATCH_SIZE = 1000


def ingest_json(file_path, collection_name, id_field, limit=None):
    """Import a JSON Lines file into MongoDB in batches."""

    collection = db[collection_name]
    collection.create_index(id_field, unique=True)

    batch = []
    total = 0

    with open(file_path, "r", encoding="utf-8") as file:

        for line in file:

            document = json.loads(line)

            operation = UpdateOne(
                {id_field: document[id_field]},
                {"$set": document},
                upsert=True
            )

            batch.append(operation)
            total += 1

            if len(batch) >= BATCH_SIZE:
                collection.bulk_write(batch, ordered=False)
                batch.clear()

                print(f"{collection_name}: {total:,} processed")

            if limit is not None and total >= limit:
                break

        # Insert remaining records
        if batch:
            collection.bulk_write(batch, ordered=False)

    print(f"Finished {collection_name}: {total:,} records")


if __name__ == "__main__":

    ingest_json(
        DATA_DIR / "yelp_academic_dataset_business.json",
        "businesses",
        "business_id"
    )

    ingest_json(
        DATA_DIR / "yelp_academic_dataset_review.json",
        "reviews",
        "review_id",
        limit=100000
    )
