import os

from dotenv import load_dotenv
from pymongo import MongoClient

# Load environment variables
load_dotenv()

# Database configuration
MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB = os.getenv("MONGO_DB")

# Establish database connection
client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)

# Select database
db = client[MONGO_DB]

# Test connection
if __name__ == "__main__":
    client.admin.command("ping")
    print("Successfully connected to MongoDB!")
