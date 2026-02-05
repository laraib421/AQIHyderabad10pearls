import os
import pymongo
import pickle
import pandas as pd
from datetime import datetime
import bson.binary

MONGO_URI = "mongodb+srv://admin:sSXVOERYmhkbL83I@cluster0.p0pqwkh.mongodb.net/FeatureStoreDB?appName=Cluster0"
DB_NAME = "FeatureStoreDB"

class MongoDBClient:
    def __init__(self):
        self.client = pymongo.MongoClient(MONGO_URI)
        self.db = self.client[DB_NAME]
        self.features_collection = self.db["aqi_features"]
        self.models_collection = self.db["models"]
        
    def save_features(self, df: pd.DataFrame):
        """Saves a pandas DataFrame to the feature store."""
        records = df.to_dict("records")
        if records:
            # Upsert based on timestamp to avoid duplicates
            for record in records:
                self.features_collection.update_one(
                    {"timestamp": record["timestamp"]}, 
                    {"$set": record}, 
                    upsert=True
                )
        print(f"Saved {len(records)} records to Feature Store.")

    def get_features(self) -> pd.DataFrame:
        """Retrieves all features from the feature store sorted by timestamp."""
        cursor = self.features_collection.find().sort("timestamp", 1)
        df = pd.DataFrame(list(cursor))
        if "_id" in df.columns:
            df = df.drop(columns=["_id"])
        return df

    def save_model(self, model, model_name="aqi_predictor", local_path="model.pkl"):
        """Saves a trained model to the Model Registry (MongoDB) and locally."""
        # Save locally first
        # ensure directory exists
        dirname = os.path.dirname(local_path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        with open(local_path, "wb") as f:
            pickle.dump(model, f)
            
        # Read bytes and save to Mongo
        with open(local_path, "rb") as f:
            model_bytes = f.read()
            
        self.models_collection.update_one(
            {"model_name": model_name},
            {
                "$set": {
                    "model_name": model_name,
                    "model_bytes": bson.binary.Binary(model_bytes),
                    "timestamp": datetime.now(),
                    "meta": "RandomForestRegressor"
                }
            },
            upsert=True
        )
        print(f"Model '{model_name}' saved to Registry.")

    def load_model(self, model_name="aqi_predictor"):
        """Loads a model from the Model Registry."""
        doc = self.models_collection.find_one({"model_name": model_name})
        if doc and "model_bytes" in doc:
            model = pickle.loads(doc["model_bytes"])
            return model
        return None

    def save_metrics(self, metrics: dict):
        """Saves model metrics to the database."""
        self.db["model_metrics"].update_one(
            {"type": "latest_evaluation"},
            {"$set": {"type": "latest_evaluation", "data": metrics, "timestamp": datetime.now()}},
            upsert=True
        )

    def get_metrics(self):
        """Retrieves latest model metrics from the database."""
        doc = self.db["model_metrics"].find_one({"type": "latest_evaluation"})
        if doc:
            return doc["data"]
        return {}
