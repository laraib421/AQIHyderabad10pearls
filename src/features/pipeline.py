import pandas as pd
import numpy as np
from src.utils.db import MongoDBClient
from src.utils.api import fetch_and_process_realtime, generate_synthetic_history
from datetime import datetime

class FeaturePipeline:
    def __init__(self):
        self.db = MongoDBClient()

    def feature_engineering(self, df):
        if df.empty:
            return df
            
        # Rename columns to match the dashboard's preferred names
        rename_map = {
            "co": "carbon_monoxide",
            "no2": "nitrogen_dioxide",
            "o3": "ozone",
            "so2": "sulphur_dioxide"
        }
        df = df.rename(columns=rename_map)
        
        df['datetime'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['datetime'].dt.hour
        df['day'] = df['datetime'].dt.day
        df['month'] = df['datetime'].dt.month
        df['day_of_week'] = df['datetime'].dt.dayofweek
        
        # AQI change rate
        df = df.sort_values('timestamp')
        df['aqi_change_rate'] = df['aqi'].diff().fillna(0)
        
        # Lags for PM2.5 (as used in the dashboard forecast logic)
        df['lag1'] = df['pm2_5'].shift(1).fillna(method='bfill')
        df['lag2'] = df['pm2_5'].shift(2).fillna(method='bfill')
        df['lag3'] = df['pm2_5'].shift(3).fillna(method='bfill')
        
        return df

    def run_backfill(self, days=90):
        print(f"Running backfill for last {days} days...")
        raw_df = generate_synthetic_history(days=days)
        processed_df = self.feature_engineering(raw_df)
        self.db.save_features(processed_df)
        print("Backfill complete.")

    def run_update(self):
        print("Running real-time update...")
        raw_df = fetch_and_process_realtime()
        if not raw_df.empty:
            processed_df = self.feature_engineering(raw_df)
            self.db.save_features(processed_df)
            print("Real-time data saved.")
        else:
            print("No real-time data fetched.")

if __name__ == "__main__":
    pipeline = FeaturePipeline()
    # Initial run: Backfill if DB is empty, otherwise just update?
    # For demo purposes, we'll always ensure some data exists
    # Check if DB has data
    if pipeline.db.features_collection.count_documents({}) == 0:
        pipeline.run_backfill()
    else:
        pipeline.run_update()
