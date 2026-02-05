
import pandas as pd
from datetime import datetime
import os
import numpy as np
import pickle
import json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from src.utils.db import MongoDBClient
import joblib

class ModelTrainer:
    def __init__(self):
        self.db = MongoDBClient()
        self.scaler = StandardScaler()

    def load_data(self):
        df = self.db.get_features()
        if df.empty:
            raise ValueError("No training data found in Feature Store!")
        
        # Prepare X and y
        # Features ordered exactly as in the dashboard snippet
        feature_cols = [
            "pm10", "ozone", "carbon_monoxide", "sulphur_dioxide", "nitrogen_dioxide", 
            "temperature_2m", "relative_humidity_2m", "wind_speed_10m", 
            "hour", "day", "month", "lag1", "lag2", "lag3"
        ]
        target_col = 'pm2_5'
        
        # Drop rows with NaN
        df = df.dropna(subset=feature_cols + [target_col])
        
        return df[feature_cols], df[target_col]

    def train_and_evaluate(self):
        print("Loading data...")
        X, y = self.load_data()
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale data
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models
        models = {
            "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
            "GradientBoosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
            "RidgeRegression": Ridge(alpha=1.0),
        }
        
        # Neural Network
        tf_model = Sequential([
            Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
            Dense(32, activation='relu'),
            Dense(1)
        ])
        tf_model.compile(optimizer='adam', loss='mse')
        
        results = {}
        trained_models = {}
        
        for name, model in models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            
            rmse = np.sqrt(mean_squared_error(y_test, preds))
            r2 = r2_score(y_test, preds)
            results[name] = {"RMSE": float(rmse), "R2": float(r2), "MAE": float(mean_absolute_error(y_test, preds))}
            trained_models[name] = model

        print("Training TensorFlow MLP...")
        tf_model.fit(X_train_scaled, y_train, epochs=50, batch_size=32, verbose=0)
        tf_preds = tf_model.predict(X_test_scaled).flatten()
        results["TensorFlow_MLP"] = {
            "RMSE": float(np.sqrt(mean_squared_error(y_test, tf_preds))), 
            "R2": float(r2_score(y_test, tf_preds)),
            "MAE": float(mean_absolute_error(y_test, tf_preds))
        }

        best_model_name = max(results, key=lambda k: results[k]["R2"])
        print(f"Best Model: {best_model_name}")
        
        # Save metrics to JSON as requested by dashboard logic
        os.makedirs("models", exist_ok=True)
        with open("models/model_metrics.json", "w") as f:
            json.dump(results, f, indent=4)
            
        # Save Best Model to Registry and Local Path
        if best_model_name == "TensorFlow_MLP":
             tf_model.save("models/best_model.h5")
        else:
            joblib.dump(trained_models[best_model_name], "models/best_model.pkl")
            self.db.save_model(trained_models[best_model_name], model_name="best_aqi_model", local_path="models/best_model.pkl")

        # Save metrics to Cloud Feature Store as well
        self.db.save_metrics(results)

        return results, best_model_name

if __name__ == "__main__":
    trainer = ModelTrainer()
    metrics, best = trainer.train_and_evaluate()
    print("Training Complete.")
    print(json.dumps(metrics, indent=2))
