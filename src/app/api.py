
from flask import Flask, jsonify, request
import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add root to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.utils.db import MongoDBClient

app = Flask(__name__)
db = MongoDBClient()

# This must match the order in models/train.py
FEATURE_ORDER = [
    "pm10", "ozone", "carbon_monoxide", "sulphur_dioxide", "nitrogen_dioxide", 
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m", 
    "hour", "day", "month", "lag1", "lag2", "lag3"
]

@app.route('/predict', methods=['GET'])
def predict():
    """Returns the next 3 days forecast as JSON."""
    model = db.load_model("best_aqi_model") # Loads from Registry
    df = db.get_features() # Loads from Feature Store
    
    if model is None or df.empty:
        return jsonify({"error": "Model or features not found in registry/store"}), 500
        
    latest = df.iloc[-1]
    
    # Simple recursive forecast for 72 hours
    preds = []
    current_state = latest.copy()
    
    # Ensure current_state has all naming conventions correct
    rename_map = {"co": "carbon_monoxide", "no2": "nitrogen_dioxide", "o3": "ozone", "so2": "sulphur_dioxide"}
    for k, v in rename_map.items():
        if k in current_state: current_state[v] = current_state[k]

    for i in range(1, 73):
        # Prepare feature vector
        future_date = datetime.now() + timedelta(hours=i)
        current_state["hour"] = future_date.hour
        current_state["day"] = future_date.day
        current_state["month"] = future_date.month
        
        # Build input
        input_data = pd.DataFrame([current_state[FEATURE_ORDER]]).fillna(0)
        p = model.predict(input_data)[0]
        
        preds.append({
            "hour": i,
            "timestamp": future_date.isoformat(),
            "predicted_pm2_5": float(p)
        })
        
        # Update lags for next prediction
        current_state["lag3"] = current_state["lag2"]
        current_state["lag2"] = current_state["lag1"]
        current_state["lag1"] = p

    return jsonify({
        "status": "success",
        "city": "Hyderabad",
        "forecast_count": len(preds),
        "predictions": preds,
        "model_registry_info": "best_aqi_model"
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy", "service": "AQI Oracle API"})

if __name__ == '__main__':
    # Streamlit usually runs on 8501, API on 5000
    app.run(port=5000, debug=False)
