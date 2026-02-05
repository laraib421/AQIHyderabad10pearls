import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

API_KEY = "2ce34a19dd931da566de1918baa6d2b7"
LAT = 25.3960
LON = 68.3578

def fetch_current_aqi():
    """Fetches current AQI data from OpenWeather."""
    url = f"http://api.openweathermap.org/data/2.5/air_pollution?lat={LAT}&lon={LON}&appid={API_KEY}"
    resp = requests.get(url)
    if resp.status_code == 200:
        return resp.json()['list'][0]
    return None

def fetch_weather():
    """Fetches current weather data from OpenWeather."""
    url = f"https://api.openweathermap.org/data/2.5/weather?lat={LAT}&lon={LON}&appid={API_KEY}&units=metric"
    resp = requests.get(url)
    if resp.status_code == 200:
        return resp.json()
    return None

def generate_synthetic_history(days=30):
    """
    Since we don't have access to paid historical API, 
    we generate synthetic data based on patterns for Hyderabad.
    """
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    dates = pd.date_range(start=start_date, end=end_date, freq='H')
    
    # Synthetic generator
    data = []
    for date in dates:
        # Simulate higher pollution in evenings/mornings, seasonal trends
        hour_factor = (np.sin(date.hour / 24 * 2 * np.pi) + 1) / 2 # 0 to 1
        
        # Base AQI components (randomized with some logic)
        co = 200 + hour_factor * 100 + np.random.normal(0, 20)
        no2 = 10 + hour_factor * 20 + np.random.normal(0, 5)
        o3 = 30 + (1-hour_factor) * 30 + np.random.normal(0, 10) # Higher in day
        pm2_5 = 15 + hour_factor * 50 + np.random.normal(0, 15) # Hyderabad can be dusty/polluted
        pm10 = 25 + hour_factor * 60 + np.random.normal(0, 20)
        
        # Weather simulation
        temp = 25 + 10 * np.sin((date.hour - 6) / 24 * 2 * np.pi) + np.random.normal(0, 2)
        humidity = 50 + 20 * np.cos((date.hour - 6) / 24 * 2 * np.pi) + np.random.normal(0, 5)
        wind = 2 + np.random.uniform(0, 5)
        
        if pm2_5 < 10: aqi = 1
        elif pm2_5 < 25: aqi = 2
        elif pm2_5 < 50: aqi = 3
        elif pm2_5 < 75: aqi = 4
        else: aqi = 5
        
        data.append({
            "timestamp": date,
            "co": max(0, co),
            "no": 0,
            "no2": max(0, no2),
            "o3": max(0, o3),
            "so2": max(0, 5 + np.random.normal(0, 2)),
            "pm2_5": max(0, pm2_5),
            "pm10": max(0, pm10),
            "nh3": 0,
            "aqi": aqi,
            "temperature_2m": temp,
            "relative_humidity_2m": humidity,
            "wind_speed_10m": wind
        })
        
    return pd.DataFrame(data)

def fetch_and_process_realtime():
    """
    Fetches real AQI and weather data.
    """
    pollution_data = fetch_current_aqi()
    weather_data = fetch_weather()
    
    if not pollution_data or not weather_data:
        return pd.DataFrame()
        
    components = pollution_data['components']
    record = {
        "timestamp": datetime.now(),
        "co": components['co'],
        "no": components.get('no', 0),
        "no2": components['no2'],
        "o3": components['o3'],
        "so2": components['so2'],
        "pm2_5": components['pm2_5'],
        "pm10": components['pm10'],
        "nh3": components['nh3'],
        "aqi": pollution_data['main']['aqi'],
        "temperature_2m": weather_data['main']['temp'],
        "relative_humidity_2m": weather_data['main']['humidity'],
        "wind_speed_10m": weather_data['wind']['speed']
    }
    return pd.DataFrame([record])
