import os
from pymongo import MongoClient
import requests
import json
from datetime import datetime

# Configuration
MONGO_URI = "mongodb+srv://admin:sSXVOERYmhkbL83I@cluster0.p0pqwkh.mongodb.net/FeatureStoreDB?appName=Cluster0"
OPENWEATHER_API_KEY = "2ce34a19dd931da566de1918baa6d2b7"
HYDERABAD_PAK_LAT = 25.3960
HYDERABAD_PAK_LON = 68.3578

def test_mongo():
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        client.server_info()
        print("✅ MongoDB Connection Successful")
        return client
    except Exception as e:
        print(f"❌ MongoDB Connection Failed: {e}")
        return None

def test_weather_api():
    url = f"http://api.openweathermap.org/data/2.5/air_pollution?lat={HYDERABAD_PAK_LAT}&lon={HYDERABAD_PAK_LON}&appid={OPENWEATHER_API_KEY}"
    try:
        response = requests.get(url)
        if response.status_code == 200:
            print("✅ OpenWeather API Connection Successful")
            data = response.json()
            print(f"   Sample Data: AQI={data['list'][0]['main']['aqi']}")
        else:
            print(f"❌ OpenWeather API Failed: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"❌ OpenWeather API Request Failed: {e}")

if __name__ == "__main__":
    print("Testing Connections...")
    client = test_mongo()
    test_weather_api()
    if client:
        client.close()
