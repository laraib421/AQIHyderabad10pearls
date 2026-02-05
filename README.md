# 💎 AQI Predictor – Hyderabad

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)
[![CI/CD Pipelines](https://github.com/laraibliaquat/aqi_prediction_hyderabad/actions/workflows/feature_pipeline.yml/badge.svg)](https://github.com/laraibliaquat/aqi_prediction_hyderabad/actions)

An end-to-end Air Quality Index (AQI) forecasting system for **Hyderabad, Pakistan**. This project leverages **Real-Time Feature Engineering**, **MLOps best practices**, and a **Premium Dark-Mode Interface** to provide accurate 3-day PM2.5 predictions.

---

## 🚀 Key Features

*   **Real-time Feature Pipeline:** Automatically fetches live pollutant and weather data from **OpenWeather API**.
*   **Persistent Feature Store:** Uses **MongoDB Cloud** as a central repository for processed features and historical backfills.
*   **Model Registry:** Automated serialization and storage of champion models (XGBoost, RandomForest, TensorFlow).
*   **72-Hour Forecasting:** Deep recursive prediction logic for short-term atmosphere modeling.
*   **Advanced Diagnostics:** Integrated **SHAP (SHapley Additive exPlanations)** for feature importance and model interpretability.
*   **Automated MLOps:** GitHub Actions workflows for hourly data ingestion and daily model re-training.
*   **Premium UI:** A high-end dark-themed dashboard with glassmorphism effects and novice-friendly pollutant guides.

---

## 🛠️ Technology Stack

| Component | Technology |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Data Engine** | Pandas, Numpy, MongoDB (Feature Store) |
| **Machine Learning** | Scikit-Learn, TensorFlow |
| **API Integration** | OpenWeather AQI & Weather APIs |
| **UI/UX** | Streamlit (Custom CSS/Glassmorphism), Plotly |
| **Automation** | GitHub Actions (CI/CD) |
| **Registry** | MongoDB Model Registry |
| **Interpretability** | SHAP |

---

## 📂 Project Architecture

```text
aqi_prediction_hyderabad/
├── .github/workflows/       # Automated CI/CD (Feature & Training Pipelines)
├── models/                  # Local Model Registry & Metrics
├── notebooks/               # Exploratory Data Analysis (EDA)
├── src/
│   ├── app/                # UI (Streamlit) & API (Flask)
│   ├── features/           # Data Ingestion & Engineering Pipelines
│   ├── models/             # Training Logic & Evaluation
│   └── utils/              # API Clients & Database Connectors
├── config.py                # Global Configuration & API Keys
└── requirements.txt         # Project Dependencies
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/aqi_prediction_hyderabad.git
cd aqi_prediction_hyderabad
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Database Configuration
Ensure your `config.py` contains the correct **MongoDB URI** and **OpenWeather API Key**.

---

## 🏃 Driving the Pipelines

### 🛡️ 1. Start the Feature Pipeline
This will fetch real-time data and populate the MongoDB Feature Store.
```bash
python src/features/pipeline.py
```

### 🧠 2. Execute Model Training
This evaluates multiple models, selects the champion, and updates the Registry.
```bash
python src/models/train.py
```

### 📊 3. Launch the Premium Dashboard
```bash
streamlit run src/app/dashboard.py
```

### 🔌 4. Access the Forecast API
```bash
python src/app/api.py
# Endpoint: http://localhost:5000/predict
```

---

## 📈 Model Performance
The current champion model is selected based on **R² Score** across Gradient Boosting, Random Forest, and TensorFlow MLP architectures. Full metrics are stored automatically in `models/model_metrics.json`.

---

## 🛡️ Health & Safety Disclaimer
This system provides machine-learning-based estimates. For official health alerts, always refer to local environmental protection agencies.

---

**Developer:** Laraib Liaquat (10Pearls Internship Program)  
**Period:** 2026 
