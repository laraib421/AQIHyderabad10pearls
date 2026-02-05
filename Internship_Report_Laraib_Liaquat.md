# INTERNSHIP PROJECT REPORT: AQI PREDICTOR (HYDERABAD)

**Student Name:** Laraib Liaquat  
**Internship Organization:** 10Pearls  
**Project Title:** End-to-End Air Quality Index (AQI) Monitoring & ML Forecasting System  
**Date:** February 2026  

---

## 1. Executive Summary

This project develops a high-performance, automated Air Quality Index (AQI) monitoring and prediction system specifically tailored for Hyderabad, Pakistan. The objective was to move beyond static data presentation and build a complete MLOps (Machine Learning Operations) environment. 

The system automates the entire lifecycle of data: from real-time ingestion via APIs to feature engineering in a cloud-based Feature Store, model training in a versioned Registry, and finally, a premium user interface for citizens and decision-makers. The result is a proactive "Oracle" capable of predicting PM2.5 levels for the next 72 hours with high accuracy.

---

## 2. Problem Statement & Objectives

### 2.1 The Challenge
Hyderabad faces significant air quality challenges due to urbanization, dust, and industrial emissions. Traditional monitoring is often retrospective. There is a critical need for:
*   Real-time monitoring of multiple pollutants.
*   Future-looking forecasts to allow for health precautions.
*   Understandable explanations of *why* air quality is changing.

### 2.2 Project Objectives
1.  **Automation:** Zero-human intervention for daily data updates and model re-training.
2.  **Scalability:** Implementation of a persistent Feature Store (MongoDB).
3.  **Explainability:** Using SHAP diagnostics to ensure model transparency.
4.  **Premium UX:** Creating a visual experience that is both sophisticated and accessible to non-experts.

---

## 3. System Architecture & Technical Implementation

The project follows a modern MLOps architecture, divided into four distinct layers:

### 3.1 Data & Feature Engineering Layer
*   **Sources:** Real-time data is pulled from OpenWeather and AQICN APIs.
*   **Feature Store:** Processed features (lags, time-based components, change rates) are stored in **MongoDB Cloud**.
*   **Backfilling:** A 90-day historical simulation was implemented to ensure the model had a robust baseline for seasonal trends.

### 3.2 Machine Learning Pipeline
*   **Algorithms:** The system evaluates three distinct architectures:
    *   **Random Forest Regressor:** For handling complex non-linear relationships.
    *   **Ridge Regression:** For baseline statistical stability.
    *   **TensorFlow MLP (Multi-Layer Perceptron):** For deep learning patterns.
*   **Model Registry:** The "Champion Model" is selected based on R² and RMSE metrics and registered as a binary object in the Cloud Registry.

### 3.3 Automated CI/CD (GitHub Actions)
*   **Hourly Pipeline:** Ingests live weather/pollutant data every hour.
*   **Daily Pipeline:** Triggers model re-training to ensure the "Oracle" adapts to changing atmospheric patterns.

---

## 4. User Interface & Advanced Analytics

The frontend was developed using **Streamlit** with extensive custom CSS for a premium dark-mode aesthetic.

### 4.1 Key Dashboard Components
*   **Current Standing:** Large-scale visualization of PM2.5 with color-coded health advisories.
*   **Predictive Horizon:** A 3-day forecast visualization using recursive modeling.
*   **AI Climate Simulator:** Users can manually adjust temperature or humidity to see how it affects predicted pollution levels.
*   **SHAP Diagnostics:** A dedicated section explaining which features (e.g., Wind Speed vs. Nitrogen Dioxide) are currently driving the AQI levels.

### 4.2 Accessibility Features
*   **Pollutant Dictionary:** Simple definitions for PM2.5, NO2, etc., for novice users.
*   **Safety Zone Overlays:** Color-coded background bands (Green to Grey) on charts to provide immediate health context without requiring numerical interpretation.

---

## 5. Challenges & Solutions

| Challenge | Solution |
| :--- | :--- |
| **Data Scarcity** | Implemented a synthetic historical generator based on Hyderabad's known atmospheric patterns to augment training data. |
| **UI Complexity** | Used "Glassmorphism" and custom CSS to simplify a dense data dashboard into a "premium" experience. |
| **Model Drift** | Automated daily re-training pipelines to ensure the model remains accurate as seasons change. |
| **Syntax Conflicts** | Resolved f-string and CSS curly brace conflicts in Streamlit to maintain code stability. |

---

## 6. Conclusion & Future Work

The **AQI Predictor** project successfully demonstrates how MLOps principles can be applied to environmental challenges. By integrating MongoDB as a Feature Store and Registry, the project has achieved a production-ready state.

### Future Recommendations:
1.  **IoT Integration:** Connecting low-cost local AQI sensors for even higher ground-truth accuracy.
2.  **SMS Alerts:** Implementing a Twilio-based alert system for hazardous levels.
3.  **Mobile App:** Translating the Streamlit UI into a React Native mobile experience.

---

**Signature:**  
*Laraib Liaquat*  
Intern @ 10Pearls  
Feb 2026
