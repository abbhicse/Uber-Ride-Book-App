# Uber Fare Optimizer

An intelligent web-based system for optimizing Uber ride booking times using real-time fare data, machine learning prediction models, and a user-friendly Streamlit interface.

---

## Project Overview

This application helps users **find the best time to book an Uber ride** by predicting fare changes using machine learning models trained on historical data. It extracts real-time ride data, predicts future fare variations, and recommends the most cost-effective booking window.

---

## Key Features

- Real-time fare data extraction from historical dataset
- Machine learning models to predict Uber fares
- ⏱Booking time optimizer to suggest cheapest future ride window
- Integration of both regression and time-series models
- MySQL database logging for fare records
- Streamlit-powered user interface
- Configurable via `.env` and YAML configs

---

## Tech Stack

| Component        | Tool/Library                         |
|------------------|--------------------------------------|
| Language         | Python                               |
| ML Models        | scikit-learn, statsmodels            |
| Interface        | Streamlit                            |
| Database         | MySQL (via `mysql-connector-python`) |
| Deployment       | Localhost / Cloud                    |
| Logging & Config | `python-dotenv`, `pyyaml`, `logging` |
| Visualization    | matplotlib, seaborn                  |

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/your-username/uber-fare-optimizer.git
cd uber-fare-optimizer
````

### 2. Setup a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate (on Windows)
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Or if you're using `conda`:

```bash
conda env create -f environment.yaml
conda activate uber-env
```

### 4. Launch the application

```bash
streamlit run app.py
```

---

## How It Works

1. **User Input:**
   The user selects pickup & dropoff locations and preferred pickup time via Streamlit UI.

2. **Data Extraction:**
   Simulated real-time fare data is fetched from `rideshare.csv`.

3. **Fare Prediction:**
   A pre-trained `RandomForestRegressor` model predicts fare based on encoded trip data.

4. **Optimization:**
   The system simulates fares at multiple time intervals and suggests the best time (e.g., "in 1 hour") with the lowest predicted fare.

---

## Models Used

- **Random Forest Regressor:** Predicts fare based on trip metadata
- **SARIMA:** (Seasonal ARIMA) used for forecasting future fare trends (time series)
- **Scaler:** Standardizes input features for ML models

---

## Dataset

`dataset/rideshare.csv` contains real-world Uber ride data including:

- Pickup & dropoff locations
- Price
- Distance
- Vehicle type
- Surge multiplier

> Only Uber rides with valid price & distance are considered in training.

---

## Performance Metrics

Models are evaluated using:

- **MSE (Mean Squared Error)**
- **R² Score**

---
