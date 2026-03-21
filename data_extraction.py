# data_extraction.py
import pandas as pd
from datetime import datetime
import random
import os

# -------------------------
# Load dataset
# -------------------------
DATA_PATH = os.path.join("dataset", "rideshare.csv")

try:
    df = pd.read_csv(DATA_PATH)
    # Keep only Uber rides with valid price & distance
    df = df[(df["cab_type"] == "Uber") & (df["price"] > 0)].dropna(
        subset=["price", "distance"]
    )

except FileNotFoundError:
    raise Exception(
        f"Could not find file at {DATA_PATH}. "
        "Please ensure rideshare.csv is in the dataset/ folder."
    )

# -------------------------
# Uber Fare Extractor
# -------------------------

def extract_fare_data(pickup: str, dropoff: str) -> dict:
    """
    Extract Uber fare data using rideshare.csv.
    Adds both original simulation logic and ML features.
    """

    pickup = pickup.strip().lower()
    dropoff = dropoff.strip().lower()

    filtered = df[
        df["source"].str.lower().str.contains(pickup, na=False)
        & df["destination"].str.lower().str.contains(dropoff, na=False)
    ]

    if filtered.empty:
        filtered = df.sample(n=1)
    else:
        filtered = filtered.sample(n=1)

    row = filtered.iloc[0]

    # ---- Simulate trip and wait time ----
    distance_km = float(row["distance"])
    avg_speed_kmph = random.uniform(20, 30)  # simulate Bangalore traffic
    trip_time_min = max(5, int((distance_km / avg_speed_kmph) * 60))
    wait_time_min = random.randint(2, 8)

    # ---- Extract base fields ----
    now = datetime.now()
    timestamp = now.isoformat()
    vehicle_type = row.get("name", "Uber Go")

    # ---- Extract ML-specific features ----
    hour = now.hour
    day = now.weekday()
    month = now.month
    surge = float(row.get("surge_multiplier", 1.0))

    # Simulate encoded features (you can replace hashing later with LabelEncoder)
    pickup_encoded = hash(row["source"]) % 1000
    dropoff_encoded = hash(row["destination"]) % 1000
    vehicle_type_encoded = hash(vehicle_type) % 100

    # ---- Return full combined data ----
    return {
        # Original logic
        "pickup": row["source"],
        "dropoff": row["destination"],
        "timestamp": timestamp,
        "fare": float(row["price"]),
        "wait_time_min": wait_time_min,
        "drop_time_min": trip_time_min,
        "vehicle_type": vehicle_type,
        # Additional ML features
        "hour": hour,
        "day": day,
        "month": month,
        "distance": distance_km,
        "surge": surge,
        "pickup_encoded": pickup_encoded,
        "dropoff_encoded": dropoff_encoded,
        "vehicle_type_encoded": vehicle_type_encoded,
    }

