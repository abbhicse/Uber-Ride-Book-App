# optimization.py
from datetime import datetime, timedelta
from model import predict_fare
from data_extraction import extract_fare_data

# -------------------------
# Booking Time Optimizer
# -------------------------

def get_optimal_booking_time(pickup: str, dropoff: str, base_fare: float) -> str:
    """
    Recommend the best time to book within the next 2 hours by simulating fare predictions.
    Returns a time string (e.g., "in 30 minutes").
    """

    time_options = {
        "Now": 0,
        "In 30 minutes": 30,
        "In 1 hour": 60,
        "In 1.5 hours": 90,
        "In 2 hours": 120
    }

    fare_predictions = {}

    for label, offset in time_options.items():
        # Simulate ride data as if booking after 'offset' minutes
        future_time = datetime.now() + timedelta(minutes=offset)

        # Simulate new fare data
        ride_data = extract_fare_data(pickup, dropoff)
        ride_data["timestamp"] = future_time.isoformat()

        # Predict fare
        predicted_fare = predict_fare(ride_data)
        fare_predictions[label] = predicted_fare

    # Find the lowest fare
    best_time = min(fare_predictions, key=fare_predictions.get)
    best_fare = fare_predictions[best_time]

    print(f"[INFO] Optimal booking time: {best_time} → ₹{best_fare:.2f}")
    return best_time
