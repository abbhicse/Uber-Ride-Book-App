# app.py
import streamlit as st
import pandas as pd
from datetime import datetime
from optimization import get_optimal_booking_time
from model import predict_fare
from data_extraction import extract_fare_data

# Must be FIRST Streamlit call
st.set_page_config(page_title="Uber Fare Optimizer", layout="centered")

# -------------------------
# Configuration Constants
# -------------------------
APP_TITLE = "Uber Fare Optimizer"
APP_DESCRIPTION = """
This app recommends the best time to book an Uber ride based on real-time data and machine learning predictions.
"""

# -------------------------
# Load unique locations for dropdowns
# -------------------------
@st.cache_data
def load_locations():
    df = pd.read_csv("dataset/rideshare.csv")
    pickup_locations = sorted(df["source"].dropna().unique().tolist())
    dropoff_locations = sorted(df["destination"].dropna().unique().tolist())
    return pickup_locations, dropoff_locations

pickup_options, dropoff_options = load_locations()

# -------------------------
# Main Streamlit App
# -------------------------
def main():
    st.title(APP_TITLE)
    st.markdown(APP_DESCRIPTION)

    # --- User Inputs ---
    st.header("Enter Ride Details")

    pickup = st.selectbox("Pickup Location", pickup_options, index=0)
    dropoff = st.selectbox("Dropoff Location", dropoff_options, index=1)

    if pickup == dropoff:
        st.warning("Pickup and dropoff locations cannot be the same.")

    # Optional: Enter pickup time
    pickup_time = st.time_input("Planned Pickup Time", value=datetime.now().time())

    if st.button("Get Optimal Fare Time"):
        with st.spinner("Fetching data and predicting..."):
            try:
                # 1. Extract data
                ride_data = extract_fare_data(pickup, dropoff)

                # 2. Inject chosen pickup time
                ride_data["timestamp"] = datetime.combine(datetime.today(), pickup_time).isoformat()

                # 3. Predict fare
                predicted_fare = predict_fare(ride_data)

                # 4. Optimize booking time
                best_time = get_optimal_booking_time(pickup, dropoff, predicted_fare)

                # --- Display Results ---
                st.success(f"Predicted Fare: ${predicted_fare:.2f}")
                st.info(f"Best time to book: {best_time}")

            except Exception as e:
                st.error(f"Something went wrong: {str(e)}")

    st.markdown("---")
    st.caption("Developed as part of the Uber Fare Optimization Project")

if __name__ == "__main__":
    main()
