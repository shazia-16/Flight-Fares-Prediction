"""Simple prediction helper for the saved flight fare model."""

from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).parent / "flight_fare_model.pkl"


def prepare_features(flight_input, package):
    """Convert raw flight details into the numeric features the model expects."""
    encoders = package["encoders"]
    stops_map = package["stops_map"]
    feature_cols = package["feature_cols"]

    row = {
        "airline": encoders["airline"].transform([flight_input["airline"]])[0],
        "source_city": encoders["source_city"].transform([flight_input["source_city"]])[0],
        "destination_city": encoders["destination_city"].transform(
            [flight_input["destination_city"]]
        )[0],
        "stops": stops_map[flight_input["stops"]],
        "departure_time": encoders["departure_time"].transform(
            [flight_input["departure_time"]]
        )[0],
        "arrival_time": encoders["arrival_time"].transform(
            [flight_input["arrival_time"]]
        )[0],
        "duration": float(flight_input["duration"]),
        "days_left": int(flight_input["days_left"]),
        "class": encoders["class"].transform([flight_input["class"]])[0],
    }

    return pd.DataFrame([row])[feature_cols]


def predict_fare(flight_input, model_path=MODEL_PATH):
    """
    Predict flight ticket price in INR.

    Example:
        flight = {
            "airline": "Vistara",
            "source_city": "Delhi",
            "destination_city": "Mumbai",
            "stops": "zero",
            "departure_time": "Morning",
            "arrival_time": "Afternoon",
            "duration": 2.25,
            "days_left": 1,
            "class": "Economy",
        }
        price = predict_fare(flight)
    """
    package = joblib.load(model_path)
    features = prepare_features(flight_input, package)
    price = package["model"].predict(features)[0]
    return round(float(price), 2)


if __name__ == "__main__":
    sample_flight = {
        "airline": "Vistara",
        "source_city": "Delhi",
        "destination_city": "Mumbai",
        "stops": "zero",
        "departure_time": "Morning",
        "arrival_time": "Afternoon",
        "duration": 2.25,
        "days_left": 1,
        "class": "Economy",
    }

    predicted_price = predict_fare(sample_flight)
    print("Sample flight prediction")
    print(f"Route: {sample_flight['source_city']} -> {sample_flight['destination_city']}")
    print(f"Airline: {sample_flight['airline']}")
    print(f"Predicted fare: {predicted_price:,.0f} INR")
