"""Train, tune, and save the flight fare model."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

PROJECT_DIR = Path(__file__).parent
DATA_PATH = PROJECT_DIR / "Clean_Dataset.csv"
MODEL_PATH = PROJECT_DIR / "flight_fare_model.pkl"

FEATURE_COLS = [
    "airline",
    "source_city",
    "destination_city",
    "stops",
    "departure_time",
    "arrival_time",
    "duration",
    "days_left",
    "class",
]
TARGET_COL = "price"
STOPS_MAP = {"zero": 0, "one": 1, "two_or_more": 2}
CAT_FEATURES = [
    "airline",
    "source_city",
    "destination_city",
    "departure_time",
    "arrival_time",
    "class",
]


def load_and_prepare_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["Unnamed: 0", "flight"], errors="ignore")
    df = df.drop_duplicates().dropna()

    df_model = df[FEATURE_COLS + [TARGET_COL]].copy()
    df_model["stops"] = df_model["stops"].map(STOPS_MAP)
    df_model["duration"] = df_model["duration"].astype(float)
    df_model["days_left"] = df_model["days_left"].astype(int)

    encoders = {}
    for col in CAT_FEATURES:
        encoder = LabelEncoder()
        df_model[col] = encoder.fit_transform(df_model[col])
        encoders[col] = encoder

    x = df_model[FEATURE_COLS]
    y = df_model[TARGET_COL]
    return x, y, encoders


def train_and_save():
    x, y, encoders = load_and_prepare_data()
    x_train, _, y_train, _ = train_test_split(x, y, test_size=0.2, random_state=42)

    tune_sample = x_train.sample(n=50000, random_state=42)
    y_tune = y_train.loc[tune_sample.index]

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1],
    }

    grid_search = GridSearchCV(
        XGBRegressor(objective="reg:squarederror", random_state=42),
        param_grid,
        cv=3,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    grid_search.fit(tune_sample, y_tune)

    best_model = grid_search.best_estimator_
    best_model.fit(x_train, y_train)

    package = {
        "model": best_model,
        "encoders": encoders,
        "stops_map": STOPS_MAP,
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
    }
    joblib.dump(package, MODEL_PATH)

    print("Training complete")
    print("Best parameters:", grid_search.best_params_)
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save()
