# Flight-Fares-Prediction

While planning a trip to visit my sister in the United States, I noticed how significantly flight ticket prices can vary depending on factors such as airline, route, travel date, and duration. This sparked my interest in exploring whether machine learning could be used to estimate airfare based on historical flight data. To investigate this real-world problem, I built a Flight Fare Prediction Model that analyzes key travel attributes and predicts ticket prices using regression algorithms.

I built a machine learning model to predict flight fares. After cleaning and preprocessing the data, I extracted useful features like journey time, duration, and airline, and trained multiple regression models. Among them, the XGBoost Regressor gave the best performance in accurately estimating flight ticket prices.

## Dataset

This project uses the [Flight Price Prediction dataset on Kaggle](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction).

1. Download the dataset from Kaggle.
2. Place `Clean_Dataset.csv` in the project root folder (same folder as the notebook).

## Project Structure

```
Flight-Fares-Prediction/
├── FlightFares.ipynb      # Main notebook (full pipeline)
├── train_model.py         # Train and save the model from the command line
├── predict.py             # Simple predict_fare() function
├── Clean_Dataset.csv      # Kaggle dataset (download separately for GitHub)
├── flight_fare_model.pkl  # Saved model (created after training)
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## How to Run

1. Open `FlightFares.ipynb` in Jupyter Notebook or VS Code.
2. Run all cells from top to bottom.
3. The notebook will:
   - Load and clean the data
   - Engineer features (airline, stops, duration, cities, time, days left)
   - Split data into train/test sets (80/20)
   - Train and compare **Linear Regression**, **Random Forest**, and **XGBoost**
   - Evaluate models with **MAE**, **RMSE**, and **R²**
   - Tune XGBoost hyperparameters with `GridSearchCV`
   - Save the final tuned model as `flight_fare_model.pkl`

## Models Used

| Model | Purpose |
|-------|---------|
| Linear Regression | Baseline linear model |
| Random Forest Regressor | Ensemble tree model |
| XGBoost Regressor | Gradient boosting (tuned and saved) |

## Features

- `airline` — airline name (label encoded)
- `source_city` — departure city (label encoded)
- `destination_city` — arrival city (label encoded)
- `stops` — number of stops (0, 1, 2+)
- `departure_time` — time of departure (label encoded)
- `arrival_time` — time of arrival (label encoded)
- `duration` — flight duration in hours
- `days_left` — days until departure
- `class` — Economy or Business (label encoded)

**Target:** `price` (ticket price in INR)

## Train and Predict from Python

Train and save the model:

```bash
python train_model.py
```

Make a prediction:

```python
from predict import predict_fare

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
print(price)
```

Or run the sample prediction directly:

```bash
python predict.py
```

## Tools & Libraries

- Python
- pandas, NumPy
- scikit-learn
- XGBoost
- matplotlib, seaborn
- Jupyter Notebook

## Author

Built as a resume ML project demonstrating data cleaning, feature engineering, model comparison, hyperparameter tuning, and model deployment basics.
