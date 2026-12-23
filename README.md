# Flight Fare Prediction

While planning a trip to visit my sister in the United States, I noticed how much flight ticket prices vary with airline, route, travel date, and duration. This led me to explore whether machine learning could estimate airfare from historical flight data.

## Dataset

[Flight Price Prediction dataset on Kaggle](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction)

1. Download the dataset from Kaggle.
2. Place `Clean_Dataset.csv` in the project root folder.

## Pipeline

1. Drop the row index and flight number, then remove duplicates and missing values (`253,792` rows remain).
2. Use 9 features: `airline`, `source_city`, `destination_city`, `stops`, `departure_time`, `arrival_time`, `duration`, `days_left`, and `class` (target: `price` in INR).
3. Label-encode the categorical features and map `stops` to `0`, `1`, and `2`.
4. Split the data **80/20** (`random_state=42`).
5. Compare **Linear Regression**, **Random Forest**, and **XGBoost**.
6. Tune XGBoost with 3-fold `GridSearchCV` on a 50,000-row training sample, then retrain on the full training set.

## Results (Test Set)

| Model | MAE (INR) | RMSE (INR) | R² |
| :--- | :---: | :---: | :---: |
| **Random Forest** | **913** | **2,319** | **0.985** |
| **XGBoost (tuned)** | 1,328 | 2,426 | 0.984 |
| **XGBoost (default)** | 1,566 | 2,734 | 0.980 |
| **Linear Regression** | 3,815 | 6,058 | 0.901 |

> **Note:** Random Forest achieved the lowest error overall (`MAE = 913 INR`, `R² = 0.985`). The serialized model saved and used by `predict.py` is the tuned XGBoost model (`flight_fare_model.pkl`).

## Project Structure

    Flight-Fares-Prediction/
    ├── FlightFares.ipynb      # Full EDA, model comparison, tuning & evaluation notebook
    ├── train_model.py         # Train and save flight_fare_model.pkl from the command line
    ├── predict.py             # Inference script with predict_fare() helper
    ├── Clean_Dataset.csv      # Kaggle dataset (download separately)
    ├── flight_fare_model.pkl  # Saved model artifact (generated after training)
    ├── requirements.txt       # Python dependencies
    └── README.md              # Project documentation

## How to Run

1. **Install dependencies and run scripts**

       pip install -r requirements.txt
       python train_model.py   # trains and saves flight_fare_model.pkl
       python predict.py       # runs a sample prediction

2. **Or run the notebook**

   Open `FlightFares.ipynb` in Jupyter Notebook, VS Code, or Google Colab and run all cells from top to bottom.

3. **Use `predict_fare()` in Python**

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

## Tools

Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, Jupyter
