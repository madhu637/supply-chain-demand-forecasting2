from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("models/xgboost_model.pkl")

@app.get("/")
def home():
    return {"message": "Demand Forecasting API"}

@app.post("/predict")
def predict(
    lag_7: float,
    lag_28: float,
    rolling_mean_7: float,
    rolling_mean_28: float
):
    sample = pd.DataFrame({
        "lag_7": [lag_7],
        "lag_28": [lag_28],
        "rolling_mean_7": [rolling_mean_7],
        "rolling_mean_28": [rolling_mean_28]
    })

    prediction = model.predict(sample)

    return {"forecast": float(prediction[0])}