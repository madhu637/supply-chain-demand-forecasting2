import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/xgboost_model.pkl")

st.title("Supply Chain Demand Forecasting")

lag_7 = st.number_input("Lag 7")
lag_28 = st.number_input("Lag 28")
rolling_mean_7 = st.number_input("Rolling Mean 7")
rolling_mean_28 = st.number_input("Rolling Mean 28")

if st.button("Predict"):
    sample = pd.DataFrame({
        "lag_7": [lag_7],
        "lag_28": [lag_28],
        "rolling_mean_7": [rolling_mean_7],
        "rolling_mean_28": [rolling_mean_28]
    })

    prediction = model.predict(sample)

    st.success(f"Forecasted Demand: {prediction[0]:.2f}")