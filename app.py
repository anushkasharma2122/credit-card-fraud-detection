import streamlit as st
import numpy as np
import pandas as pd
import joblib
import random

model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

# Load real data patterns
df = pd.read_csv("data/creditcard.csv")
X = df.drop("Class", axis=1)

st.title("Credit Card Fraud Detection (Demo)")

amount = st.number_input("Transaction Amount", min_value=0.0)
time = st.number_input("Time (seconds since first transaction)", min_value=0.0)

if st.button("Predict"):
    # Pick a realistic transaction pattern
    sample = X.sample(1).values

    # Replace Amount & Time
    sample[0, -2] = time
    sample[0, -1] = scaler.transform([[amount]])[0][0]

    prob = model.predict_proba(sample)[0][1]

    if prob > 0.2:
        st.error(f"⚠ Fraud Detected (Probability: {prob:.2f})")
    else:
        st.success(f"✔ Legitimate Transaction (Probability: {prob:.2f})")
