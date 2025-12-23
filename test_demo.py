import pandas as pd
import joblib

model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

df = pd.read_csv("data/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# Pick a fraud transaction
fraud_tx = X[y == 1].iloc[[0]]
fraud_tx["Amount"] = scaler.transform(fraud_tx[["Amount"]])

prob = model.predict_proba(fraud_tx)[0][1]

print("Fraud Probability:", prob)

if prob > 0.2:
    print("Fraud Detected (Threshold = 0.2)")
else:
    print("Legitimate (Threshold = 0.2)")
